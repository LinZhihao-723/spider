#!/usr/bin/env python3
"""Runs blocks of the final comparison, with the variants of every case interleaved.

Each block appends one JSON line per run to `<out-dir>/<block>/<variant>.jsonl`. Runs already
present are skipped. A run during which other processes used the CPU is moved to `discarded.jsonl`
and repeated; a run that ends in an error goes to `failed.jsonl` and is not repeated. Exits with
status 3 while there is work left.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sweep import ALL_CASES
from sweep import CLOCKS
from sweep import CONFIG_DIR
from sweep import VARIANTS
from sweep import harness_command
from sweep import is_selected
from sweep import variant_overrides

MAIN_VARIANTS = ["cap32", "tuned", "cap4096", "adaptive", "single-lock"]
REPEATED_MORE = ["W2", "W3", "W9"]
MATRIX = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "W11", "W12"]
DEEP_QUEUE_CASES = ["W9-floor-em1024", "W9-small-jobs-em1024", "W6"]


def group(variants, cases, repeats=3, run_args=()):
    return {"variants": variants, "cases": cases, "repeats": repeats, "run_args": list(run_args)}


def ablation(name, cases):
    return group(["adaptive", f"adaptive-{name}"], cases)


BLOCKS = {
    "matrix": [
        group(MAIN_VARIANTS, MATRIX),
        group(MAIN_VARIANTS, REPEATED_MORE, repeats=5),
        group(["null"], ["W1", "W3", "W4", "W10"]),
        group(["cap4096-jobs256"], ["W11"]),
    ],
    "margin": [
        group(["adaptive-stats"], ["W1", "W6", "W13"]),
        group(["adaptive-stats"], ["W9"], repeats=5),
    ],
    "transport": [
        group(["adaptive", "adaptive-stream", "adaptive-legacy", "cap4096", "single-lock"], ["R"]),
    ],
    "ablation": [
        ablation(
            "ticked",
            ["W1-t0-em0256", "W1-t0-em1024", "W3", "W4", "W9-floor-em1024", "W9-back-to-back"],
        ),
        ablation("fixed32", ["W1-t0-em0256", "W1-t0-em1024", "W1-t5-em1024", *DEEP_QUEUE_CASES]),
        ablation(
            "fixed1024",
            [
                "W2-same-group-em0016",
                "W2-same-group-em0256",
                "W2-spread",
                "W11",
                *DEEP_QUEUE_CASES,
            ],
        ),
        ablation("fifo", ["W2", "W6", "W11"]),
        ablation("no-reserve", ["W7", "W9-pinned", "W12"]),
        ablation("no-termination", ["W5"]),
        ablation("legacy", ["W3", "W4", "W5", "W8", "W10"]),
        ablation("no-headroom", ["W1-t0-em1024", "W6", "W9"]),
        group(["adaptive-no-headroom-stats"], ["W1-t0-em1024", "W6", "W9"]),
    ],
    "info-logging": [
        group(
            [
                "cap4096",
                "cap4096-info",
                "cap4096-new-binary",
                "cap4096-info-new-binary",
                "adaptive",
                "adaptive-info",
            ],
            ["W1-t0-em1024"],
            repeats=5,
        ),
    ],
    "4cpu": [
        group(
            ["cap4096", "adaptive", "single-lock", "null"],
            ["W1-t0-em1024", "W1-t5-em1024"],
            repeats=5,
            run_args=["--scheduler-cpus=0-3"],
        ),
    ],
    "backlog": [
        group(["cap4096", "adaptive", "single-lock", "null"], ["X"]),
    ],
    "flood": [
        group(["adaptive", "single-lock", "null"], ["W13"], repeats=5),
    ],
}

QUIET_CORES = 0.5
MAX_FOREIGN_CORES = 0.5
MAX_ATTEMPTS = 3
RUN_TIMEOUT_SECONDS = 300
CANARY_ITERATIONS = 1_000_000


def busy_seconds():
    with open("/proc/stat", encoding="ascii") as stat:
        fields = [int(field) for field in stat.readline().split()[1:9]]
    user, nice, system, _idle, _iowait, irq, softirq, steal = fields
    return (user + nice + system + irq + softirq + steal) / os.sysconf("SC_CLK_TCK")


def cpu_seconds_by_process():
    """Returns the CPU time of every process outside this one's tree, keyed by PID."""
    parents, seconds = {}, {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        pid = int(path.parent.name)
        parents[pid] = int(fields[1])
        seconds[pid] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    own = {os.getpid()}
    while grown := {pid for pid, parent in parents.items() if parent in own} - own:
        own |= grown
    return {pid: value for pid, value in seconds.items() if pid not in own}


def wait_until_quiet():
    waited = 0
    while True:
        before = busy_seconds()
        time.sleep(0.5)
        if (busy_seconds() - before) / 0.5 < QUIET_CORES:
            return waited
        waited += 1


def canary_ms():
    durations = []
    for _ in range(5):
        before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        sum(range(CANARY_ITERATIONS))
        durations.append(time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - before)
    return round(min(durations) * 1e3, 3)


def append(path, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(run, separators=(",", ":")) + "\n")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def plan_of(block):
    """Returns `(repeat, case, variant, run_args)` in the order to run them."""
    repeats = {}
    run_args = {}
    for part in BLOCKS[block]:
        for case in ALL_CASES:
            if is_selected(case, part["cases"]):
                for variant in part["variants"]:
                    key = (case, variant)
                    repeats[key] = max(repeats.get(key, 0), part["repeats"])
                    run_args[key] = part["run_args"]
    order = list(VARIANTS)
    plan = []
    for repeat in range(1, max(repeats.values()) + 1):
        for index, case in enumerate(ALL_CASES):
            variants = [
                variant for variant in order if repeats.get((case, variant), 0) >= repeat
            ]
            if variants:
                shift = (repeat + index) % len(variants)
                for variant in variants[shift:] + variants[:shift]:
                    plan.append((repeat, case, variant, run_args[case, variant]))
    return plan


def run_once(command):
    load = os.getloadavg()[0]
    canary = canary_ms()
    clocks = [time.clock_gettime(clock) for clock in CLOCKS]
    foreign_before = cpu_seconds_by_process()
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
        )
        error = result.stderr[-2000:] if result.returncode != 0 else None
        output = {} if error is not None else json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        error, output = "timed out", {}
    foreign_seconds = sum(
        seconds - foreign_before.get(pid, 0) for pid, seconds in cpu_seconds_by_process().items()
    )
    monotonic, raw = (
        time.clock_gettime(clock) - before for clock, before in zip(CLOCKS, clocks, strict=True)
    )
    head = {
        "load_before": load,
        "canary_ms": canary,
        "clock_rate": round(monotonic / raw, 4),
        "foreign_cores": round(foreign_seconds / raw, 3),
    }
    return error, head, output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, help="spider-scheduler-bench binary")
    parser.add_argument("--old", required=True, help="the unmodified scheduler")
    parser.add_argument("--new", required=True, help="the scheduler with the adaptive policy")
    parser.add_argument("--single-lock", help="the scheduler with the single-lock policy")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--block", action="append", choices=BLOCKS, help="defaults to all")
    parser.add_argument("--only", default="", help="comma-separated case prefixes")
    parser.add_argument("--budget-seconds", type=float, default=55)
    parser.add_argument("--dry-run", action="store_true", help="only count the runs that are left")
    args = parser.parse_args()

    def scheduler_of(variant):
        if variant == "null":
            return "null"
        if variant == "single-lock":
            return args.single_lock
        is_new = variant.startswith("adaptive") or variant.endswith("new-binary")
        return args.new if is_new else args.old

    deadline = time.monotonic() + args.budget_seconds
    for block in args.block or BLOCKS:
        out_dir = args.out_dir / block
        done = {
            (run["repeat"], run["case"], path.stem if path.stem != "failed" else run["label"])
            for path in out_dir.glob("*.jsonl")
            if path.stem != "discarded"
            for run in read_lines(path)
        }
        prefixes = args.only.split(",") if args.only else [""]
        plan = [
            entry
            for entry in plan_of(block)
            if entry[:3] not in done and is_selected(entry[1], prefixes)
        ]
        if args.dry_run:
            print(f"{block}: {len(plan)} runs left")
            continue
        for repeat, case, name, run_args in plan:
            variant = VARIANTS[name]
            command = harness_command(
                args.harness,
                scheduler_of(name),
                name,
                str(CONFIG_DIR / variant["config"]),
                variant_overrides(variant),
                variant.get("run_args", []) + run_args,
            )
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if time.monotonic() > deadline:
                    return 3
                waited = wait_until_quiet()
                error, head, output = run_once(command + ALL_CASES[case].split())
                run = {"case": case, "repeat": repeat, "attempt": attempt, "waited": waited}
                run.update({**head, **output})
                if head["foreign_cores"] <= MAX_FOREIGN_CORES or attempt == MAX_ATTEMPTS:
                    break
                append(out_dir / "discarded.jsonl", run | {"label": name, "error": error})
                print(f"{block} {name} {case} #{repeat}: DISCARDED {head}", flush=True)
            if error is None:
                append(out_dir / f"{name}.jsonl", run)
                status = "ok" if run["correctness"]["ok"] else f"VIOLATION {run['correctness']}"
            else:
                append(out_dir / "failed.jsonl", run | {"label": name, "error": error})
                status = f"FAILED {error}"
            print(f"{block} {name} {case} #{repeat}: {status} {head}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
