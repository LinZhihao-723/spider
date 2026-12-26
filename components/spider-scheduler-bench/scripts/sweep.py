#!/usr/bin/env python3
"""Runs the benchmark matrix against one scheduler variant and appends one JSON line per run.

Runs already present in the output are skipped, so an interrupted or budgeted sweep resumes where it
stopped. Exits with status 3 while there is work left.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CASES = {
    **{f"W1-t0-em{n:04}": f"throughput --ems {n}" for n in (1, 16, 64, 256, 1024)},
    **{f"W1-t5-em{n:04}": f"throughput --ems {n} --task-ms 5" for n in (64, 256, 1024)},
    "W1-t0-em0256-4groups": "throughput --ems 256 --groups 4",
    **{
        f"W2-{name}-em{n:04}": f"late-arrival --ems {n}{flag}"
        for name, flag in (("same-group", ""), ("other-group", " --other-group"))
        for n in (256, 1024)
    },
    "W2-same-group-em0016": "late-arrival --ems 16 --late-tasks 200",
    "W2-same-group-em0016-1s": "late-arrival --ems 16 --task-ms 1000 --trials 3 --late-tasks 32",
    "W2-same-group-em0256-1s": "late-arrival --task-ms 1000 --trials 3 --late-tasks 200",
    "W2-same-group-em1024-1s": "late-arrival --ems 1024 --task-ms 1000 --trials 3 --late-tasks 200",
    "W2-spread-em0016": "late-arrival --ems 16 --late-tasks 200 --spread",
    **{f"W2-spread-em{n:04}": f"late-arrival --ems {n} --spread" for n in (256, 1024)},
    "W2-spread-em0016-1s": (
        "late-arrival --ems 16 --task-ms 1000 --trials 3 --late-tasks 32 --spread"
    ),
    "W2-spread-em0256-1s": "late-arrival --task-ms 1000 --trials 3 --late-tasks 200 --spread",
    "W2-spread-em1024-1s": (
        "late-arrival --ems 1024 --task-ms 1000 --trials 3 --late-tasks 200 --spread"
    ),
    "W3-sparse": "sparse",
    "W4-chain": "rounds",
    "W4-fanout64": "rounds --width 64 --rounds 40",
    "W5-plain": "termination",
    "W5-cleanup-task": "termination --with-cleanup",
    "W6-elasticity": "elasticity",
    "W7-even-pins": "group-fairness",
    "W7-skewed-pins": "group-fairness --skewed-pins",
    **{f"W8-idle-em{n:04}": f"idle --ems {n}" for n in (256, 1024)},
    **{f"W9-all-poll-em{n:04}": f"burst --ems {n}" for n in (64, 256, 1024)},
    **{f"W9-floor-em{n:04}": f"burst --ems {n} --calls-per-em 1.5" for n in (64, 256, 1024)},
    "W9-small-jobs-em1024": "burst --ems 1024 --calls-per-em 1.5 --tasks-per-job 1",
    "W9-back-to-back-em1024": "burst --ems 1024 --gap-ms 0",
    "W9-pinned": "burst --ems 192 --pinned-ems 64 --groups 4 --calls-per-em 1.5",
    "W9-pinned-64groups": "burst --ems 192 --pinned-ems 64 --groups 64 --calls-per-em 1.5",
    "W9-pinned-64groups-em1024": (
        "burst --ems 768 --pinned-ems 256 --groups 64 --calls-per-em 1.5 --depth-per-em 2"
    ),
    "W9-pinned-64groups-small-jobs": (
        "burst --ems 192 --pinned-ems 64 --groups 64 --calls-per-em 1.5 --tasks-per-job 1"
    ),
    "W9-growth": "growth",
    "W10-trickle": "trickle",
    **{
        f"W11-many-jobs-{n:03}": f"late-arrival --older-jobs {n} --depth {max(8192, 256 * n)}"
        for n in (1, 15, 16, 32, 256)
    },
    "W12-pinned-only": "pinned-only",
}

# Run only when `--only` names them: the unmodified scheduler does not survive the backlogs, because
# its poll response outgrows tonic's 4 MiB decoding limit.
EXTRA_CASES = {
    "X-backlog-1m": "throughput --ems 256 --seconds 2 --depth 1000000",
    "W13-backlog-and-jobs": "flood",
    "W13-many-jobs": "flood --backlog 500000 --jobs 500000",
    **{
        f"R-{case}-rtt{rtt}": f"--storage-rtt-ms {rtt} {CASES[case]}"
        for case in ("W3-sparse", "W4-chain", "W10-trickle")
        for rtt in (0, 1, 5)
    },
}

ALL_CASES = {**CASES, **EXTRA_CASES}

SCHEDULER_CONFIG = "runtime.scheduler.config"
INFO_LOGGING = {"run_args": ["--log-level=info"]}
STATS_LOG_LEVEL = "--log-level=warn,spider_scheduler::stats=info"


def baseline(**overrides):
    return {"config": "baseline.yaml", "set": overrides}


def adaptive(ablation=None, **overrides):
    overrides.update({f"ablation.{key}": value for key, value in (ablation or {}).items()})
    return {"config": "adaptive.yaml", "set": overrides}


VARIANTS = {
    "cap32": baseline(),
    "tuned": baseline(
        dispatch_queue_capacity=1024,
        tick_interval_ms=1,
        storage_poll_timeout_ms=1,
        active_job_list_capacity=256,
    ),
    "cap4096": baseline(dispatch_queue_capacity=4096),
    "cap4096-jobs256": baseline(dispatch_queue_capacity=4096, active_job_list_capacity=256),
    "cap4096-new-binary": baseline(dispatch_queue_capacity=4096),
    "cap4096-info": INFO_LOGGING | baseline(dispatch_queue_capacity=4096),
    "cap4096-info-new-binary": INFO_LOGGING | baseline(dispatch_queue_capacity=4096),
    "null": baseline(),
    "adaptive": adaptive(),
    "adaptive-info": INFO_LOGGING | adaptive(),
    "adaptive-stats": {
        **adaptive(stats_interval_ms=100),
        "run_args": [STATS_LOG_LEVEL],
    },
    "adaptive-no-headroom-stats": {
        **adaptive({"adaptive_headroom": "false"}, stats_interval_ms=100),
        "run_args": [STATS_LOG_LEVEL],
    },
    "adaptive-ticked": adaptive({"event_driven_refill": "false", "adaptive_headroom": "false"}),
    "adaptive-fixed32": adaptive({"fixed_queue_capacity": 32}),
    "adaptive-fixed1024": adaptive({"fixed_queue_capacity": 1024}),
    "adaptive-fifo": adaptive({"reorderable_queue": "false"}),
    "adaptive-no-reserve": adaptive({"reserve_for_pinned": "false"}),
    "adaptive-no-termination": adaptive({"propagate_termination": "false"}),
    "adaptive-no-headroom": adaptive({"adaptive_headroom": "false"}),
    "adaptive-legacy": adaptive(inbound_transport="legacy"),
    "adaptive-stream": adaptive(inbound_transport="stream"),
    "single-lock": {"config": "single_lock.yaml"},
}

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

# Every duration is measured on the first clock, which the kernel may slew against the second.
CLOCKS = (time.CLOCK_MONOTONIC, time.CLOCK_MONOTONIC_RAW)


def is_selected(case: str, prefixes: list[str]) -> bool:
    return any(
        case.split("-")[0] == prefix if re.fullmatch(r"W\d+", prefix) else case.startswith(prefix)
        for prefix in prefixes
    )


def harness_command(harness, scheduler, label, config, overrides, run_args):
    command = [harness, "run", "--scheduler", scheduler, "--config", config, "--label", label]
    for override in overrides:
        command += ["--set", override]
    return command + run_args


def variant_overrides(variant):
    return [f"{SCHEDULER_CONFIG}.{key}={value}" for key, value in variant.get("set", {}).items()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, help="spider-scheduler-bench binary")
    parser.add_argument("--scheduler", help="scheduler binary, or `null`")
    parser.add_argument(
        "--variant", choices=VARIANTS, help="sets the defaults of --config, --label and --set"
    )
    parser.add_argument("--config")
    parser.add_argument("--label")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    parser.add_argument(
        "--run-arg", action="append", default=[], help="passed to the harness, e.g. --log-level=info"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--only", default="", help="comma-separated case prefixes; W1 doesn't select W10"
    )
    parser.add_argument("--budget-seconds", type=float, default=55)
    args = parser.parse_args()
    variant = VARIANTS.get(args.variant, {})
    if args.variant == "null":
        args.scheduler = "null"
    args.label = args.label or args.variant
    args.config = args.config or (variant and str(CONFIG_DIR / variant["config"]))
    if not (args.scheduler and args.config and args.label):
        parser.error("--scheduler and either --variant or --config and --label are required")
    overrides = variant_overrides(variant) + args.set
    run_args = variant.get("run_args", []) + args.run_arg

    out_path = args.out_dir / f"{args.label}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            run = json.loads(line)
            done.add((run["case"], run["repeat"]))

    prefixes = args.only.split(",")
    cases = ALL_CASES if args.only else CASES
    command = harness_command(
        args.harness, args.scheduler, args.label, args.config, overrides, run_args
    )
    deadline = time.monotonic() + args.budget_seconds
    for repeat in range(1, args.repeats + 1):
        for case, workload in cases.items():
            if not is_selected(case, prefixes) or (case, repeat) in done:
                continue
            if time.monotonic() > deadline:
                return 3
            load = os.getloadavg()[0]
            clocks = [time.clock_gettime(clock) for clock in CLOCKS]
            result = subprocess.run(
                command + workload.split(), stdout=subprocess.PIPE, check=False, text=True
            )
            if result.returncode != 0:
                print(f"{args.label} {case} #{repeat}: FAILED", file=sys.stderr)
                return 1
            monotonic, raw = (
                time.clock_gettime(clock) - before
                for clock, before in zip(CLOCKS, clocks, strict=True)
            )
            run = {"case": case, "repeat": repeat, "load_before": load}
            run["clock_rate"] = round(monotonic / raw, 4)
            run.update(json.loads(result.stdout))
            with out_path.open("a") as out:
                out.write(json.dumps(run, separators=(",", ":")) + "\n")
            status = "ok" if run["correctness"]["ok"] else f"VIOLATION {run['correctness']}"
            print(f"{args.label} {case} #{repeat}: {status}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
