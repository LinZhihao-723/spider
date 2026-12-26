#!/usr/bin/env python3
"""Runs the benchmark matrix against one scheduler variant and appends one JSON line per run.

Runs already present in the output are skipped, so an interrupted or budgeted sweep resumes where it
stopped. Exits with status 3 while there is work left.
"""

import argparse
import json
import os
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
    "W3-sparse": "sparse",
    "W4-chain": "rounds",
    "W4-fanout64": "rounds --width 64 --rounds 40",
    "W5-plain": "termination",
    "W5-cleanup-task": "termination --with-cleanup",
    "W6-elasticity": "elasticity",
    "W7-even-pins": "group-fairness",
    "W7-skewed-pins": "group-fairness --skewed-pins",
    **{f"W8-idle-em{n:04}": f"idle --ems {n}" for n in (256, 1024)},
}

# Run only when `--only` names them: the unmodified scheduler does not survive the backlog, because
# its poll response outgrows tonic's 4 MiB decoding limit.
EXTRA_CASES = {
    "X-backlog-1m": "throughput --ems 256 --seconds 2 --depth 1000000",
}

# Every duration is measured on the first clock, which the kernel may slew against the second.
CLOCKS = (time.CLOCK_MONOTONIC, time.CLOCK_MONOTONIC_RAW)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, help="spider-scheduler-bench binary")
    parser.add_argument("--scheduler", required=True, help="scheduler binary, or `null`")
    parser.add_argument("--config", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    parser.add_argument(
        "--run-arg", action="append", default=[], help="passed to the harness, e.g. --log-level=info"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", default="", help="comma-separated case prefixes")
    parser.add_argument("--budget-seconds", type=float, default=55)
    args = parser.parse_args()

    out_path = args.out_dir / f"{args.label}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            run = json.loads(line)
            done.add((run["case"], run["repeat"]))

    prefixes = tuple(args.only.split(","))
    cases = {**CASES, **EXTRA_CASES} if args.only else CASES
    deadline = time.monotonic() + args.budget_seconds
    for repeat in range(1, args.repeats + 1):
        for case, workload in cases.items():
            if not case.startswith(prefixes) or (case, repeat) in done:
                continue
            if time.monotonic() > deadline:
                return 3
            command = [args.harness, "run", "--scheduler", args.scheduler]
            command += ["--config", args.config, "--label", args.label]
            for override in args.set:
                command += ["--set", override]
            command += args.run_arg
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
