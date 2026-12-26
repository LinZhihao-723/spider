#!/usr/bin/env python3
"""Prints Markdown tables of `median [min, max]` over the repeats of every sweep output given."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def get(path):
    def read(run):
        node = run
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        return node

    return read


def cpu_micros_per_task(run):
    metrics = run["metrics"]
    if not metrics["dispatched"]:
        return None
    return metrics["scheduler_cpu_cores"] / metrics["tasks_per_sec"] * 1e6


def group_share(run):
    counts = run["metrics"]["dispatched_per_group"]
    return max(counts) / sum(counts) if sum(counts) else None


THROUGHPUT_COLUMNS = {
    "tasks/s": get("metrics.tasks_per_sec"),
    "EM idle": get("metrics.em_idle_fraction"),
    "NextTask p50 ms": get("metrics.next_task_ms.p50"),
    "p99 ms": get("metrics.next_task_ms.p99"),
    "max ms": get("metrics.next_task_ms.max"),
    "sched CPU us/task": cpu_micros_per_task,
    "sched cores": get("metrics.scheduler_cpu_cores"),
    "harness cores": get("metrics.harness_cpu_cores"),
}

TABLES = [
    ("W1 throughput", "W1", THROUGHPUT_COLUMNS),
    ("Backlog of 1M tasks", "X", THROUGHPUT_COLUMNS),
    (
        "W2 late arrival",
        "W2",
        {
            "B first dispatch p50 ms": get("metrics.first_dispatch_ms.p50"),
            "max ms": get("metrics.first_dispatch_ms.max"),
            "A tasks before B p50": get("metrics.a_dispatched_before_b.p50"),
            "B fair share p50 ms": get("metrics.fair_share_ms.p50"),
            "tasks/s": get("metrics.overall.tasks_per_sec"),
            "EM idle": get("metrics.overall.em_idle_fraction"),
        },
    ),
    (
        "W3 sparse arrival, ready to dispatched",
        "W3",
        {
            f"{p} ms": get(f"metrics.ready_to_dispatched_ms.{p}")
            for p in ("min", "p50", "p90", "p99", "max")
        },
    ),
    (
        "W4 dependency rounds",
        "W4",
        {
            "makespan ms": get("metrics.makespan_ms"),
            "ideal ms": get("metrics.ideal_ms"),
            "slowdown": get("metrics.slowdown"),
            "overhead/round p50 ms": get("metrics.round_overhead_ms.p50"),
            "p99 ms": get("metrics.round_overhead_ms.p99"),
        },
    ),
    (
        "W5 termination",
        "W5",
        {
            "undispatched at termination": get("metrics.buffered_at_termination"),
            "dead dispatches": get("metrics.dead_dispatches"),
            "stopped after ms": get("metrics.stopped_after_ms"),
            "tasks/s after": get("metrics.after.tasks_per_sec"),
        },
    ),
    *(
        (
            f"W6 elasticity, {phase} ({part})",
            "W6",
            {
                "tasks/s": get(f"metrics.{phase}.{part}.tasks_per_sec"),
                "EM idle": get(f"metrics.{phase}.{part}.em_idle_fraction"),
                "probe p50 ms": get(f"metrics.{phase}.{part}.probe_ms.p50"),
                "probe max ms": get(f"metrics.{phase}.{part}.probe_ms.max"),
            },
        )
        for phase, part in (
            ("low", "steady"),
            ("high", "ramp"),
            ("high", "steady"),
            ("low_again", "ramp"),
            ("low_again", "steady"),
        )
    ),
    (
        "W7 group fairness",
        "W7",
        {
            "tasks/s": get("metrics.tasks_per_sec"),
            "EM idle": get("metrics.em_idle_fraction"),
            "largest group share": group_share,
            "Jain, all": get("metrics.jain_total"),
            "Jain, general EMs": get("metrics.jain_general"),
        },
    ),
    (
        "W8 idle cost",
        "W8",
        {
            "storage polls/s": get("metrics.storage_polls_per_sec"),
            "sched CPU ms/s": get("metrics.scheduler_cpu_ms_per_sec"),
        },
    ),
]


def number(value):
    if value >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}" if value < 100 else f"{value:.0f}"


def cell(values):
    values = [value for value in values if value is not None]
    if not values:
        return "-"
    low, mid, high = min(values), statistics.median(values), max(values)
    return f"{number(mid)} [{number(low)}, {number(high)}]"


def main():
    runs = defaultdict(list)
    labels = []
    for path in map(Path, sys.argv[1:]):
        labels.append(path.stem)
        for line in path.read_text().splitlines():
            run = json.loads(line)
            runs[run["case"], path.stem].append(run)
    for title, prefix, columns in TABLES:
        if not any(case.startswith(prefix) for case, _ in runs):
            continue
        print(f"### {title}\n")
        print("| case | variant | n | " + " | ".join(columns) + " |")
        print("|---|---|---|" + "---|" * len(columns))
        for case in sorted({case for case, _ in runs if case.startswith(prefix)}):
            for label in labels:
                group = runs.get((case, label))
                if group:
                    cells = [cell([read(run) for run in group]) for read in columns.values()]
                    print(f"| {case} | {label} | {len(group)} | {' | '.join(cells)} |")
        print()
    all_runs = [run for group in runs.values() for run in group]
    bad = [run for run in all_runs if not run["correctness"]["ok"]]
    dispatched = sum(run["correctness"]["dispatched"] for run in all_runs)
    print(f"{len(all_runs)} runs, {dispatched:,} dispatches, {len(bad)} runs with violations.")
    clock_rates = [run["clock_rate"] for run in all_runs if "clock_rate" in run]
    if clock_rates:
        print(f"Clock rate against real time: {min(clock_rates)} to {max(clock_rates)}.")
    for run in bad:
        print(f"- {run['label']} {run['case']} #{run['repeat']}: {run['correctness']}")


if __name__ == "__main__":
    main()
