#!/usr/bin/env python3
"""Prints Markdown tables of `median [min, max]` over the repeats of every sweep output given."""

import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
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


def tasks_per_real_second(run):
    clock_rate = run.get("clock_rate")
    return clock_rate and run["metrics"]["tasks_per_sec"] * clock_rate


def group_share(run):
    counts = run["metrics"]["dispatched_per_group"]
    return max(counts) / sum(counts) if sum(counts) else None


def percent(path):
    read = get(path)

    def scaled(run):
        value = read(run)
        return None if value is None else value * 100

    return scaled


def windows(node):
    if isinstance(node, dict):
        if "unix_ms" in node:
            yield node["unix_ms"]
        for child in node.values():
            yield from windows(child)


def stats_in(run, spans):
    stats = get("process.stats")(run) or []
    interval = get("scheduler_config.config.stats_interval_ms")(run) or 0
    for line in stats:
        moment = datetime.fromisoformat(line["timestamp"].replace("Z", "+00:00"))
        unix_ms = moment.timestamp() * 1e3
        if any(start + interval <= unix_ms <= end for start, end in spans):
            yield line


def lowest(field, path):
    def read(run):
        lines = stats_in(run, list(windows(get(path)(run))))
        return min((line[field] for line in lines if line.get(field) is not None), default=None)

    return read


def total(field, path):
    def read(run):
        lines = stats_in(run, list(windows(get(path)(run))))
        return sum(line.get(field, 0) for line in lines) if get("process.stats")(run) else None

    return read


THROUGHPUT_COLUMNS = {
    "tasks/s": get("metrics.tasks_per_sec"),
    "tasks/real s": tasks_per_real_second,
    "EM idle": get("metrics.em_idle_fraction"),
    "NextTask p50 ms": get("metrics.next_task_ms.p50"),
    "p99 ms": get("metrics.next_task_ms.p99"),
    "p99.9 ms": get("metrics.next_task_ms.p999"),
    "max ms": get("metrics.next_task_ms.max"),
    "sched CPU us/task": cpu_micros_per_task,
    "sched cores": get("metrics.scheduler_cpu_cores"),
    "harness cores": get("metrics.harness_cpu_cores"),
}

TRICKLE_COLUMNS = {
    "pushed/s": get("metrics.pushed_per_sec"),
    "ready to dispatched p50 ms": get("metrics.ready_to_dispatched_ms.p50"),
    "p99 ms": get("metrics.ready_to_dispatched_ms.p99"),
    "storage calls/s": get("metrics.storage_polls_per_sec"),
    "sched CPU us/task": get("metrics.scheduler_cpu_us_per_task"),
    "storage CPU us/task": get("metrics.storage_cpu_us_per_task"),
}

LATE_ARRIVAL_COLUMNS = {
    "B first dispatch p50 ms": get("metrics.first_dispatch_ms.p50"),
    "max ms": get("metrics.first_dispatch_ms.max"),
    "older tasks before B p50": get("metrics.a_dispatched_before_b.p50"),
    "B fair share p50 ms": get("metrics.fair_share_ms.p50"),
    "starved trials": get("metrics.starved_trials"),
    "tasks/s": get("metrics.overall.tasks_per_sec"),
    "EM idle": get("metrics.overall.em_idle_fraction"),
}

MARGIN_COLUMNS = {
    "lowest margin": lowest("min_margin", "metrics"),
    "samples": total("margin_samples", "metrics"),
    "skipped": total("margin_skipped", "metrics"),
    "lowest depth": lowest("depth", "metrics"),
    "W6 low, steady": lowest("min_margin", "metrics.low.steady"),
    "W6 high, steady": lowest("min_margin", "metrics.high.steady"),
    "W6 low again, steady": lowest("min_margin", "metrics.low_again.steady"),
}

TABLES = [
    ("W1 throughput", "W1", THROUGHPUT_COLUMNS),
    ("Backlog of 1M tasks", "X", THROUGHPUT_COLUMNS),
    ("W2 late arrival", "W2", LATE_ARRIVAL_COLUMNS),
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
    *(
        (
            f"W9 simultaneous calls, {name}",
            "W9",
            {
                "calls without a task %": percent(f"metrics.{key}.empty_fraction"),
                "in the first round %": percent(f"metrics.{key}.first_round_empty_fraction"),
                "in the worst round %": percent(f"metrics.{key}.worst_round_empty_fraction"),
                "rounds with any": get(f"metrics.{key}.rounds_with_empty"),
                "call p50 ms": get(f"metrics.{key}.call_ms.p50"),
                "p99 ms": get(f"metrics.{key}.call_ms.p99"),
                "max ms": get(f"metrics.{key}.call_ms.max"),
            },
        )
        for name, key in (("all", "all"), ("pinned", "pinned"))
    ),
    (
        "W9 growth",
        "W9",
        {
            "all served ms": get("metrics.all_served_ms"),
            "served p50 ms": get("metrics.served_after_ms.p50"),
            "first calls without a task": get("metrics.first_calls_empty"),
            "EMs never served": get("metrics.unserved_ems"),
        },
    ),
    ("W10 trickle", "W10", TRICKLE_COLUMNS),
    ("W11 many older jobs", "W11", LATE_ARRIVAL_COLUMNS),
    (
        "W12 pinned execution managers only",
        "W12",
        {
            "tasks/s": get("metrics.tasks_per_sec"),
            "EM idle": get("metrics.em_idle_fraction"),
            "NextTask p99 ms": get("metrics.next_task_ms.p99"),
            "lost": get("correctness.lost"),
        },
    ),
    (
        "W13 flood of single-task jobs",
        "W13",
        {
            "tasks/s": get("metrics.tasks_per_sec"),
            "NextTask p50 ms": get("metrics.next_task_ms.p50"),
            "p99 ms": get("metrics.next_task_ms.p99"),
            "p99.9 ms": get("metrics.next_task_ms.p999"),
            "max ms": get("metrics.next_task_ms.max"),
            "calm tasks/s": get("metrics.calm.tasks_per_sec"),
            "calm p99.9 ms": get("metrics.calm.next_task_ms.p999"),
            "calm max ms": get("metrics.calm.next_task_ms.max"),
        },
    ),
    (
        "Injected storage round trip",
        "R",
        {
            "makespan ms": get("metrics.makespan_ms"),
            "slowdown": get("metrics.slowdown"),
            **TRICKLE_COLUMNS,
        },
    ),
    ("Queue margin over the floor", "W1", MARGIN_COLUMNS),
    ("Queue margin over the floor", "W6", MARGIN_COLUMNS),
    ("Queue margin over the floor", "W9", MARGIN_COLUMNS),
    ("Queue margin over the floor", "W13", MARGIN_COLUMNS),
]


def number(value):
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"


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
        if path.stem in ("discarded", "failed"):
            continue
        labels.append(path.stem)
        for line in path.read_text().splitlines():
            run = json.loads(line)
            runs[run["case"], path.stem].append(run)
    for title, family, columns in TABLES:
        rows = []
        for case in sorted({case for case, _ in runs if case.split("-")[0] == family}):
            for label in labels:
                group = runs.get((case, label))
                if group:
                    cells = [cell([read(run) for run in group]) for read in columns.values()]
                    if any(value != "-" for value in cells):
                        rows.append(f"| {case} | {label} | {len(group)} | {' | '.join(cells)} |")
        if not rows:
            continue
        print(f"### {title}\n")
        print("| case | variant | n | " + " | ".join(columns) + " |")
        print("|---|---|---|" + "---|" * len(columns))
        print("\n".join(rows))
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
