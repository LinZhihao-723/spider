#!/usr/bin/env python3
"""Prints the summary tables of the output of `compare.py` and `e2e.py`, one column per variant.

Cells are `median [min, max]` over the runs of the case.
"""

import sys
from collections import defaultdict
from pathlib import Path

from compare import read_lines
from sweep import ALL_CASES
from sweep import is_selected
from tables import cell
from tables import cpu_micros_per_task
from tables import get
from tables import lowest
from tables import percent
from tables import stats_in
from tables import tasks_per_real_second
from tables import windows

MAIN = ["cap32", "tuned", "cap4096", "adaptive", "single-lock"]
WITH_NULL = [*MAIN, "null"]

NEXT_TASK = {
    f"NextTask {name} ms": get(f"metrics.next_task_ms.{key}")
    for name, key in (("p50", "p50"), ("p99", "p99"), ("p99.9", "p999"), ("max", "max"))
}
THROUGHPUT = {"tasks per real s": tasks_per_real_second, "EM idle": get("metrics.em_idle_fraction")}
CPU = {"scheduler CPU us/task": cpu_micros_per_task}
LATE = {
    "first dispatch p50 ms": get("metrics.first_dispatch_ms.p50"),
    "first dispatch max ms": get("metrics.first_dispatch_ms.max"),
}
FAIR_SHARE = {"fair share p50 ms": get("metrics.fair_share_ms.p50")}
STARVED = {"runs with a starved job": get("metrics.starved_trials")}
SPARSE = {
    "ready to dispatched p50 ms": get("metrics.ready_to_dispatched_ms.p50"),
    "ready to dispatched p99 ms": get("metrics.ready_to_dispatched_ms.p99"),
}
CHAIN = {"slowdown": get("metrics.slowdown")}
TERMINATION = {
    "dead dispatches": get("metrics.dead_dispatches"),
    "stopped after ms": get("metrics.stopped_after_ms"),
}
ELASTICITY = {
    f"{name}: {what}": get(f"metrics.{phase}.steady.{path}")
    for name, phase in (("16 EMs", "low"), ("1024 EMs", "high"), ("16 EMs again", "low_again"))
    for what, path in (("tasks/s", "tasks_per_sec"), ("probe p50 ms", "probe_ms.p50"))
}
FAIRNESS = {
    "Jain, general EMs": get("metrics.jain_general"),
    "EM idle": get("metrics.em_idle_fraction"),
}
IDLE = {
    "storage polls/s": get("metrics.storage_polls_per_sec"),
    "scheduler CPU ms/s": get("metrics.scheduler_cpu_ms_per_sec"),
}
BURST = {
    "calls without a task %": percent("metrics.all.empty_fraction"),
    "same, worst round %": percent("metrics.all.worst_round_empty_fraction"),
}
PINNED_BURST = {"pinned calls without a task %": percent("metrics.pinned.empty_fraction")}
GROWTH = {"all 1024 served after ms": get("metrics.all_served_ms")}
TRICKLE = {
    **SPARSE,
    "storage calls/s": get("metrics.storage_polls_per_sec"),
    "scheduler CPU us/task": get("metrics.scheduler_cpu_us_per_task"),
    "storage CPU us/task": get("metrics.storage_cpu_us_per_task"),
}
PINNED_ONLY = {"tasks/s": get("metrics.tasks_per_sec")}
MARGIN = lowest("min_margin", "metrics")

TABLES = [
    ("W1 throughput", "matrix", WITH_NULL, {"W1": THROUGHPUT}),
    ("W1 latency and CPU", "matrix", WITH_NULL, {"W1-t0-em1024": {**NEXT_TASK, **CPU}}),
    ("W2 late arrival, 20 ms and 1 s tasks", "matrix", MAIN, {"W2": {**LATE, **FAIR_SHARE}}),
    (
        "W3 to W8 and W10",
        "matrix",
        WITH_NULL,
        {
            "W3": SPARSE,
            "W4": CHAIN,
            "W5": TERMINATION,
            "W6": ELASTICITY,
            "W7": FAIRNESS,
            "W8": IDLE,
            "W10": TRICKLE,
        },
    ),
    (
        "W9 simultaneous calls",
        "matrix",
        MAIN,
        {
            "W9-all": BURST,
            "W9-back": BURST,
            "W9-floor": BURST,
            "W9-small": BURST,
            "W9-pinned": {**BURST, **PINNED_BURST},
            "W9-growth": GROWTH,
        },
    ),
    (
        "W11 and W12",
        "matrix",
        ["cap32", "tuned", "cap4096", "cap4096-jobs256", "adaptive", "single-lock"],
        {"W11": {**LATE, **STARVED}, "W12": PINNED_ONLY},
    ),
    (
        "Transports",
        "transport",
        ["cap4096", "adaptive-legacy", "adaptive", "adaptive-stream", "single-lock"],
        {"R-W3": SPARSE, "R-W4": CHAIN, "R-W10": TRICKLE},
    ),
    (
        "Ablation: a core that ticks every 5 ms",
        "ablation",
        ["adaptive", "adaptive-ticked"],
        {
            "W1-t0": THROUGHPUT,
            "W3": SPARSE,
            "W4": CHAIN,
            "W9-floor-em1024": BURST,
            "W9-back": BURST,
        },
    ),
    (
        "Ablation: a queue of 32",
        "ablation",
        ["adaptive", "adaptive-fixed32"],
        {
            "W1": THROUGHPUT,
            "W6": ELASTICITY,
            "W9-floor-em1024": BURST,
            "W9-small-jobs-em1024": BURST,
        },
    ),
    (
        "Ablation: a queue of 1024",
        "ablation",
        ["adaptive", "adaptive-fixed1024"],
        {
            "W2": LATE,
            "W6": ELASTICITY,
            "W9-floor-em1024": BURST,
            "W9-small-jobs-em1024": BURST,
            "W11": {**LATE, **STARVED},
        },
    ),
    (
        "Ablation: FIFO instead of lanes",
        "ablation",
        ["adaptive", "adaptive-fifo"],
        {"W2": LATE, "W6": ELASTICITY, "W11": LATE},
    ),
    (
        "Ablation: no reserve for pinned execution managers",
        "ablation",
        ["adaptive", "adaptive-no-reserve"],
        {"W7": FAIRNESS, "W9-pinned": {**BURST, **PINNED_BURST}, "W12": PINNED_ONLY},
    ),
    (
        "Ablation: no termination",
        "ablation",
        ["adaptive", "adaptive-no-termination"],
        {"W5": TERMINATION},
    ),
    (
        "Ablation: the polls of the unmodified scheduler",
        "ablation",
        ["adaptive", "adaptive-legacy"],
        {"W3": SPARSE, "W4": CHAIN, "W5": TERMINATION, "W8": IDLE, "W10": TRICKLE},
    ),
    (
        "Ablation: no adaptive headroom",
        "ablation",
        ["adaptive", "adaptive-no-headroom"],
        {"W1-t0-em1024": THROUGHPUT, "W6": ELASTICITY, "W9": BURST},
    ),
    (
        "`RUST_LOG=info`",
        "info-logging",
        [
            "cap4096",
            "cap4096-new-binary",
            "adaptive",
            "cap4096-info",
            "cap4096-info-new-binary",
            "adaptive-info",
        ],
        {"W1": {**THROUGHPUT, **NEXT_TASK, **CPU, "log lines": get("process.log_lines")}},
    ),
    (
        "Scheduler on 4 CPUs",
        "4cpu",
        ["cap4096", "adaptive", "single-lock", "null"],
        {"W1": {**THROUGHPUT, **NEXT_TASK, **CPU}},
    ),
    (
        "Backlog of 1M tasks",
        "backlog",
        ["cap4096", "adaptive", "single-lock", "null"],
        {"X": {**THROUGHPUT, **NEXT_TASK, "lost tasks": get("correctness.lost")}},
    ),
    (
        "W13 flood of single-task jobs",
        "flood",
        ["adaptive", "single-lock", "null"],
        {
            "W13": {
                "tasks per real s": tasks_per_real_second,
                "same, before the flood": get("metrics.calm.tasks_per_sec"),
                **NEXT_TASK,
                "NextTask max ms, before the flood": get("metrics.calm.next_task_ms.max"),
            }
        },
    ),
    ("W11 with 512 jobs that take turns", "diagnostic", ["adaptive-jobs512"], {"W11": LATE}),
    (
        "`nn` end-to-end test",
        "e2e",
        ["cap32", "cap4096", "adaptive"],
        {
            "nn": {
                "test s": get("seconds"),
                "scheduler CPU s": get("cpu_seconds.scheduler"),
                "storage CPU s": get("cpu_seconds.storage"),
            }
        },
    ),
]


def print_margins(path):
    runs = defaultdict(list)
    for run in read_lines(path):
        runs[run["case"]].append(run)
    print("### Lowest queue margin over the floor\n")
    print("| case | n | floor | lowest margin | runs below 0 | 100 ms intervals below 0 | worst |")
    print("|---|---|---|---|---|---|---|")
    for case in ALL_CASES:
        lines = [
            line
            for run in runs[case]
            for line in stats_in(run, list(windows(run["metrics"])))
            if line.get("min_margin") is not None
        ]
        if not lines:
            continue
        margins = [MARGIN(run) for run in runs[case]]
        num_below = sum(line["min_margin"] < 0 for line in lines)
        floors = sorted({line["floor"] for line in lines})
        floor = f"{floors[0]:,}" if len(floors) == 1 else f"{floors[0]:,} to {floors[-1]:,}"
        print(
            f"| {case} | {len(runs[case])} | {floor} | {cell(margins)} "
            f"| {sum(margin < 0 for margin in margins)} "
            f"| {num_below} of {len(lines)} | {min(margins):,} |"
        )
    print()


def main():
    root = Path(sys.argv[1])
    for title, block, variants, families in TABLES:
        runs = defaultdict(list)
        for variant in variants:
            for run in read_lines(root / block / f"{variant}.jsonl"):
                runs[run["case"], variant].append(run)
        print(f"### {title}\n")
        print("| case | metric | n | " + " | ".join(variants) + " |")
        print("|---|---|---|" + "---|" * len(variants))
        present = {case for case, _ in runs}
        cases = [case for case in [*ALL_CASES, "nn"] if case in present]
        for prefix, metrics in families.items():
            for case in cases:
                if not is_selected(case, [prefix]):
                    continue
                counts = sorted({len(runs[case, name]) for name in variants} - {0})
                for metric, read in metrics.items():
                    cells = [cell([read(run) for run in runs[case, name]]) for name in variants]
                    if all(value == "-" for value in cells):
                        continue
                    count = "/".join(map(str, counts))
                    print(f"| {case} | {metric} | {count} | {' | '.join(cells)} |")
        print()
        if block == "matrix" and title.startswith("W9"):
            print_margins(root / "margin" / "adaptive-stats.jsonl")


if __name__ == "__main__":
    main()
