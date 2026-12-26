# spider-scheduler-bench

A black-box benchmark of the scheduler service. It spawns a scheduler binary, serves it a mock
storage service, connects mock execution managers to it over gRPC, and checks that every ready task
was dispatched exactly once.

## Usage

```bash
cargo build --release -p spider-scheduler -p spider-scheduler-bench

# One run, printed as JSON. `--help` lists the workloads and their options.
target/release/spider-scheduler-bench run \
  --scheduler target/release/spider-scheduler \
  --config components/spider-scheduler-bench/config/baseline.yaml \
  --set runtime.scheduler.config.dispatch_queue_capacity=1024 \
  late-arrival --ems 1024

# The whole matrix for one variant, one JSON line per run. A call stops after about a minute with
# exit status 3; repeat it until it returns 0. `--help` lists the predefined variants; `--config`,
# `--label` and `--set` describe any other.
cd components/spider-scheduler-bench
scripts/sweep.py --harness ../../target/release/spider-scheduler-bench \
  --scheduler ../../target/release/spider-scheduler \
  --variant adaptive --out-dir results/my-variant

# Markdown tables of `median [min, max]`, one row per variant.
scripts/tables.py results/baseline/*.jsonl results/my-variant/*.jsonl
```

`--scheduler null` runs a FIFO scheduler without any policy, which shows the ceiling of the harness.

Don't run two benchmarks at once: a run at 1024 execution managers uses the whole machine.

## Workloads

| ID  | Subcommand                    | Question                                                         |
|-----|-------------------------------|------------------------------------------------------------------|
| W1  | `throughput`                  | How fast can a deep backlog be dispatched?                       |
| W2  | `late-arrival`                | How long does a job wait behind one that saturates the fleet?    |
| W3  | `sparse`                      | How long does a lone task take to reach an idle fleet?           |
| W4  | `rounds`                      | What does each dependency level add to a job's makespan?         |
| W5  | `termination`                 | How many tasks of a terminated job are still dispatched?         |
| W6  | `elasticity`                  | Do throughput and latency hold when the fleet grows and shrinks? |
| W7  | `group-fairness`              | How is the fleet shared between groups with unequal backlogs?    |
| W8  | `idle`                        | What does waiting cost?                                          |
| W9  | `burst`, `growth`             | Does every execution manager get a task when all call at once?   |
| W10 | `trickle`                     | What does a steady stream of single tasks cost?                  |
| W11 | `late-arrival --older-jobs N` | How long does a job wait behind many others?                     |
| W12 | `pinned-only`                 | Do pinned execution managers starve behind groups nobody serves? |
| W13 | `flood`                       | Do calls stall while many small jobs join a deep backlog?        |

Per-request events of the scheduler moved from the info to the debug level along with the adaptive
policy, so a comparison at `--log-level info` has to separate the two: run `cap4096-info` with the
unmodified scheduler, and `cap4096-info-new-binary` with the scheduler that `adaptive-info` uses.
`cap4096-jobs256` gives the old policy the same number of jobs that take turns as the adaptive one,
which W11 needs.

The `R-*` cases repeat W3, W4 and W10 with a simulated round trip to storage, and the variant
`adaptive-stats` records the scheduler's periodic stats. Both run only when asked for by name, and
so does W13, whose backlog the unmodified scheduler does not survive.

The variant `single-lock` needs a scheduler built from the branch
`scheduler-single-lock-experiment`.

`scripts/compare.py` runs the whole comparison between these variants, interleaved and in blocks, and
`scripts/e2e.py` times the `nn` end-to-end test with real services. `results/final` holds their
output and the conclusions, and `scripts/summary.py` prints its summary tables.

## Extending the mock storage

`MockStorage` in `src/storage.rs` owns the ready lanes and the termination lane. Workloads only call
its `push_*` and `terminate` methods, so a new transport is a new gRPC method that reads the same
state. `--storage-refuses` makes the mock answer `PollInbound` or `StreamInbound` as an older
storage service does, and `--storage-break-ms` breaks every storage connection at that interval. The
scheduler runs with `RUST_LOG=warn` unless `--log-level` says otherwise.

Each sweep line records `clock_rate`, the speed of `CLOCK_MONOTONIC` against real time. A virtual
machine may slew that clock by up to 10%, which scales every duration and rate alike, so compare
only runs with the same rate. The lines in `results/baseline` predate the field; the rate was 0.9
when it was checked right after that sweep.
