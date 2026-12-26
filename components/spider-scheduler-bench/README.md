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
# exit status 3; repeat it until it returns 0.
cd components/spider-scheduler-bench
scripts/sweep.py --harness ../../target/release/spider-scheduler-bench \
  --scheduler ../../target/release/spider-scheduler \
  --config config/baseline.yaml --label my-variant --out-dir results/my-variant

# Markdown tables of `median [min, max]`, one row per variant.
scripts/tables.py results/baseline/*.jsonl results/my-variant/*.jsonl
```

`--scheduler null` runs a FIFO scheduler without any policy, which shows the ceiling of the harness.

Don't run two benchmarks at once: a run at 1024 execution managers uses the whole machine.

## Workloads

| ID | Subcommand       | Question                                                             |
|----|------------------|----------------------------------------------------------------------|
| W1 | `throughput`     | How fast can a deep backlog be dispatched?                           |
| W2 | `late-arrival`   | How long does a job wait behind one that saturates the fleet?        |
| W3 | `sparse`         | How long does a lone task take to reach an idle fleet?               |
| W4 | `rounds`         | What does each dependency level add to a job's makespan?             |
| W5 | `termination`    | How many tasks of a terminated job are still dispatched?             |
| W6 | `elasticity`     | Do throughput and latency hold when the fleet grows and shrinks?     |
| W7 | `group-fairness` | How is the fleet shared between groups with unequal backlogs?        |
| W8 | `idle`           | What does waiting cost?                                              |

## Extending the mock storage

`MockStorage` in `src/storage.rs` owns the ready lanes and the termination log. Workloads only call
its `push_*` and `terminate` methods, so a new transport is a new gRPC method that reads the same
state. The scheduler runs with `RUST_LOG=warn` unless `--log-level` says otherwise.

Each sweep line records `clock_rate`, the speed of `CLOCK_MONOTONIC` against real time. A virtual
machine may slew that clock by up to 10%, which scales every duration and rate alike, so compare
only runs with the same rate. The lines in `results/baseline` predate the field; the rate was 0.9
when it was checked right after that sweep.
