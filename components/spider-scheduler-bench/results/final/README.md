# Final comparison

Five variants and a ceiling, measured on one day with the same harness binary and with the variants
of every case interleaved.

| Variant | Scheduler | Settings |
|---|---|---|
| `cap32` | unmodified, `fc50d33a` | the shipped defaults: a dispatch queue of 32, 5 ms ticks, 10 ms polls, 16 jobs that take turns |
| `tuned` | unmodified | queue of 1024, 1 ms ticks, 1 ms polls, 256 jobs that take turns |
| `cap4096` | unmodified | the shipped defaults with a queue of 4096 |
| `adaptive` | `55d85afb` | `adaptive_round_robin` with its defaults |
| `single-lock` | `3b3f5ec8` | `single_lock_round_robin` with its defaults: no dispatch queue, one lock around the job table |
| `null` | the harness | a FIFO queue without a policy, the ceiling of the harness |

`summary.md` has one column per variant, `tables.md` every metric, and the directories the raw runs.

## Findings

1. **The problem of the shipped configuration is its queue of 32 with 5 ms ticks.** It dispatches
   about 2,400 tasks per second of one group whatever the fleet, so 1024 execution managers with
   5 ms tasks are 98.5% idle, and the `nn` test takes 61.8 s. Raising only the queue to 4096 brings
   the test to 11.7 s; `adaptive` takes 11.6 s, which is no difference, and uses 9% more scheduler
   CPU.
2. **`adaptive` does not raise the peak throughput.** At 1024 execution managers and 0 ms tasks it
   is 2 to 5% above `cap4096`, near the ceiling of the harness. Confined to 4 CPUs, all variants
   including `null` reach 122,000 to 124,000 tasks per second, so the limit is not the
   policy but what they share, mostly gRPC.
3. **What `adaptive` buys over `cap4096` is latency.** A late job starts after 1 to 7 ms instead of
   48 to 2,746 ms (20 ms tasks), a lone task is dispatched in 0.35 ms instead of 10.8 ms, a chain of
   5 ms tasks takes 1.06x instead of 2.44x its ideal time, and a terminated job stops at once
   instead of running all of its 5,000 buffered tasks.
4. **No call went without a task in any W9 run of `adaptive` or `single-lock`**, with bursts of 1.0
   and 1.5 calls per execution manager, 64 to 1024 of them, pinned ones, 64 groups, and single-task
   jobs. `cap4096` also passes with up to 4 groups, but with 64 groups 56 to 86% of its pinned calls
   are empty.
5. **The queue itself does fall below 1.5x at times.** See the margins below. Without pinned
   execution managers, a burst of 1.5 calls per execution manager takes the queue below the floor by
   up to 16% of it. With pinned ones the lowest margin was -33 entries (64 pinned, reserve floor 96)
   and -125 (256 pinned, reserve floor 384). `min_margin` does not record which part fell short; if
   it was the reserve, that is about a third of its floor. At 16 and 64 execution managers with 0 ms
   tasks, and once during the flood of jobs, the queue was found empty.
6. **`single-lock` matches `adaptive` nearly everywhere with far less code** (about 600 lines
   against 2,300, without tests, comments and blank lines), and the case meant to hurt a lock does
   not favour the lanes clearly. While 1M tasks and 300,000 one-task jobs arrive it is 8% faster
   than `adaptive`, with lower p99, p99.9 and maximum latencies. With 500,000 one-task jobs it is
   10% slower and its median latency is 3.60 ms against 2.91 ms, but its p99.9 is 13.3 ms against
   21.8 ms and its maximum 24.5 ms against 42.2 ms. It gives up one guarantee: a task already handed
   to a waiting request is still dispatched if its job closes before that request wakes up.
7. **`adaptive` still starves a job behind 256 older ones of its group**, because at most 256 jobs
   per group take turns. With `active_job_list_capacity: 512` the same job starts after 12.6 ms.
   `single-lock` has no such limit and needs 23 ms.
8. **At `RUST_LOG=info` the gain comes from the log change, not from the policy.** The unmodified
   binary drops to 47,000 tasks per second because it logs about 800,000 lines in a run. The old
   policy on the new binary reaches 317,000 and `adaptive` 325,000.

## Acceptance

| Metric | Required | Measured for `adaptive` | Met |
|---|---|---|---|
| W9, calls without a task, 1.0x and 1.5x, all sizes | 0% in every round | 0% in all 60 burst runs, and in 60 more with stats on | yes |
| W9, pinned calls without a task | 0% | 0% in all runs | yes |
| Lowest `min_margin`, W1 | at least 0 | 16 EMs: -12 [-24, 2]; 64 EMs: -30 [-96, -17]; every other case at least 0 | **no** |
| Lowest `min_margin`, W6 steady | at least 0 | 4 | yes |
| W1 against `cap4096` | within 5% at every size | -1.1% to +4.8% | yes |
| W1 at 1024 EMs on 4 CPUs, CPU per task | within 10% of `null` | 32.4 against 32.8 us (0 ms tasks), 29.3 against 28.5 us (5 ms) | yes |
| W2 with 20 ms tasks, first dispatch p50 | at most 5 ms | 256 EMs: 3.55 ms; 1024 EMs: 1.46 ms; 16 EMs: 6.68 ms, or 5.95 ms spread | **not at 16 EMs** |
| W2 with 1 s tasks, 256 EMs, p50 | below 50 ms | spread 4.94 ms, lockstep 889 ms | **spread only** |
| W3 p50 | at most 1 ms | 0.346 ms | yes |
| W4 chain, slowdown | at most `null` (1.24) | 1.06 | yes |
| W5 without cleanup, dead dispatches | below 1% of the backlog | 0 of 4,933; at most 1 in the ablation runs | yes |
| W6 probe p50 at 16 EMs | at most 5 ms | 7.51 [3.95, 7.64] ms before the growth, 3.41 [3.35, 6.6] ms after it | **not before the growth** |
| W8 storage polls/s | at most 2 | 1 | yes |
| Backlog of 1M tasks | completes, exactly once | completes in all 3 runs; the unmodified scheduler exits | yes |

- `min_margin` is the depth found when a refill starts minus 1.5x the executors, so it can be
  negative although no call was turned away. It does not apply to `single-lock`, which has no
  dispatch queue; its share of empty calls in W9 is 0%.
- In lockstep, all execution managers take their tasks at the same moment, so a late job has to wait
  for them to finish: 889 ms is what remains of the 1 s tasks when the job arrives. `single-lock`
  waits as long. `cap32` starts the job after 16 ms at 1024 execution managers only because it
  leaves a part of the fleet idle.
- At 16 execution managers a late job is already next in line (it is overtaken by one older task),
  so the 6 to 7 ms are the wait for an execution manager to finish a 20 ms task. `single-lock` has
  4.7 ms with an overlapping range.

## What the ablations show

| Switched off | Effect | No effect on |
|---|---|---|
| Lanes (FIFO) | A late job waits 57 to 62 ms with 20 ms tasks and 2.7 to 2.9 s with 1 s tasks, at every fleet size; 1.3 s after the fleet has shrunk to 16 | W2 with the late job in another group |
| Event-driven refills (5 ms ticks) | W3 3.44 instead of 0.37 ms, W4 1.64x instead of 1.07x, 35% less throughput at 256 EMs | Throughput at 1024 EMs, empty calls in W9 |
| Queue that follows the fleet, fixed at 32 | 70% of the calls empty at 1.5x and 1024 EMs, 10% less throughput | W6 |
| Same, fixed at 1024 | 3 to 4% of the calls empty at 1.5x and 1024 EMs | The latency of late jobs: the lanes, not a short queue, keep it low |
| Reserve for pinned EMs | 31 to 57% of the pinned calls empty with 64 groups | W9 with 4 groups, W7, W12 |
| Termination | All 5,000 buffered tasks of a terminated job run | A terminated job with a cleanup task |
| `PollInbound` (legacy polls) | W3 5.7 instead of 0.37 ms, W4 1.90x instead of 1.07x, 259 instead of 1 idle polls/s | - |
| Adaptive headroom | The lowest margin at 1024 EMs and 0 ms tasks falls from 1,501 above the floor to an empty queue | Empty calls in W9, throughput (within 2%), W6 |

The adaptive headroom earned nothing that an execution manager would notice in these workloads.

**Long poll against stream.** Both give the same latency for lone tasks and chains at 0, 1 and 5 ms
round trips. At 20,000 single tasks per second the stream is faster by 0.14, 0.38 and 1.4 ms at the
median, and costs the storage service 4 to 8 times the CPU per task.

**Cost of the long poll.** In the same trickle without a round trip, `adaptive` uses 129 us of
scheduler CPU per task against 83 us for `cap4096`, because it polls about 4,000 times per second.

## Method

- AMD Ryzen 9 9950X3D, 32 threads, 47 GiB, Linux 6.18 in a WSL2 virtual machine. The harness and
  the scheduler share all CPUs. With `--scheduler-cpus=0-3` only the scheduler is confined; the
  harness may still run on those CPUs, which are 2 cores with 2 threads each.
- Release builds with rustc 1.101.0. `RUST_LOG=warn` except in the `info-logging` block, and in the
  stats runs, which also log `spider_scheduler::stats=info` and are not used for throughput.
- `scripts/compare.py` runs all variants of a case back to back and rotates their order with the
  case and the repeat. 3 repeats, and 5 for W2, W3, W9, `info-logging`, `4cpu`, `flood` and the
  `nn` test.
- Before each run it waits until the machine uses less than half a core. During each run it records
  the CPU time of all other processes. The highest was 0.06 cores, so no run was discarded or
  repeated. It cannot see the load of the Windows host; a fixed single-threaded loop before each run
  took 4.6 ms at the median and at most 6.2 ms.
- **Clock.** `CLOCK_MONOTONIC` ran at 0.90 to 0.99x real time in the first three repeats of the
  matrix (0.90x at the median), at 0.92 to 1.05x in the last two, and at 1.0x in every other block.
  It was not adjusted by hand. Durations and rates are in that clock, timers included. "Tasks per
  real s" corrects the rate. Compare numbers within a block rather than between blocks.
- Every run checks that each task was dispatched exactly once: 1,924 runs with 417 million
  dispatches, and violations only in the 3 runs in which the unmodified scheduler exits on the 1M
  backlog.
- The starvation cases stop after 20 s, so their latencies are lower bounds.
- The `backlog` block, the 512-job diagnostic and the `nn` test ran after the other blocks. Nothing
  was tuned between or after the runs. One pilot of the `nn` test was used to fix its script and is
  not included: 11.5 s for `cap4096`, 12.0 s for `adaptive`, 62.0 s for `cap32`.
- In the `nn` test the storage service and the execution managers are those of the prototype for all
  variants; only the scheduler changes.

## Not covered

- Real networks, several machines, or a scheduler with its own CPUs.
- Real services with more than 16 execution managers, or with pinned ones.
- The reason why the lanes fall behind while hundreds of thousands of jobs arrive. The stats show
  that a refill pass then mostly takes 20 to 50 ms, at worst more than 100 ms, instead of 1 ms, with
  refills in between. This lasts until 1 to 2 s after the last job has arrived. No profile was
  taken.
- The reason for the empty queue at 16 and 64 execution managers. At 170,000 tasks per second a
  queue of 176 lasts 1 ms, so a short delay of the core thread is enough, but this was not traced.

## Commands

```bash
# In the prototype and in the branch `scheduler-single-lock-experiment`; OLD is built at fc50d33a.
cargo build --release -p spider-scheduler -p spider-scheduler-bench

cd components/spider-scheduler-bench
# A call stops after about a minute with exit status 3; repeat it until it returns 0.
scripts/compare.py --harness $HARNESS --old $OLD --new $NEW --single-lock $SINGLE_LOCK \
  --out-dir results/final

# Diagnostic: more jobs that take turns.
scripts/sweep.py --harness $HARNESS --scheduler $NEW --variant adaptive --label adaptive-jobs512 \
  --set runtime.scheduler.config.active_job_list_capacity=512 --only W11-many-jobs-256 \
  --out-dir results/final/diagnostic

# The `nn` test. BIN_DIR holds the release builds of spider-storage, spider-execution-manager and
# spider-task-executor, PACKAGE_DIR holds nn/libnn.so, and NN_TEST is the binary that
# `cargo test --release --no-run -p e2e --test nn` builds.
scripts/e2e.py --old $OLD --new $NEW --bin-dir $BIN_DIR --test-binary $NN_TEST \
  --package-dir $PACKAGE_DIR --out-dir results/final/e2e --repeats 5

scripts/summary.py results/final
scripts/tables.py results/final/matrix/*.jsonl
```
