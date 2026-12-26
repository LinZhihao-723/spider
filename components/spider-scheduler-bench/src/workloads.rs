//! The workloads, each of which drives the mock storage and the fleet, then interprets the trace.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::bail;
use clap::Subcommand;
use rand::Rng;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;
use tokio::sync::Barrier;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::task::JoinSet;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;
use tokio_util::sync::DropGuard;

use crate::analysis::Trace;
use crate::analysis::jain_index;
use crate::analysis::millis;
use crate::analysis::summarize;
use crate::analysis::unix_millis;
use crate::fleet::Call;
use crate::fleet::Fleet;
use crate::fleet::ManualEm;
use crate::scheduler_process::SchedulerProcess;
use crate::scheduler_process::cpu_seconds;
use crate::scheduler_process::thread_cpu_seconds;
use crate::storage::Job;
use crate::storage::MockStorage;
use crate::storage::STORAGE_THREAD_NAME;
use crate::storage::TaskKey;

/// The workload to run.
#[derive(Clone, Debug, Serialize, Subcommand)]
pub enum Workload {
    /// W1: a backlog that never runs dry, split over one job per resource group.
    Throughput {
        #[arg(long, default_value_t = 256)]
        ems: usize,
        #[arg(long, default_value_t = 0)]
        task_ms: u64,
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
        #[arg(long, default_value_t = 16384)]
        depth: u64,
        #[arg(long, default_value_t = 1)]
        groups: u64,
    },

    /// W2, W11: short jobs arriving one after another behind jobs that saturate the fleet, the
    /// first of them about 100 ms after the saturating jobs.
    LateArrival {
        #[arg(long, default_value_t = 256)]
        ems: usize,
        #[arg(long, default_value_t = 20)]
        task_ms: u64,
        #[arg(long, default_value_t = 5)]
        trials: usize,
        #[arg(long, default_value_t = 8192)]
        depth: u64,
        #[arg(long, default_value_t = 1000)]
        late_tasks: u64,
        #[arg(long)]
        other_group: bool,
        /// The number of saturating jobs, which share `depth`.
        #[arg(long, default_value_t = 1)]
        older_jobs: u64,
        /// Let each execution manager finish its first task at a random time, so that they do not
        /// all work in lockstep.
        #[arg(long)]
        spread: bool,
    },

    /// W3: single-task jobs arriving at random phases on an idle fleet.
    Sparse {
        #[arg(long, default_value_t = 64)]
        ems: usize,
        #[arg(long, default_value_t = 100)]
        samples: usize,
    },

    /// W4: rounds of `width` tasks, each made ready when the previous round has finished.
    Rounds {
        #[arg(long, default_value_t = 64)]
        ems: usize,
        #[arg(long, default_value_t = 1)]
        width: u64,
        #[arg(long, default_value_t = 100)]
        rounds: usize,
        #[arg(long, default_value_t = 5)]
        task_ms: u64,
    },

    /// W5: a job with a deep backlog terminates while another job goes on.
    Termination {
        #[arg(long, default_value_t = 64)]
        ems: usize,
        #[arg(long, default_value_t = 10)]
        task_ms: u64,
        #[arg(long, default_value_t = 5000)]
        depth: u64,
        /// Give the terminated job a cleanup task, which existing schedulers do hear about.
        #[arg(long)]
        with_cleanup: bool,
    },

    /// W6: the fleet steps from `low` to `high` and back while probe jobs arrive.
    Elasticity {
        #[arg(long, default_value_t = 16)]
        low: usize,
        #[arg(long, default_value_t = 1024)]
        high: usize,
        #[arg(long, default_value_t = 20)]
        task_ms: u64,
        #[arg(long, default_value_t = 3.0)]
        phase_seconds: f64,
        #[arg(long, default_value_t = 8192)]
        depth: u64,
    },

    /// W7: four groups with backlogs in the ratio 1:2:4:8, served by general and pinned execution
    /// managers.
    GroupFairness {
        #[arg(long, default_value_t = 192)]
        general_ems: usize,
        #[arg(long, default_value_t = 64)]
        pinned_ems: usize,
        /// Pin every pinned execution manager to the first group instead of spreading them.
        #[arg(long)]
        skewed_pins: bool,
        #[arg(long, default_value_t = 20)]
        task_ms: u64,
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
        #[arg(long, default_value_t = 1024)]
        base_depth: u64,
    },

    /// W8: a waiting fleet and no task.
    Idle {
        #[arg(long, default_value_t = 256)]
        ems: usize,
        #[arg(long, default_value_t = 4.0)]
        seconds: f64,
    },

    /// W9: rounds of simultaneous no-wait calls against a deep backlog.
    Burst {
        #[arg(long, default_value_t = 256)]
        ems: usize,
        /// Execution managers pinned to the first group, which call 1 ms after the general ones.
        #[arg(long, default_value_t = 0)]
        pinned_ems: usize,
        #[arg(long, default_value_t = 1)]
        groups: u64,
        #[arg(long, default_value_t = 1.0)]
        calls_per_em: f64,
        #[arg(long, default_value_t = 20)]
        gap_ms: u64,
        #[arg(long, default_value_t = 200)]
        rounds: usize,
        #[arg(long, default_value_t = 10)]
        depth_per_em: u64,
        /// Split the backlog into jobs of this many tasks instead of one job per group.
        #[arg(long)]
        tasks_per_job: Option<NonZeroU64>,
    },

    /// W9: a small known fleet and many unknown execution managers all call at once.
    Growth {
        #[arg(long, default_value_t = 16)]
        initial_ems: usize,
        #[arg(long, default_value_t = 1024)]
        ems: usize,
        #[arg(long, default_value_t = 10)]
        depth_per_em: u64,
    },

    /// W10: tasks becoming ready one by one at a steady rate that leaves the fleet mostly idle.
    Trickle {
        #[arg(long, default_value_t = 1024)]
        ems: usize,
        #[arg(long, default_value_t = 5)]
        task_ms: u64,
        #[arg(long, default_value_t = 20_000)]
        rate: u32,
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
    },

    /// W12: four groups with backlogs, and execution managers for the first one only.
    PinnedOnly {
        #[arg(long, default_value_t = 64)]
        ems: usize,
        #[arg(long, default_value_t = 20)]
        task_ms: u64,
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
        #[arg(long, default_value_t = 4096)]
        depth: u64,
    },

    /// W13: a deep backlog and a flood of single-task jobs arriving at a busy fleet.
    Flood {
        #[arg(long, default_value_t = 1024)]
        ems: usize,
        #[arg(long, default_value_t = 0)]
        task_ms: u64,
        /// The tasks of one job that become ready together when the measurement starts.
        #[arg(long, default_value_t = 1_000_000)]
        backlog: u64,
        #[arg(long, default_value_t = 300_000)]
        jobs: u64,
        /// The time over which the single-task jobs arrive.
        #[arg(long, default_value_t = 1.5)]
        arrival_seconds: f64,
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
    },
}

impl Workload {
    pub const fn max_ems(&self) -> usize {
        match self {
            Self::Throughput { ems, .. }
            | Self::LateArrival { ems, .. }
            | Self::Sparse { ems, .. }
            | Self::Rounds { ems, .. }
            | Self::Termination { ems, .. }
            | Self::Idle { ems, .. }
            | Self::Growth { ems, .. }
            | Self::Trickle { ems, .. }
            | Self::PinnedOnly { ems, .. }
            | Self::Flood { ems, .. } => *ems,
            Self::Burst {
                ems, pinned_ems, ..
            } => *ems + *pinned_ems,
            Self::Elasticity { low, high, .. } => *low + *high,
            Self::GroupFairness {
                general_ems,
                pinned_ems,
                ..
            } => *general_ems + *pinned_ems,
        }
    }

    pub const fn is_spread(&self) -> bool {
        matches!(self, Self::LateArrival { spread: true, .. })
    }

    pub const fn task_duration(&self) -> Duration {
        match self {
            Self::Throughput { task_ms, .. }
            | Self::LateArrival { task_ms, .. }
            | Self::Rounds { task_ms, .. }
            | Self::Termination { task_ms, .. }
            | Self::Elasticity { task_ms, .. }
            | Self::GroupFairness { task_ms, .. }
            | Self::Trickle { task_ms, .. }
            | Self::PinnedOnly { task_ms, .. }
            | Self::Flood { task_ms, .. } => Duration::from_millis(*task_ms),
            Self::Sparse { .. } | Self::Idle { .. } | Self::Burst { .. } | Self::Growth { .. } => {
                Duration::ZERO
            }
        }
    }

    /// Runs the workload to completion.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The workload's metrics.
    /// * The fleet's trace.
    #[allow(clippy::too_many_lines)]
    pub async fn run(
        &self,
        storage: &MockStorage,
        fleet: Fleet,
        scheduler: &mut SchedulerProcess,
    ) -> anyhow::Result<(Value, Trace)> {
        let bench = Bench {
            storage: storage.clone(),
            fleet,
            scheduler,
        };
        match *self {
            Self::Throughput {
                ems,
                seconds,
                depth,
                groups,
                ..
            } => bench.throughput(ems, seconds, depth, groups).await,
            Self::LateArrival {
                ems,
                trials,
                depth,
                late_tasks,
                other_group,
                older_jobs,
                ..
            } => {
                let late_group = if other_group { 2 } else { 1 };
                bench
                    .late_arrival(ems, trials, depth, late_tasks, late_group, older_jobs)
                    .await
            }
            Self::Sparse { ems, samples } => bench.sparse(ems, samples).await,
            Self::Rounds {
                ems, width, rounds, ..
            } => bench.rounds(ems, width, rounds).await,
            Self::Termination {
                ems,
                depth,
                with_cleanup,
                ..
            } => bench.termination(ems, depth, with_cleanup).await,
            Self::Elasticity {
                low,
                high,
                phase_seconds,
                depth,
                ..
            } => bench.elasticity(low, high, phase_seconds, depth).await,
            Self::GroupFairness {
                general_ems,
                pinned_ems,
                skewed_pins,
                seconds,
                base_depth,
                ..
            } => {
                bench
                    .group_fairness(general_ems, pinned_ems, skewed_pins, seconds, base_depth)
                    .await
            }
            Self::Idle { ems, seconds } => bench.idle(ems, seconds).await,
            Self::Burst {
                ems,
                pinned_ems,
                groups,
                calls_per_em,
                gap_ms,
                rounds,
                depth_per_em,
                tasks_per_job,
            } => {
                let plan = BurstPlan {
                    ems,
                    pinned_ems,
                    groups,
                    calls_per_em,
                    gap: Duration::from_millis(gap_ms),
                    rounds,
                    depth: depth_per_em * (ems + pinned_ems) as u64,
                    tasks_per_job,
                };
                bench.burst(plan).await
            }
            Self::Growth {
                initial_ems,
                ems,
                depth_per_em,
            } => {
                bench
                    .growth(initial_ems, ems, depth_per_em * ems as u64)
                    .await
            }
            Self::Trickle {
                ems, rate, seconds, ..
            } => bench.trickle(ems, rate, seconds).await,
            Self::PinnedOnly {
                ems,
                seconds,
                depth,
                ..
            } => bench.pinned_only(ems, seconds, depth).await,
            Self::Flood {
                ems,
                backlog,
                jobs,
                arrival_seconds,
                seconds,
                ..
            } => {
                bench
                    .flood(ems, backlog, jobs, arrival_seconds, seconds)
                    .await
            }
        }
    }
}

const WARM_UP: Duration = Duration::from_secs(1);

/// How long after a W6 step the fleet counts as still changing: a departing execution manager may
/// sit out one long poll first.
const RAMP: Duration = Duration::from_secs(1);

const DRAIN_TIMEOUT: Duration = Duration::from_secs(40);

const STARVATION_TIMEOUT: Duration = Duration::from_secs(20);

const BURST_WARM_UP: Duration = Duration::from_millis(200);
const PINNED_BURST_DELAY: Duration = Duration::from_millis(1);
const GROWTH_CALL_WAIT: Duration = Duration::from_secs(1);

const DUPLICATE_GRACE: Duration = Duration::from_millis(100);
const REFILL_INTERVAL: Duration = Duration::from_millis(1);

const FLOOD_STANDING_DEPTH: u64 = 16_384;

/// The number of trailing dispatches per running job over which W2 measures the late job's share.
const SHARE_WINDOW_PER_JOB: usize = 16;

/// The part of an even share at which the late job counts as having its fair share.
const FAIR_SHARE: f64 = 0.9;

struct BurstPlan {
    ems: usize,
    pinned_ems: usize,
    groups: u64,
    calls_per_em: f64,
    gap: Duration,
    rounds: usize,
    depth: u64,
    tasks_per_job: Option<NonZeroU64>,
}

impl BurstPlan {
    fn num_calls(&self, num_ems: usize) -> usize {
        ceil_to_usize(self.calls_per_em * num_ems as f64)
    }
}

struct Bench<'scheduler_lifetime> {
    storage: MockStorage,
    fleet: Fleet,
    scheduler: &'scheduler_lifetime mut SchedulerProcess,
}

impl Bench<'_> {
    async fn throughput(
        mut self,
        ems: usize,
        seconds: f64,
        depth: u64,
        groups: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        let refills: Vec<_> = (1..=groups)
            .map(|rg| {
                let job = self.storage.create_job(rg, None);
                self.keep_backlog(&job, depth / groups)
            })
            .collect();
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let scheduler_cpu_before = self.scheduler.cpu_seconds();
        let harness_cpu_before = cpu_seconds(std::process::id());
        let from = Instant::now();
        sleep(Duration::from_secs_f64(seconds)).await;
        let to = Instant::now();
        let scheduler_cpu = self.scheduler.cpu_seconds() - scheduler_cpu_before;
        let harness_cpu = cpu_seconds(std::process::id()) - harness_cpu_before;
        drop(refills);
        let trace = self.drain().await?;
        let mut metrics = trace.window(from, to);
        let elapsed = (to - from).as_secs_f64();
        metrics["scheduler_cpu_cores"] = json!(scheduler_cpu / elapsed);
        metrics["harness_cpu_cores"] = json!(harness_cpu / elapsed);
        Ok((metrics, trace))
    }

    async fn late_arrival(
        mut self,
        ems: usize,
        trials: usize,
        depth: u64,
        late_tasks: u64,
        late_group: u64,
        num_older_jobs: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        self.fleet.start(ems, None);
        sleep(Duration::from_millis(200)).await;
        let older_jobs: Vec<_> = (0..num_older_jobs)
            .map(|_| self.storage.create_job(1, None))
            .collect();
        let older_job_ids = older_jobs[0].id..=older_jobs[older_jobs.len() - 1].id;
        let refill = self.keep_backlogs(older_jobs, depth / num_older_jobs);
        let from = Instant::now();
        let mut arrivals = Vec::with_capacity(trials);
        let mut num_starved = 0;
        for _ in 0..trials {
            let jitter = rand::rng().random_range(0..20_000);
            sleep(Duration::from_millis(100) + Duration::from_micros(jitter)).await;
            let job_b = self.storage.create_job(late_group, None);
            arrivals.push((job_b.id, self.storage.push_ready(&job_b, late_tasks)));
            let starved_at = Instant::now() + STARVATION_TIMEOUT;
            while job_b.num_outstanding() > 0 {
                self.ensure_scheduler_is_running()?;
                if Instant::now() > starved_at && job_b.num_dispatched.load(Ordering::Acquire) == 0
                {
                    num_starved = 1;
                    break;
                }
                sleep(Duration::from_millis(1)).await;
            }
            if num_starved > 0 {
                break;
            }
        }
        let to = Instant::now();
        drop(refill);
        let trace = self.drain().await?;

        let mut first_dispatch = Vec::new();
        let mut overtaken_by = Vec::new();
        let mut fair_share = Vec::new();
        let share_window = SHARE_WINDOW_PER_JOB * (usize::try_from(num_older_jobs)? + 1);
        let num_late_in_share = ceil_to_usize(FAIR_SHARE * SHARE_WINDOW_PER_JOB as f64);
        for (job_id, ready_at) in arrivals {
            let first_at = trace
                .of_job(job_id)
                .next()
                .map_or(to, |dispatch| dispatch.received_at);
            first_dispatch.push(millis(ready_at, first_at));
            overtaken_by.push(
                trace
                    .dispatches
                    .iter()
                    .filter(|(dispatch, _)| {
                        older_job_ids.contains(&dispatch.job_id)
                            && (ready_at..first_at).contains(&dispatch.received_at)
                    })
                    .count() as f64,
            );
            let after_arrival = &trace.dispatches[trace
                .dispatches
                .partition_point(|(dispatch, _)| dispatch.received_at < ready_at)..];
            let late_positions: Vec<usize> = (0..after_arrival.len())
                .filter(|index| after_arrival[*index].0.job_id == job_id)
                .collect();
            let reached_at = late_positions
                .windows(num_late_in_share)
                .find(|positions| positions[num_late_in_share - 1] - positions[0] < share_window)
                .and_then(|positions| {
                    let end = positions[num_late_in_share - 1].max(share_window - 1);
                    Some(after_arrival.get(end)?.0.received_at)
                });
            if let Some(reached_at) = reached_at {
                fair_share.push(millis(ready_at, reached_at));
            }
        }
        let metrics = json!({
            "first_dispatch_ms": summarize(first_dispatch.clone()),
            "a_dispatched_before_b": summarize(overtaken_by),
            "fair_share_ms": summarize(fair_share),
            "first_trial_first_dispatch_ms": first_dispatch[0],
            "starved_trials": num_starved,
            "overall": trace.window(from, to),
        });
        Ok((metrics, trace))
    }

    async fn sparse(mut self, ems: usize, samples: usize) -> anyhow::Result<(Value, Trace)> {
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let mut arrivals = Vec::with_capacity(samples);
        for _ in 0..samples {
            let gap = rand::rng().random_range(20_000..60_000);
            sleep(Duration::from_micros(gap)).await;
            let job = self.storage.create_job(1, None);
            arrivals.push((job.id, self.storage.push_ready(&job, 1)));
        }
        let trace = self.drain().await?;
        let metrics = json!({ "ready_to_dispatched_ms": summarize(delays(&trace, &arrivals)) });
        Ok((metrics, trace))
    }

    async fn rounds(
        mut self,
        ems: usize,
        width: u64,
        rounds: usize,
    ) -> anyhow::Result<(Value, Trace)> {
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let job = self.storage.create_job(1, Some(sender));
        let mut round_ends = Vec::with_capacity(rounds);
        let from = Instant::now();
        for _ in 0..rounds {
            self.storage.push_ready(&job, width);
            for _ in 0..width {
                if tokio::time::timeout(DRAIN_TIMEOUT, receiver.recv())
                    .await
                    .is_err()
                {
                    bail!("a round did not finish");
                }
            }
            round_ends.push(Instant::now());
        }
        let makespan = millis(from, Instant::now());
        self.storage.push_commit(&job);
        let trace = self.drain().await?;

        let dispatches: Vec<_> = trace.of_job(job.id).collect();
        let mut overheads = Vec::with_capacity(rounds);
        let mut ideal = 0.0;
        let mut start = from;
        for (end, tasks) in round_ends
            .into_iter()
            .zip(dispatches.chunks(usize::try_from(width)?))
        {
            let longest = tasks
                .iter()
                .map(|dispatch| millis(dispatch.received_at, dispatch.finished_at))
                .fold(0.0, f64::max);
            ideal += longest;
            overheads.push(millis(start, end) - longest);
            start = end;
        }
        let metrics = json!({
            "makespan_ms": makespan,
            "ideal_ms": ideal,
            "slowdown": makespan / ideal,
            "round_overhead_ms": summarize(overheads),
        });
        Ok((metrics, trace))
    }

    async fn termination(
        mut self,
        ems: usize,
        depth: u64,
        with_cleanup: bool,
    ) -> anyhow::Result<(Value, Trace)> {
        let doomed = self.storage.create_job(1, None);
        let survivor = self.storage.create_job(1, None);
        let doomed_refill = self.keep_backlog(&doomed, depth);
        let survivor_refill = self.keep_backlog(&survivor, depth);
        self.fleet.start(ems, None);
        let from = Instant::now();
        sleep(WARM_UP).await;
        doomed_refill.stop().await;
        let num_buffered = doomed.num_outstanding();
        let terminated_at = self.storage.terminate(&doomed, with_cleanup);
        let mut last_progress = Instant::now();
        let mut last_count = doomed.num_dispatched.load(Ordering::Acquire);
        while last_progress.elapsed() < Duration::from_secs(1) {
            self.ensure_scheduler_is_running()?;
            sleep(Duration::from_millis(5)).await;
            let count = doomed.num_dispatched.load(Ordering::Acquire);
            if count != last_count {
                last_count = count;
                last_progress = Instant::now();
            }
        }
        let to = Instant::now();
        drop(survivor_refill);
        let trace = self.drain().await?;

        let dead: Vec<_> = trace
            .of_job(doomed.id)
            .filter(|dispatch| {
                dispatch.received_at > terminated_at && matches!(dispatch.task, TaskKey::Index(_))
            })
            .collect();
        let stopped_at = dead
            .last()
            .map_or(terminated_at, |dispatch| dispatch.received_at);
        let metrics = json!({
            "buffered_at_termination": num_buffered,
            "dead_dispatches": dead.len(),
            "dead_dispatch_fraction": dead.len() as f64 / num_buffered as f64,
            "stopped_after_ms": millis(terminated_at, stopped_at),
            "before": trace.window(from, terminated_at),
            "after": trace.window(terminated_at, to),
        });
        Ok((metrics, trace))
    }

    async fn elasticity(
        mut self,
        low: usize,
        high: usize,
        phase_seconds: f64,
        depth: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        let job = self.storage.create_job(1, None);
        let refill = self.keep_backlog(&job, depth);
        self.fleet.start(low, None);
        sleep(WARM_UP).await;
        let mut phases = Vec::new();
        for (name, ems) in [("low", low), ("high", high), ("low_again", low)] {
            let num_running = self.fleet.num_running();
            if ems > num_running {
                self.fleet.start(ems - num_running, None);
            } else {
                self.fleet.stop(num_running - ems);
            }
            let from = Instant::now();
            let steady_from = from + RAMP;
            let to = steady_from + Duration::from_secs_f64(phase_seconds);
            let mut probes = Vec::new();
            while Instant::now() < to {
                self.ensure_scheduler_is_running()?;
                let gap = rand::rng().random_range(80_000..120_000);
                sleep(Duration::from_micros(gap)).await;
                let probe = self.storage.create_job(1, None);
                probes.push((probe.id, self.storage.push_ready(&probe, 1)));
            }
            phases.push((
                name,
                [("ramp", from, steady_from), ("steady", steady_from, to)],
                probes,
            ));
        }
        drop(refill);
        self.fleet.start(high - low, None);
        let trace = self.drain().await?;
        let mut metrics = json!({});
        for (name, windows, probes) in phases {
            for (part, from, to) in windows {
                let arrivals: Vec<_> = probes
                    .iter()
                    .copied()
                    .filter(|(_, ready_at)| (from..to).contains(ready_at))
                    .collect();
                let mut window = trace.window(from, to);
                window["probe_ms"] = summarize(delays(&trace, &arrivals));
                metrics[name][part] = window;
            }
        }
        Ok((metrics, trace))
    }

    async fn group_fairness(
        mut self,
        general_ems: usize,
        pinned_ems: usize,
        skewed_pins: bool,
        seconds: f64,
        base_depth: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        const NUM_GROUPS: u64 = 4;

        let refills: Vec<_> = (0..NUM_GROUPS)
            .map(|index| {
                let job = self.storage.create_job(index + 1, None);
                self.keep_backlog(&job, base_depth << index)
            })
            .collect();
        self.fleet.start(general_ems, None);
        if skewed_pins {
            self.fleet.start(pinned_ems, Some(1));
        } else {
            for rg in 1..=NUM_GROUPS {
                self.fleet.start(pinned_ems / 4, Some(rg));
            }
        }
        sleep(WARM_UP).await;
        let from = Instant::now();
        sleep(Duration::from_secs_f64(seconds)).await;
        let to = Instant::now();
        drop(refills);
        let trace = self.drain().await?;

        let mut general = [0_u64; 4];
        let mut pinned = [0_u64; 4];
        for (dispatch, pinned_rg) in &trace.dispatches {
            if (from..to).contains(&dispatch.received_at) {
                let counts = if pinned_rg.is_some() {
                    &mut pinned
                } else {
                    &mut general
                };
                counts[usize::try_from(dispatch.rg - 1)?] += 1;
            }
        }
        let total: [u64; 4] = std::array::from_fn(|index| general[index] + pinned[index]);
        let mut metrics = trace.window(from, to);
        metrics["dispatched_per_group"] = json!(total);
        metrics["general_per_group"] = json!(general);
        metrics["pinned_per_group"] = json!(pinned);
        metrics["jain_total"] = json!(jain_index(&total));
        metrics["jain_general"] = json!(jain_index(&general));
        Ok((metrics, trace))
    }

    async fn idle(mut self, ems: usize, seconds: f64) -> anyhow::Result<(Value, Trace)> {
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let cpu_before = self.scheduler.cpu_seconds();
        let polls_before = self.storage.stats().num_polls();
        let from = Instant::now();
        sleep(Duration::from_secs_f64(seconds)).await;
        let elapsed = from.elapsed().as_secs_f64();
        let num_polls = self.storage.stats().num_polls() - polls_before;
        let cpu = self.scheduler.cpu_seconds() - cpu_before;
        let trace = self.drain().await?;
        let metrics = json!({
            "storage_polls_per_sec": num_polls as f64 / elapsed,
            "scheduler_cpu_ms_per_sec": cpu * 1e3 / elapsed,
        });
        Ok((metrics, trace))
    }

    async fn burst(mut self, plan: BurstPlan) -> anyhow::Result<(Value, Trace)> {
        let refill = plan.tasks_per_job.map_or_else(
            || {
                let jobs = (1..=plan.groups)
                    .map(|rg| self.storage.create_job(rg, None))
                    .collect();
                self.keep_backlogs(jobs, plan.depth)
            },
            |tasks_per_job| self.keep_small_jobs(plan.groups, plan.depth, tasks_per_job.get()),
        );
        let general = self.fleet.enlist_manual(plan.ems, None);
        let pinned = self.fleet.enlist_manual(plan.pinned_ems, Some(1));
        let ems: Vec<_> = general.iter().chain(&pinned).cloned().collect();
        introduce(&ems).await?;
        sleep(BURST_WARM_UP).await;

        let mut callers = Vec::new();
        for (class, delay) in [(&general, Duration::ZERO), (&pinned, PINNED_BURST_DELAY)] {
            let num_calls = plan.num_calls(class.len());
            callers.extend((0..num_calls).map(|index| (class[index % class.len()].clone(), delay)));
        }
        let barrier = Arc::new(Barrier::new(callers.len() + 1));
        let mut handles = Vec::with_capacity(callers.len());
        for (em, delay) in callers {
            let barrier = barrier.clone();
            handles.push(tokio::spawn(async move {
                let mut calls = Vec::with_capacity(plan.rounds);
                for _ in 0..plan.rounds {
                    barrier.wait().await;
                    if !delay.is_zero() {
                        sleep(delay).await;
                    }
                    calls.push(em.call(Duration::ZERO).await);
                    barrier.wait().await;
                }
                (em.pinned_rg.is_some(), calls)
            }));
        }
        let from = Instant::now();
        for _ in 0..plan.rounds {
            barrier.wait().await;
            barrier.wait().await;
            self.ensure_scheduler_is_running()?;
            if !plan.gap.is_zero() {
                sleep(plan.gap).await;
            }
        }
        let to = Instant::now();
        let mut general_calls = Vec::new();
        let mut pinned_calls = Vec::new();
        for handle in handles {
            let (is_pinned, calls) = handle.await?;
            if is_pinned {
                pinned_calls.push(calls);
            } else {
                general_calls.push(calls);
            }
        }
        drop(refill);
        sleep(DUPLICATE_GRACE).await;
        drop((general, pinned));
        self.fleet.dismiss_manual(ems).await?;
        self.fleet.start(plan.ems, None);
        let trace = self.drain().await?;

        let mut metrics = json!({
            "unix_ms": [unix_millis(from), unix_millis(to)],
            "general": summarize_burst(&general_calls, plan.rounds),
            "pinned": summarize_burst(&pinned_calls, plan.rounds),
        });
        general_calls.append(&mut pinned_calls);
        metrics["all"] = summarize_burst(&general_calls, plan.rounds);
        Ok((metrics, trace))
    }

    async fn growth(
        mut self,
        num_initial: usize,
        num_final: usize,
        depth: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        let job = self.storage.create_job(1, None);
        let refill = self.keep_backlog(&job, depth);
        let ems = self.fleet.enlist_manual(num_final, None);
        introduce(&ems[..num_initial]).await?;
        sleep(BURST_WARM_UP).await;

        let barrier = Arc::new(Barrier::new(num_final));
        let mut handles = Vec::with_capacity(num_final);
        for em in &ems {
            let em = em.clone();
            let barrier = barrier.clone();
            handles.push(tokio::spawn(async move {
                barrier.wait().await;
                let first_call = em.call(GROWTH_CALL_WAIT).await;
                em.start_heartbeats();
                let mut call = first_call;
                let deadline = first_call.requested_at + DRAIN_TIMEOUT;
                while !call.is_served && Instant::now() < deadline {
                    call = em.call(GROWTH_CALL_WAIT).await;
                }
                (first_call, call)
            }));
        }
        let mut released_at = None;
        let mut served_at = Vec::with_capacity(num_final);
        let mut num_first_calls_empty = 0;
        for handle in handles {
            let (first_call, last_call) = handle.await?;
            released_at = released_at
                .into_iter()
                .chain([first_call.requested_at])
                .min();
            num_first_calls_empty += usize::from(!first_call.is_served);
            if last_call.is_served {
                served_at.push(last_call.received_at);
            }
        }
        drop(refill);
        sleep(DUPLICATE_GRACE).await;
        self.fleet.dismiss_manual(ems).await?;
        self.fleet.start(num_final, None);
        let trace = self.drain().await?;

        let released_at = released_at.context("the fleet must not be empty")?;
        let served_after: Vec<f64> = served_at
            .iter()
            .map(|served_at| millis(released_at, *served_at))
            .collect();
        let metrics = json!({
            "unserved_ems": num_final - served_after.len(),
            "first_calls_empty": num_first_calls_empty,
            "all_served_ms": served_after.iter().copied().fold(0.0, f64::max),
            "served_after_ms": summarize(served_after),
        });
        Ok((metrics, trace))
    }

    async fn trickle(
        mut self,
        ems: usize,
        rate: u32,
        seconds: f64,
    ) -> anyhow::Result<(Value, Trace)> {
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let job = self.storage.create_job(1, None);
        let num_tasks = u32::try_from(ceil_to_usize(f64::from(rate) * seconds))?;
        let scheduler_cpu_before = self.scheduler.cpu_seconds();
        let storage_cpu_before = thread_cpu_seconds(STORAGE_THREAD_NAME);
        let polls_before = self.storage.stats().num_polls();
        let from = Instant::now();
        let storage = self.storage.clone();
        let (sender, receiver) = oneshot::channel();
        let pushed_job = job.clone();
        std::thread::spawn(move || {
            let ready_at: Vec<Instant> = (0..num_tasks)
                .map(|index| {
                    let due = from + Duration::from_secs(1) * index / rate;
                    while Instant::now() < due {
                        std::hint::spin_loop();
                    }
                    storage.push_ready(&pushed_job, 1)
                })
                .collect();
            let _ = sender.send(ready_at);
        });
        let ready_at = receiver.await?;
        let to = Instant::now();
        let num_polls = self.storage.stats().num_polls() - polls_before;
        let scheduler_cpu = self.scheduler.cpu_seconds() - scheduler_cpu_before;
        let storage_cpu = thread_cpu_seconds(STORAGE_THREAD_NAME) - storage_cpu_before;
        let trace = self.drain().await?;

        let delays = trace
            .of_job(job.id)
            .filter_map(|dispatch| {
                let TaskKey::Index(index) = dispatch.task else {
                    return None;
                };
                let ready_at = ready_at.get(usize::try_from(index).ok()?)?;
                Some(millis(*ready_at, dispatch.received_at))
            })
            .collect();
        let elapsed = (to - from).as_secs_f64();
        let mut metrics = trace.window(from, to);
        metrics["pushed_per_sec"] = json!(f64::from(num_tasks) / elapsed);
        metrics["ready_to_dispatched_ms"] = summarize(delays);
        metrics["storage_polls_per_sec"] = json!(num_polls as f64 / elapsed);
        metrics["scheduler_cpu_us_per_task"] = json!(scheduler_cpu * 1e6 / f64::from(num_tasks));
        metrics["storage_cpu_us_per_task"] = json!(storage_cpu * 1e6 / f64::from(num_tasks));
        Ok((metrics, trace))
    }

    async fn pinned_only(
        mut self,
        ems: usize,
        seconds: f64,
        depth: u64,
    ) -> anyhow::Result<(Value, Trace)> {
        let jobs = (1..=4)
            .map(|rg| self.storage.create_job(rg, None))
            .collect();
        let refill = self.keep_backlogs(jobs, depth);
        self.fleet.start(ems, Some(1));
        sleep(WARM_UP).await;
        let from = Instant::now();
        sleep(Duration::from_secs_f64(seconds)).await;
        let to = Instant::now();
        drop(refill);
        let trace = self.drain().await?;
        Ok((trace.window(from, to), trace))
    }

    async fn flood(
        mut self,
        ems: usize,
        backlog: u64,
        num_jobs: u64,
        arrival_seconds: f64,
        seconds: f64,
    ) -> anyhow::Result<(Value, Trace)> {
        let standing_job = self.storage.create_job(1, None);
        let refill = self.keep_backlog(&standing_job, FLOOD_STANDING_DEPTH);
        self.fleet.start(ems, None);
        sleep(WARM_UP).await;
        let calm_from = Instant::now();
        sleep(WARM_UP).await;
        let from = Instant::now();
        let storage = self.storage.clone();
        let arrival = tokio::task::spawn_blocking(move || {
            let backlog_job = storage.create_job(1, None);
            storage.push_ready(&backlog_job, backlog);
            let mut num_arrived = 0;
            while num_arrived < num_jobs {
                let progress = from.elapsed().as_secs_f64() / arrival_seconds;
                let num_due = num_jobs.min(ceil_to_usize(num_jobs as f64 * progress) as u64);
                for _ in num_arrived..num_due {
                    let job = storage.create_job(1, None);
                    storage.push_ready(&job, 1);
                }
                num_arrived = num_due;
                std::thread::sleep(REFILL_INTERVAL);
            }
            Instant::now()
        });
        sleep(Duration::from_secs_f64(seconds)).await;
        let to = Instant::now();
        drop(refill);
        let arrived_at = arrival.await?;
        let trace = self.drain().await?;
        let mut metrics = trace.window(from, to);
        metrics["calm"] = trace.window(calm_from, from);
        metrics["arrival_ms"] = json!(millis(from, arrived_at));
        Ok((metrics, trace))
    }

    /// Keeps `job`'s undispatched tasks at `depth` until the returned guard is dropped.
    fn keep_backlog(&self, job: &Arc<Job>, depth: u64) -> Refill {
        self.keep_backlogs(vec![job.clone()], depth)
    }

    /// Keeps the undispatched tasks of each of `jobs` at `depth` until the returned guard is
    /// dropped.
    fn keep_backlogs(&self, jobs: Vec<Arc<Job>>, depth: u64) -> Refill {
        let storage = self.storage.clone();
        for job in &jobs {
            storage.push_ready(job, depth);
        }
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let handle = tokio::spawn(async move {
            while !token.is_cancelled() {
                for job in &jobs {
                    let deficit = depth.saturating_sub(job.num_outstanding());
                    if deficit > depth / 32 {
                        storage.push_ready(job, deficit);
                    }
                }
                sleep(REFILL_INTERVAL).await;
            }
        });
        Refill { guard, handle }
    }

    fn keep_small_jobs(&self, num_groups: u64, depth: u64, tasks_per_job: u64) -> Refill {
        let storage = self.storage.clone();
        let mut jobs_by_group = vec![Vec::new(); usize::try_from(num_groups).expect("small value")];
        let mut top_up = move || {
            for (rg, jobs) in (1..).zip(&mut jobs_by_group) {
                jobs.retain(|job: &Arc<Job>| job.num_outstanding() > 0);
                let num_outstanding: u64 = jobs.iter().map(|job| job.num_outstanding()).sum();
                let deficit = depth.saturating_sub(num_outstanding);
                for _ in 0..deficit.div_ceil(tasks_per_job) {
                    let job = storage.create_job(rg, None);
                    storage.push_ready(&job, tasks_per_job);
                    jobs.push(job);
                }
            }
        };
        top_up();
        let token = CancellationToken::new();
        let guard = token.clone().drop_guard();
        let handle = tokio::spawn(async move {
            while !token.is_cancelled() {
                top_up();
                sleep(REFILL_INTERVAL).await;
            }
        });
        Refill { guard, handle }
    }

    /// Waits until every task of every live job has been dispatched, with instant tasks so that a
    /// small fleet doesn't prolong the run, then dismisses the fleet.
    async fn drain(self) -> anyhow::Result<Trace> {
        self.fleet.set_task_duration_zero();
        let deadline = Instant::now() + DRAIN_TIMEOUT;
        while Instant::now() < deadline && self.scheduler.is_running()? {
            let is_drained = self.storage.jobs().iter().all(|job| {
                job.terminated_at.get().is_some()
                    || job.num_outstanding() == 0
                    || !self.fleet.serves(job.rg)
            });
            if is_drained {
                break;
            }
            sleep(Duration::from_millis(5)).await;
        }
        sleep(DUPLICATE_GRACE).await;
        Ok(Trace::new(self.fleet.finish().await?))
    }

    fn ensure_scheduler_is_running(&mut self) -> anyhow::Result<()> {
        if !self.scheduler.is_running()? {
            bail!("the scheduler exited during the run");
        }
        Ok(())
    }
}

struct Refill {
    guard: DropGuard,
    handle: tokio::task::JoinHandle<()>,
}

impl Refill {
    async fn stop(self) {
        drop(self.guard);
        let _ = self.handle.await;
    }
}

async fn introduce(ems: &[Arc<ManualEm>]) -> anyhow::Result<()> {
    let mut calls = JoinSet::new();
    for em in ems {
        em.start_heartbeats();
        let em = em.clone();
        calls.spawn(async move { em.call(Duration::ZERO).await });
    }
    while let Some(call) = calls.join_next().await {
        call?;
    }
    Ok(())
}

fn summarize_burst(callers: &[Vec<Call>], num_rounds: usize) -> Value {
    if callers.is_empty() {
        return Value::Null;
    }
    let mut empty_per_round = Vec::with_capacity(num_rounds);
    let mut round_spans = Vec::with_capacity(num_rounds);
    let mut release_spreads = Vec::with_capacity(num_rounds);
    for round in 0..num_rounds {
        let calls = || callers.iter().map(|calls| calls[round]);
        empty_per_round.push(calls().filter(|call| !call.is_served).count());
        let requested_at = calls().map(|call| call.requested_at);
        let first_requested_at = requested_at.clone().min().expect("callers is not empty");
        let last_requested_at = requested_at.max().expect("callers is not empty");
        let last_received_at = calls()
            .map(|call| call.received_at)
            .max()
            .expect("callers is not empty");
        release_spreads.push(millis(first_requested_at, last_requested_at));
        round_spans.push(millis(first_requested_at, last_received_at));
    }
    let latencies = callers
        .iter()
        .flatten()
        .map(|call| millis(call.requested_at, call.received_at))
        .collect();
    let num_empty: usize = empty_per_round.iter().sum();
    let calls_per_round = callers.len() as f64;
    json!({
        "calls": callers.len() * num_rounds,
        "empty_calls": num_empty,
        "empty_fraction": num_empty as f64 / (calls_per_round * num_rounds as f64),
        "first_round_empty_fraction": empty_per_round[0] as f64 / calls_per_round,
        "worst_round_empty_fraction":
            empty_per_round.iter().max().copied().unwrap_or_default() as f64 / calls_per_round,
        "rounds_with_empty": empty_per_round.iter().filter(|count| **count > 0).count(),
        "call_ms": summarize(latencies),
        "release_spread_ms": summarize(release_spreads),
        "round_ms": summarize(round_spans),
    })
}

/// # Returns
///
/// The ready-to-dispatched delay, in milliseconds, of each single-task job in `arrivals`.
fn delays(trace: &Trace, arrivals: &[(u64, Instant)]) -> Vec<f64> {
    arrivals
        .iter()
        .filter_map(|(job_id, ready_at)| {
            let dispatch = trace.of_job(*job_id).next()?;
            Some(millis(*ready_at, dispatch.received_at))
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn ceil_to_usize(value: f64) -> usize {
    value.ceil() as usize
}
