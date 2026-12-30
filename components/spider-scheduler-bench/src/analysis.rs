//! Correctness checks and statistics over the execution managers' logs.

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use serde_json::Value;
use serde_json::json;

use crate::fleet::Dispatch;
use crate::fleet::EmLog;
use crate::storage::MockStorage;
use crate::storage::TaskKey;

/// The merged logs of the whole fleet.
pub struct Trace {
    /// Every dispatch along with the pinned group of its execution manager, in receive order.
    pub dispatches: Vec<(Dispatch, Option<u64>)>,

    em_logs: Vec<EmLog>,
}

impl Trace {
    pub fn new(em_logs: Vec<EmLog>) -> Self {
        let mut dispatches: Vec<_> = em_logs
            .iter()
            .flat_map(|log| log.dispatches.iter().map(|d| (*d, log.pinned_rg)))
            .collect();
        dispatches.sort_unstable_by_key(|(dispatch, _)| dispatch.received_at);
        Self {
            dispatches,
            em_logs,
        }
    }

    pub fn of_job(&self, job_id: u64) -> impl Iterator<Item = &Dispatch> {
        self.dispatches
            .iter()
            .map(|(dispatch, _)| dispatch)
            .filter(move |dispatch| dispatch.job_id == job_id)
    }

    /// Summarizes the throughput, the idle share, and the request latency between `from` and `to`.
    pub fn window(&self, from: Instant, to: Instant) -> Value {
        let mut alive = 0.0;
        let mut busy = 0.0;
        for log in &self.em_logs {
            alive += overlap(log.started_at, log.stopped_at, from, to);
            for dispatch in &log.dispatches {
                busy += overlap(dispatch.received_at, dispatch.finished_at, from, to);
            }
        }
        let latencies: Vec<f64> = self
            .dispatches
            .iter()
            .map(|(dispatch, _)| dispatch)
            .filter(|dispatch| (from..to).contains(&dispatch.received_at))
            .map(|dispatch| millis(dispatch.requested_at, dispatch.received_at))
            .collect();
        let seconds = (to - from).as_secs_f64();
        json!({
            "unix_ms": [unix_millis(from), unix_millis(to)],
            "seconds": seconds,
            "dispatched": latencies.len(),
            "tasks_per_sec": latencies.len() as f64 / seconds,
            "em_idle_fraction": 1.0 - busy / alive,
            "next_task_ms": summarize(latencies),
        })
    }

    /// Checks every dispatch against what storage made ready.
    ///
    /// # Returns
    ///
    /// The counts of each violation, with `ok` telling whether there was none.
    pub fn check(&self, storage: &MockStorage) -> Value {
        let mut counts: HashMap<(u64, TaskKey), u64> = HashMap::new();
        let mut num_wrong_group = 0_u64;
        for (dispatch, pinned_rg) in &self.dispatches {
            *counts.entry((dispatch.job_id, dispatch.task)).or_default() += 1;
            let is_owner = storage
                .job(dispatch.job_id)
                .is_some_and(|job| job.rg == dispatch.rg);
            if !is_owner || pinned_rg.is_some_and(|rg| rg != dispatch.rg) {
                num_wrong_group += 1;
            }
        }
        let num_duplicated: u64 = counts.values().map(|count| count - 1).sum();
        let mut num_ready = 0;
        let mut num_lost = 0_u64;
        let mut num_dropped_after_termination = 0_u64;
        let mut num_unserved = 0_u64;
        let pinned_rgs: Option<HashSet<u64>> =
            self.em_logs.iter().map(|log| log.pinned_rg).collect();
        for job in storage.jobs() {
            let has_commit = job.has_commit.load(Ordering::Acquire);
            let has_cleanup = job.has_cleanup.load(Ordering::Acquire);
            let num_job_ready = job.num_ready.load(Ordering::Acquire);
            num_ready += num_job_ready;
            let is_served = pinned_rgs.as_ref().is_none_or(|rgs| rgs.contains(&job.rg));
            let num_regular = num_job_ready - u64::from(has_commit) - u64::from(has_cleanup);
            for index in 0..num_regular {
                if counts.remove(&(job.id, TaskKey::Index(index))).is_some() {
                    continue;
                }
                if job.terminated_at.get().is_some() {
                    num_dropped_after_termination += 1;
                } else if !is_served {
                    num_unserved += 1;
                } else {
                    num_lost += 1;
                }
            }
            for (is_expected, task) in [
                (has_commit, TaskKey::Commit),
                (has_cleanup, TaskKey::Cleanup),
            ] {
                if is_expected && counts.remove(&(job.id, task)).is_none() {
                    num_lost += 1;
                }
            }
        }
        let num_unknown = counts.len() as u64;
        let rpc_errors: Vec<&String> = self
            .em_logs
            .iter()
            .flat_map(|log| &log.rpc_errors)
            .collect();
        let num_rpc_errors = rpc_errors.len() as u64;
        let num_empty: u64 = self.em_logs.iter().map(|log| log.num_empty_responses).sum();
        let num_violations =
            num_lost + num_duplicated + num_unknown + num_wrong_group + num_rpc_errors;
        json!({
            "ok": num_violations == 0,
            "ready": num_ready,
            "dispatched": self.dispatches.len(),
            "lost": num_lost,
            "duplicated": num_duplicated,
            "unknown": num_unknown,
            "wrong_group": num_wrong_group,
            "dropped_after_termination": num_dropped_after_termination,
            "unserved": num_unserved,
            "rpc_errors": num_rpc_errors,
            "rpc_error_sample": rpc_errors.iter().take(3).collect::<Vec<_>>(),
            "empty_responses": num_empty,
        })
    }
}

pub fn millis(from: Instant, to: Instant) -> f64 {
    to.saturating_duration_since(from).as_secs_f64() * 1e3
}

/// # Returns
///
/// The count, mean, and percentiles of `samples`.
pub fn summarize(mut samples: Vec<f64>) -> Value {
    if samples.is_empty() {
        return json!({"n": 0});
    }
    samples.sort_unstable_by(f64::total_cmp);
    let per_mille = |p: usize| samples[(samples.len() - 1) * p / 1000];
    json!({
        "n": samples.len(),
        "mean": samples.iter().sum::<f64>() / samples.len() as f64,
        "min": samples[0],
        "p50": per_mille(500),
        "p90": per_mille(900),
        "p99": per_mille(990),
        "p999": per_mille(999),
        "max": samples[samples.len() - 1],
    })
}

/// # Returns
///
/// Jain's fairness index of `shares`: 1 when equal, `1 / shares.len()` when one takes everything.
pub fn jain_index(shares: &[u64]) -> f64 {
    let sum: f64 = shares.iter().map(|share| *share as f64).sum();
    let sum_of_squares: f64 = shares.iter().map(|share| (*share as f64).powi(2)).sum();
    sum * sum / (shares.len() as f64 * sum_of_squares)
}

pub fn unix_millis(instant: Instant) -> f64 {
    (SystemTime::now() - instant.elapsed())
        .duration_since(UNIX_EPOCH)
        .expect("the wall clock must be past the epoch")
        .as_secs_f64()
        * 1e3
}

fn overlap(start: Instant, end: Instant, from: Instant, to: Instant) -> f64 {
    end.min(to)
        .saturating_duration_since(start.max(from))
        .as_secs_f64()
}
