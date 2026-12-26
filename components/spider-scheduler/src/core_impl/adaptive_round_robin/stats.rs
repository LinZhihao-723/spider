//! The statistics of the adaptive round-robin scheduler core.

use std::time::Duration;
use std::time::Instant;

/// Tracks how far the queue depth stays above the floor.
#[derive(Debug, Default)]
pub(super) struct MarginTracker {
    pub(super) min_margin: Option<i64>,
    pub(super) num_samples: u64,
    pub(super) num_skipped: u64,
}

impl MarginTracker {
    /// Records one sample, which is skipped if there was no floor to keep.
    pub(super) fn sample(&mut self, margin: Option<i64>) {
        if margin.is_some() {
            self.num_samples += 1;
        } else {
            self.num_skipped += 1;
        }
        self.min_margin = self.min_margin.into_iter().chain(margin).min();
    }
}

/// Counts what the core did since the last reported line.
#[derive(Debug)]
pub(super) struct Stats {
    pub(super) num_passes: u64,
    pub(super) num_published: u64,
    pub(super) margin: MarginTracker,
    interval: Option<Duration>,
    reported_at: Instant,
    reported_totals: Totals,
}

impl Stats {
    pub(super) fn new(interval_ms: u64) -> Self {
        Self {
            num_passes: 0,
            num_published: 0,
            margin: MarginTracker::default(),
            interval: (interval_ms > 0).then(|| Duration::from_millis(interval_ms)),
            reported_at: Instant::now(),
            reported_totals: Totals::default(),
        }
    }

    pub(super) const fn interval(&self) -> Option<Duration> {
        self.interval
    }

    pub(super) fn is_due(&self) -> bool {
        self.interval
            .is_some_and(|interval| interval <= self.reported_at.elapsed())
    }

    pub(super) fn report(&mut self, totals: Totals, gauges: Gauges) {
        let since = self.reported_totals;
        tracing::info!(
            target: STATS_TARGET,
            passes = self.num_passes,
            wakeups = totals.wakeups - since.wakeups,
            published = self.num_published,
            dead_skipped = totals.dead_skipped - since.dead_skipped,
            empty_scans = totals.empty_scans - since.empty_scans,
            polls = totals.polls - since.polls,
            executors_general = gauges.num_general_executors,
            executors_pinned = gauges.num_pinned_executors,
            floor = gauges.floor,
            depth = gauges.depth,
            min_margin = self.margin.min_margin,
            margin_samples = self.margin.num_samples,
            margin_skipped = self.margin.num_skipped,
            "Scheduler statistics."
        );
        self.num_passes = 0;
        self.num_published = 0;
        self.margin = MarginTracker::default();
        self.reported_at = Instant::now();
        self.reported_totals = totals;
    }
}

/// Counters that are never reset.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Totals {
    pub(super) wakeups: u64,
    pub(super) dead_skipped: u64,
    pub(super) empty_scans: u64,
    pub(super) polls: u64,
}

/// The state of the core at the time of a report.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gauges {
    pub(super) num_general_executors: usize,
    pub(super) num_pinned_executors: usize,
    pub(super) floor: usize,
    pub(super) depth: usize,
}

const STATS_TARGET: &str = "spider_scheduler::stats";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn margin_reports_the_lowest_sample_and_counts_the_skipped_ones() {
        let mut margin = MarginTracker::default();
        margin.sample(None);
        assert_eq!(margin.min_margin, None);
        for sample in [Some(2), Some(-1), None, Some(3)] {
            margin.sample(sample);
        }
        assert_eq!(margin.min_margin, Some(-1));
        assert_eq!((margin.num_samples, margin.num_skipped), (3, 2));
    }
}
