//! The statistics of the adaptive round-robin scheduler core.

use std::time::Duration;
use std::time::Instant;

/// Tracks how far the queue depth stays above the floor.
#[derive(Debug, Default)]
pub(super) struct MarginTracker {
    has_reached_floor: bool,
    min_margin: Option<i64>,
}

impl MarginTracker {
    /// Records one sample, which only counts once the depth has reached the floor since the last
    /// call to [`Self::restart`].
    pub(super) fn sample(&mut self, depth: usize, floor: usize) {
        self.has_reached_floor |= floor <= depth;
        if self.has_reached_floor {
            let margin = to_i64(depth) - to_i64(floor);
            self.min_margin = Some(
                self.min_margin
                    .map_or(margin, |min_margin| min_margin.min(margin)),
            );
        }
    }

    pub(super) const fn restart(&mut self) {
        self.has_reached_floor = false;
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
            "Scheduler statistics."
        );
        self.num_passes = 0;
        self.num_published = 0;
        self.margin.min_margin = None;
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

fn to_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn margin_counts_only_after_the_floor_was_reached() {
        let mut margin = MarginTracker::default();
        margin.sample(3, 10);
        assert_eq!(margin.min_margin, None);
        margin.sample(12, 10);
        assert_eq!(margin.min_margin, Some(2));
        margin.sample(9, 10);
        assert_eq!(margin.min_margin, Some(-1));
        margin.restart();
        margin.sample(0, 10);
        assert_eq!(margin.min_margin, Some(-1));
    }
}
