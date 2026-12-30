//! The queue levels of the adaptive round-robin scheduler.

use std::time::Duration;
use std::time::Instant;

/// The depths that bound how many assignments are kept queued for a set of executors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Level {
    pub(super) floor: usize,
    pub(super) trigger: usize,
    pub(super) target: usize,
}

impl Level {
    /// # Returns
    ///
    /// The level that keeps at least `floor_factor` assignments queued per executor, where a
    /// factor below 1.0 is raised to 1.0.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub(super) fn new(num_executors: usize, floor_factor: f64) -> Self {
        let floor = (num_executors as f64 * floor_factor.max(1.0)).ceil() as usize;
        let trigger = floor.saturating_add(num_executors);
        Self {
            floor,
            trigger,
            target: trigger.saturating_add(num_executors.div_ceil(HYSTERESIS_DIVISOR)),
        }
    }

    /// # Returns
    ///
    /// The level of a queue of a fixed `capacity`.
    pub(super) const fn fixed(capacity: usize) -> Self {
        Self {
            floor: capacity,
            trigger: capacity / 2,
            target: capacity,
        }
    }

    /// # Returns
    ///
    /// The same floor with a refill that starts, and ends, `excess` assignments higher.
    pub(super) const fn raised_by(self, excess: usize) -> Self {
        Self {
            floor: self.floor,
            trigger: self.trigger.saturating_add(excess),
            target: self.target.saturating_add(excess),
        }
    }

    /// # Returns
    ///
    /// The member-wise sum of the two levels.
    pub(super) const fn plus(self, other: Self) -> Self {
        Self {
            floor: self.floor.saturating_add(other.floor),
            trigger: self.trigger.saturating_add(other.trigger),
            target: self.target.saturating_add(other.target),
        }
    }
}

/// The extra depth of a queue whose refills start late compared to how fast it is emptied.
#[derive(Clone, Copy, Debug)]
pub(super) struct Headroom {
    excess: usize,
    decayed_at: Instant,
}

impl Headroom {
    pub(super) const fn raise(&self, level: Level) -> Level {
        level.raised_by(self.excess)
    }

    /// Adapts to the `depth` at which a refill of a queue with the given unraised level starts.
    pub(super) fn observe(&mut self, level: Level, depth: usize) {
        let num_steps = self.decayed_at.elapsed().as_millis() / DECAY_INTERVAL.as_millis();
        if num_steps > 0 {
            self.decayed_at = Instant::now();
            for _ in 0..num_steps.min(MAX_DECAY_STEPS) {
                self.excess -= self.excess.div_ceil(DECAY_DIVISOR);
            }
        }

        let num_executors = level.trigger - level.floor;
        let num_taken_late = self.raise(level).trigger.saturating_sub(depth);
        self.excess = num_taken_late
            .saturating_sub(num_executors)
            .saturating_mul(2)
            .max(self.excess)
            .min(num_executors.saturating_mul(MAX_EXCESS_PER_EXECUTOR));
    }
}

impl Default for Headroom {
    fn default() -> Self {
        Self {
            excess: 0,
            decayed_at: Instant::now(),
        }
    }
}

const HYSTERESIS_DIVISOR: usize = 4;

const DECAY_INTERVAL: Duration = Duration::from_millis(100);

const DECAY_DIVISOR: usize = 64;

/// The number of decay steps after which nothing worth keeping is left.
const MAX_DECAY_STEPS: u128 = 1024;

const MAX_EXCESS_PER_EXECUTOR: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_covers_late_refills_and_decays() {
        let level = Level::new(100, 1.5);
        let mut headroom = Headroom::default();
        headroom.observe(level, level.trigger - 100);
        assert_eq!(headroom.raise(level), level);

        headroom.observe(level, level.trigger - 130);
        assert_eq!(headroom.raise(level), level.raised_by(60));
        headroom.observe(level, level.trigger + 60 - 130);
        assert_eq!(headroom.raise(level), level.raised_by(60));
        for _ in 0..10 {
            headroom.observe(level, 0);
        }
        assert_eq!(headroom.raise(level), level.raised_by(1600));

        headroom.decayed_at -= DECAY_INTERVAL;
        headroom.observe(level, level.target + 1600);
        assert_eq!(headroom.raise(level), level.raised_by(1575));
        headroom.decayed_at -= DECAY_INTERVAL * 1000;
        headroom.observe(level, level.target + 1575);
        assert_eq!(headroom.raise(level), level);
    }

    #[test]
    fn levels_follow_the_number_of_executors() {
        let cases = [
            (0, 1.0, (0, 0, 0)),
            (0, 1.5, (0, 0, 0)),
            (0, 2.0, (0, 0, 0)),
            (1, 1.0, (1, 2, 3)),
            (1, 1.5, (2, 3, 4)),
            (1, 2.0, (2, 3, 4)),
            (2, 1.0, (2, 4, 5)),
            (2, 1.5, (3, 5, 6)),
            (2, 2.0, (4, 6, 7)),
            (3, 1.0, (3, 6, 7)),
            (3, 1.5, (5, 8, 9)),
            (3, 2.0, (6, 9, 10)),
            (1024, 1.0, (1024, 2048, 2304)),
            (1024, 1.5, (1536, 2560, 2816)),
            (1024, 2.0, (2048, 3072, 3328)),
            (4, 0.5, (4, 8, 9)),
            (4, f64::NAN, (4, 8, 9)),
        ];
        for (num_executors, floor_factor, (floor, trigger, target)) in cases {
            assert_eq!(
                Level::new(num_executors, floor_factor),
                Level {
                    floor,
                    trigger,
                    target,
                },
                "{num_executors} executors with a factor of {floor_factor}"
            );
        }
    }
}
