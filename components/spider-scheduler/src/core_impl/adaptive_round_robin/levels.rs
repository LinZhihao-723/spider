//! The queue levels of the adaptive round-robin scheduler.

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
    /// The member-wise sum of the two levels.
    pub(super) const fn plus(self, other: Self) -> Self {
        Self {
            floor: self.floor.saturating_add(other.floor),
            trigger: self.trigger.saturating_add(other.trigger),
            target: self.target.saturating_add(other.target),
        }
    }
}

const HYSTERESIS_DIVISOR: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;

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
