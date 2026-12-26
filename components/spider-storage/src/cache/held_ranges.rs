//! The ranges of values that a bound for the Nth best value is made from.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;
use std::num::NonZeroU64;

use crate::aggregator::KeyRange;

/// The ranges of one contribution, sorted before they are added to [`HeldRanges`].
///
/// The order is that of the worst ranges, with the worst one on top of a [`BinaryHeap`].
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SortedRanges {
    worst: Reverse<KeyRange>,

    /// The other ranges, from best to worst.
    better: Vec<KeyRange>,
}

impl SortedRanges {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// `ranges`, which can be in any order, with counts of at most `n`, or [`None`] if there are
    /// none.
    pub(super) fn new(
        n: NonZeroU64,
        ranges: impl Iterator<Item = KeyRange> + Clone,
    ) -> Option<Self> {
        let mut ranges = ranges.map(|range| -> KeyRange {
            KeyRange {
                count: range.count.min(n.get()),
                ..range
            }
        });
        let mut worst = ranges.next()?;
        let mut better = Vec::with_capacity(ranges.clone().count());
        better.extend(ranges.map(|range| -> KeyRange {
            let better = range.max(worst);
            worst = range.min(worst);
            better
        }));
        sort_from_best_to_worst(&mut better);
        Some(Self {
            worst: Reverse(worst),
            better,
        })
    }
}

/// The best ranges of values, as many as are needed for `n` values.
pub(super) struct HeldRanges {
    n: NonZeroU64,

    /// The number of ranges above which neighbours are joined.
    max_num_ranges: usize,

    /// The contributions with one range, with the worst one on top.
    single: BinaryHeap<Reverse<KeyRange>>,

    /// The other contributions, with the one that has the worst range on top.
    several: BinaryHeap<SortedRanges>,

    /// The number of ranges in both heaps.
    num_ranges: usize,

    /// The number of ranges that `several` has memory for, without the worst one of each
    /// contribution.
    capacity: usize,

    /// The sum of the counts in both heaps.
    num_values: u64,
}

impl HeldRanges {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// No ranges for the best `n` values, of which at most `max_num_ranges` will be held.
    pub(super) const fn new(n: NonZeroU64, max_num_ranges: usize) -> Self {
        Self {
            n,
            max_num_ranges,
            single: BinaryHeap::new(),
            several: BinaryHeap::new(),
            num_ranges: 0,
            capacity: 0,
            num_values: 0,
        }
    }

    /// Adds `ranges`, whose values must not be among those of the ranges added before. Their counts
    /// must be at most `n`.
    ///
    /// # Returns
    ///
    /// The worst key of the held ranges, or [`None`] if they hold fewer than `n` values. At least
    /// `n` of the values added so far rank at that key or better, and it never gets worse.
    ///
    /// # Panics
    ///
    /// Panics if a count is above `n`, but only in tests and debug builds.
    pub(super) fn add(&mut self, ranges: SortedRanges) -> Option<i64> {
        let n = self.n.get();
        #[cfg(any(test, debug_assertions))]
        assert!(
            ranges.worst.0.count <= n && ranges.better.iter().all(|range| range.count <= n),
            "the counts of added ranges should be at most `n`"
        );
        self.push(ranges);
        while let Some(worst) = self.worst()
            && self.num_values - worst.count >= n
        {
            self.pop();
        }
        while self.num_ranges > self.max_num_ranges {
            self.rebuild(2);
        }
        if self.capacity / MAX_CAPACITY_FACTOR > self.max_num_ranges {
            self.rebuild(1);
        }
        self.worst()
            .filter(|_| self.num_values >= n)
            .map(|worst| worst.key)
    }

    /// # Returns
    ///
    /// The held ranges, in any order.
    pub(super) fn to_vec(&self) -> Vec<KeyRange> {
        let mut ranges = Vec::with_capacity(self.num_ranges);
        ranges.extend(self.single.iter().map(|range| range.0));
        for SortedRanges { worst, better } in &self.several {
            ranges.extend_from_slice(better);
            ranges.push(worst.0);
        }
        ranges
    }

    /// Puts `ranges` into the heap for contributions of their size, without removing any others.
    fn push(&mut self, ranges: SortedRanges) {
        self.num_ranges += 1 + ranges.better.len();
        self.num_values +=
            ranges.worst.0.count + ranges.better.iter().map(|range| range.count).sum::<u64>();
        if ranges.better.is_empty() {
            self.single.push(ranges.worst);
        } else {
            self.capacity += ranges.better.capacity();
            self.several.push(ranges);
        }
    }

    /// # Returns
    ///
    /// The worst range, or [`None`] if there are no ranges.
    fn worst(&self) -> Option<KeyRange> {
        let single = self.single.peek().map(|range| range.0);
        let several = self.several.peek().map(|ranges| ranges.worst.0);
        match (single, several) {
            (Some(single), Some(several)) => Some(single.min(several)),
            (single, several) => single.or(several),
        }
    }

    /// Removes the worst range.
    ///
    /// # Panics
    ///
    /// Panics if there are no ranges.
    fn pop(&mut self) {
        let worst = self.worst().expect("there should be a range to remove");
        self.num_values -= worst.count;
        self.num_ranges -= 1;
        if let Some(mut ranges) = self.several.peek_mut()
            && ranges.worst.0 == worst
        {
            if let Some(next) = ranges.better.pop() {
                ranges.worst.0 = next;
            } else {
                self.capacity -= PeekMut::pop(ranges).better.capacity();
            }
        } else {
            self.single
                .pop()
                .expect("the worst range should be on top of one of the heaps");
        }
    }

    /// Replaces all contributions with a single one, which needs no more memory than its ranges.
    ///
    /// Each group of `num_neighbours` ranges is joined, from the worst one on. A joined range has
    /// the worst key of its group, which holds for the values of all of them.
    fn rebuild(&mut self, num_neighbours: usize) {
        let mut sorted = self.to_vec();
        sorted.sort_unstable();
        let joined = sorted.chunks(num_neighbours).map(|neighbours| -> KeyRange {
            KeyRange {
                key: neighbours[0].key,
                count: neighbours.iter().map(|range| range.count).sum(),
            }
        });
        *self = Self::new(self.n, self.max_num_ranges);
        if let Some(ranges) = SortedRanges::new(NonZeroU64::MAX, joined) {
            self.push(ranges);
        }
    }
}

/// Sorts `ranges`, from best to worst.
pub(super) fn sort_from_best_to_worst(ranges: &mut [KeyRange]) {
    ranges.sort_unstable_by(|left, right| right.cmp(left));
}

/// How many times as many ranges as [`HeldRanges`] holds at most it can have memory for.
const MAX_CAPACITY_FACTOR: usize = 4;

#[cfg(test)]
mod tests {
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn the_key_is_the_best_one_at_which_enough_values_rank() {
        // The example of a query for the 3 newest events, as minutes.
        const FIRST_TASK: [(i64, u64); 1] = [(602, 2)];
        const SECOND_TASK: [(i64, u64); 1] = [(580, 3)];
        const FIRST_TASK_SPLIT: [(i64, u64); 2] = [(609, 1), (602, 1)];
        const SECOND_TASK_SPLIT: [(i64, u64); 2] = [(605, 2), (580, 1)];

        let mut held = create(3, usize::MAX);
        assert_eq!(add(&mut held, &FIRST_TASK), None);
        assert_eq!(add(&mut held, &SECOND_TASK), Some(580));
        let mut held = create(3, usize::MAX);
        assert_eq!(add(&mut held, &FIRST_TASK_SPLIT), None);
        assert_eq!(add(&mut held, &SECOND_TASK_SPLIT), Some(605));
        assert_eq!(to_pairs(&held), [(609, 1), (605, 2)]);
    }

    #[test]
    fn only_ranges_that_are_needed_are_held() {
        let mut held = create(4, usize::MAX);
        for (added, expected_key, expected_ranges) in [
            (vec![(10, 1), (7, 1)], None, vec![(10, 1), (7, 1)]),
            (vec![(8, 1)], None, vec![(10, 1), (8, 1), (7, 1)]),
            // The one at 7 is needed for the fourth value.
            (vec![(3, 5)], Some(3), vec![(10, 1), (8, 1), (7, 1), (3, 4)]),
            (vec![(9, 1)], Some(7), vec![(10, 1), (9, 1), (8, 1), (7, 1)]),
            // One range can replace several.
            (vec![(9, 2)], Some(9), vec![(10, 1), (9, 2), (9, 1)]),
            (vec![(11, u64::MAX)], Some(11), vec![(11, 4)]),
            (vec![(11, 1)], Some(11), vec![(11, 4)]),
        ] {
            assert_eq!(add(&mut held, &added), expected_key, "after {added:?}");
            assert_eq!(to_pairs(&held), expected_ranges, "after {added:?}");
        }
    }

    #[test]
    fn at_most_n_ranges_are_held() {
        const N: u64 = 100;

        let mut held = create(N, usize::MAX);
        for key in 0..1000 {
            add(&mut held, &[(key * 7 % 1000, 1)]);
            assert!(to_pairs(&held).len() <= 100);
        }
        assert_eq!(add(&mut held, &[(0, 1)]), Some(900));
        assert_eq!(to_pairs(&held).len(), 100);
    }

    #[test]
    fn contributions_with_overlapping_ranges_in_any_order_are_combined() {
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..1000 {
            let n = rng.random_range(1..=30);
            // The limit is too high for joining ranges, but not for giving memory back.
            let max_num_ranges = usize::try_from(n).expect("`n` should fit in `usize`");
            let mut held = create(n, max_num_ranges);
            let mut expected_ranges = Vec::new();
            for _ in 0..50 {
                let added: Vec<(i64, u64)> = (0..rng.random_range(1..=8))
                    .map(|_| (rng.random_range(0..50), rng.random_range(1..=5)))
                    .collect();
                expected_ranges.extend(added.iter().map(|(key, count)| (*key, *count.min(&n))));
                expected_ranges.sort_unstable_by(|left, right| right.cmp(left));
                let mut num_values = 0;
                let num_needed = expected_ranges
                    .iter()
                    .take_while(|(_, count)| {
                        let is_needed = num_values < n;
                        num_values += count;
                        is_needed
                    })
                    .count();
                expected_ranges.truncate(num_needed);
                let num_values: u64 = expected_ranges.iter().map(|(_, count)| count).sum();
                let expected_key = expected_ranges
                    .last()
                    .filter(|_| num_values >= n)
                    .map(|(key, _)| *key);

                assert_eq!(add(&mut held, &added), expected_key, "after {added:?}");
                assert_eq!(to_pairs(&held), expected_ranges, "after {added:?}");
                assert!(held.capacity / MAX_CAPACITY_FACTOR <= max_num_ranges);
            }
        }
    }

    #[test]
    fn memory_of_removed_ranges_is_given_back() {
        const NUM_CONTRIBUTIONS: usize = 20;

        let mut held = create(100, NUM_CONTRIBUTIONS);
        let mut expected_ranges = Vec::new();
        for key in (1000..).take(NUM_CONTRIBUTIONS) {
            // Only the best range of each contribution is needed in the end.
            let mut added = vec![(key, 5)];
            added.extend((1..10).map(|key| (key, 5)));
            add(&mut held, &added);
            assert!(held.capacity / MAX_CAPACITY_FACTOR <= NUM_CONTRIBUTIONS);
            expected_ranges.insert(0, (key, 5));
        }
        assert_eq!(to_pairs(&held), expected_ranges);
        assert!(held.several.len() < NUM_CONTRIBUTIONS);
    }

    #[test]
    fn neighbours_are_joined_at_the_worse_key_above_the_limit() {
        let mut held = create(100, 4);
        add(&mut held, &[(50, 1), (40, 2), (30, 3), (20, 4)]);
        assert_eq!(held.num_ranges, 4);
        assert_eq!(add(&mut held, &[(10, 5)]), None);
        assert_eq!(to_pairs(&held), [(50, 1), (30, 5), (10, 9)]);

        // The key stays the same when the worst ranges are joined.
        assert_eq!(add(&mut held, &[(5, 85)]), Some(5));
        assert_eq!(add(&mut held, &[(60, 1)]), Some(5));
        assert_eq!(to_pairs(&held), [(60, 1), (30, 6), (5, 94)]);
        assert_eq!(held.num_values, 101);

        // More ranges at once than one round of joining removes.
        let mut held = create(100, 4);
        let added: Vec<_> = (1..=20).map(|key| (key, 1)).collect();
        add(&mut held, &added);
        assert_eq!(to_pairs(&held), [(17, 4), (9, 8), (1, 8)]);
    }

    #[test]
    #[should_panic(expected = "the counts of added ranges should be at most `n`")]
    fn a_count_above_n_is_rejected() {
        let range = KeyRange { key: 5, count: 4 };
        let ranges = SortedRanges::new(NonZeroU64::MAX, [range].into_iter())
            .expect("there should be a range");
        create(3, usize::MAX).add(ranges);
    }

    /// # Returns
    ///
    /// No ranges for the best `n` values, of which at most `max_num_ranges` will be held.
    ///
    /// # Panics
    ///
    /// Panics if `n` is 0.
    fn create(n: u64, max_num_ranges: usize) -> HeldRanges {
        HeldRanges::new(
            NonZeroU64::new(n).expect("`n` should not be 0"),
            max_num_ranges,
        )
    }

    /// Adds ranges with the keys and counts `pairs` to `held`.
    ///
    /// # Returns
    ///
    /// What [`HeldRanges::add`] returns.
    ///
    /// # Panics
    ///
    /// Panics if `pairs` is empty.
    fn add(held: &mut HeldRanges, pairs: &[(i64, u64)]) -> Option<i64> {
        let ranges = SortedRanges::new(
            held.n,
            pairs.iter().map(|(key, count)| KeyRange {
                key: *key,
                count: *count,
            }),
        );
        held.add(ranges.expect("there should be at least one range"))
    }

    /// # Returns
    ///
    /// The keys and counts of the ranges in `held`, from best to worst.
    ///
    /// # Panics
    ///
    /// Panics if `held` counts its ranges, their values or their memory wrongly.
    fn to_pairs(held: &HeldRanges) -> Vec<(i64, u64)> {
        let mut ranges = held.to_vec();
        assert_eq!(ranges.len(), held.num_ranges);
        let counts = ranges.iter().map(|range| range.count);
        assert_eq!(counts.sum::<u64>(), held.num_values);
        let capacities = held.several.iter().map(|ranges| ranges.better.capacity());
        assert_eq!(capacities.sum::<usize>(), held.capacity);
        sort_from_best_to_worst(&mut ranges);
        ranges
            .iter()
            .map(|range| (range.key, range.count))
            .collect()
    }
}
