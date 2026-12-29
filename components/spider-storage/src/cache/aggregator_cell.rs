//! The live states of aggregators, which any number of threads update and read at once.

use std::hint;
use std::num::NonZeroU64;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::thread;

use portable_atomic::AtomicI128;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorValueType;
use spider_core::task::MapResult;

use crate::aggregator::AggregateTotal;
use crate::aggregator::AggregatorState;
use crate::aggregator::KeyRange;
use crate::aggregator::OperationKind;
use crate::aggregator::PartialAggregate;
use crate::aggregator::PartialState;
use crate::aggregator::RankedRanges;
use crate::aggregator::StoredAggregatorState;
use crate::aggregator::float_to_key;
use crate::cache::held_ranges::HeldRanges;
use crate::cache::held_ranges::SortedRanges;
use crate::cache::held_ranges::sort_from_best_to_worst;

/// The live states of a list of aggregators, which are independent of each other.
///
/// Each [`Self::apply`] and each [`Self::read`] of an aggregator is atomic. A read returns the
/// result of every contribution whose [`Self::apply`] happens before it, in the sense of the memory
/// model, and maybe of some that are being applied.
// One word at a time holds the state, all of it. Every contribution ends in one read-modify-write
// operation on that word, or finds with a load that the word doesn't need one. All writes to a word
// are read-modify-write operations with `Release`, and all reads of a state use `Acquire`. A read
// therefore happens after everything that the contributors of the state that it returns did before.
//
// The state of a sum of integers can move from one word to the other, once. Only a read that comes
// during these few instructions waits.
//
// An operation with ranges has a lock for the ranges, and a word only for its value. Contributions
// that can improve the value take the lock. They replace the value with a plain store with
// `Release`, or write no word if there is no value yet. So the word alone doesn't connect a read
// with the earlier contributors, only with the last one. The lock connects that one with the
// others, as long as the store happens under it.
#[derive(Default)]
pub(super) struct AggregatorCells {
    /// What tasks rarely write to. It is apart from `words`, whose cache lines every contribution
    /// may write to.
    headers: Vec<CellHeader>,

    words: Vec<CellWords>,

    /// The slot and the result of each aggregator of maps, in ascending order of the slots.
    map_results: Vec<(usize, MapResult)>,
}

impl AggregatorCells {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The aggregators that `descriptors` describe, without contributions.
    pub(super) fn new(descriptors: &[AggregatorDescriptor]) -> Self {
        let num_with_ranges = descriptors
            .iter()
            .filter(|descriptor| OperationKind::from(descriptor.operation).has_ranges())
            .count();
        let max_num_ranges =
            (MAX_NUM_RANGES / num_with_ranges.max(1)).min(MAX_NUM_RANGES_PER_AGGREGATOR);
        Self {
            headers: descriptors.iter().map(CellHeader::new).collect(),
            words: descriptors
                .iter()
                .map(|descriptor| -> CellWords { CellWords::new(descriptor, max_num_ranges) })
                .collect(),
            map_results: descriptors
                .iter()
                .enumerate()
                .filter_map(|(slot, descriptor)| match descriptor.operation {
                    AggregatorOperation::MapSum { result } => Some((slot, result)),
                    _ => None,
                })
                .collect(),
        }
    }

    pub(super) const fn len(&self) -> usize {
        self.headers.len()
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The operation of the aggregator at `slot`, without its parameters.
    /// * The value type of the aggregator at `slot`.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    pub(super) fn kind(&self, slot: usize) -> (OperationKind, AggregatorValueType) {
        let header = &self.headers[slot];
        (header.operation, header.value_type)
    }

    /// # Returns
    ///
    /// The descriptor of the aggregator at `slot`.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    pub(super) fn descriptor(&self, slot: usize) -> AggregatorDescriptor {
        AggregatorDescriptor {
            operation: self.operation(slot),
            value_type: self.headers[slot].value_type,
        }
    }

    /// # Returns
    ///
    /// The slot and the result of each aggregator of maps, in ascending order of the slots.
    pub(super) fn map_results(&self) -> &[(usize, MapResult)] {
        &self.map_results
    }

    /// # Returns
    ///
    /// The result of the aggregator at `slot`, or [`None`] if it doesn't add up maps.
    pub(super) fn map_result(&self, slot: usize) -> Option<MapResult> {
        let index = self
            .map_results
            .binary_search_by_key(&slot, |(slot, _)| *slot)
            .ok()?;
        Some(self.map_results[index].1)
    }

    /// # Returns
    ///
    /// The operation of the aggregator at `slot`.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    fn operation(&self, slot: usize) -> AggregatorOperation {
        match self.headers[slot].operation {
            OperationKind::Sum => AggregatorOperation::Sum,
            OperationKind::Ave => AggregatorOperation::Ave,
            OperationKind::Min => AggregatorOperation::Min,
            OperationKind::Max => AggregatorOperation::Max,
            OperationKind::NthLargest => AggregatorOperation::NthLargest {
                n: self.words[slot].shared_ranges().n,
            },
            OperationKind::NthSmallest => AggregatorOperation::NthSmallest {
                n: self.words[slot].shared_ranges().n,
            },
            OperationKind::MapSum => AggregatorOperation::MapSum {
                result: self
                    .map_result(slot)
                    .expect("an aggregator of maps should have a result"),
            },
        }
    }

    /// Combines `partial` into the state of the aggregator at `slot`, whose operation must have
    /// ranges if and only if `partial` has.
    pub(super) fn apply_partial(&self, slot: usize, partial: &PartialState) {
        match partial {
            PartialState::Aggregate(partial) => self.apply(slot, partial),
            PartialState::Ranges(ranges) => self.apply_ranges(slot, ranges.as_slice()),
        }
    }

    /// Combines `partial` into the state of the aggregator at `slot`, whose operation must not have
    /// ranges.
    ///
    /// # Panics
    ///
    /// Panics if:
    ///
    /// * `slot` is out of bounds.
    /// * `partial` has another value type than the aggregator.
    /// * `partial` is a minimum or a maximum of integers outside the range of [`i64`].
    /// * The aggregator adds up maps.
    pub(super) fn apply(&self, slot: usize, partial: &PartialAggregate) {
        let header = &self.headers[slot];
        let words = &self.words[slot];
        debug_assert!(
            !header.operation.has_ranges(),
            "a contribution to an operation with ranges should be ranges"
        );
        assert!(
            header.operation != OperationKind::MapSum,
            "an aggregator of maps should get no single values"
        );
        match (header.value_type, partial.total()) {
            (AggregatorValueType::Int64, AggregateTotal::Int64(total)) => match header.operation {
                OperationKind::Sum => words.add_int64(&header.stage, total),
                OperationKind::Ave => words.add_int64_average(total, partial.count()),
                OperationKind::Min
                | OperationKind::Max
                | OperationKind::NthLargest
                | OperationKind::NthSmallest
                | OperationKind::MapSum => {
                    words.apply_extreme(
                        header,
                        i64::try_from(total)
                            .expect("a minimum or maximum of integers should fit in `i64`"),
                    );
                }
            },
            (AggregatorValueType::Float64, AggregateTotal::Float64(total)) => {
                match header.operation {
                    OperationKind::Sum => words.add_float64(&header.stage, total),
                    OperationKind::Ave => words.add_float64_average(total, partial.count()),
                    OperationKind::Min
                    | OperationKind::Max
                    | OperationKind::NthLargest
                    | OperationKind::NthSmallest
                    | OperationKind::MapSum => {
                        words.apply_extreme(header, float_to_key(total));
                    }
                }
            }
            (AggregatorValueType::Int64, AggregateTotal::Float64(_))
            | (AggregatorValueType::Float64, AggregateTotal::Int64(_)) => {
                panic!("a contribution should have the value type of its aggregator")
            }
        }
    }

    /// Combines `ranges` into the state of the aggregator at `slot`, whose operation must have
    /// ranges.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    pub(super) fn apply_ranges(&self, slot: usize, ranges: &[KeyRange]) {
        self.words[slot].add_ranges(&self.headers[slot].stage, ranges);
    }

    /// # Returns
    ///
    /// The current state of the aggregator at `slot`.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    #[inline]
    pub(super) fn read(&self, slot: usize) -> AggregatorState {
        let CellHeader {
            operation,
            value_type,
            stage,
        } = &self.headers[slot];
        let words = &self.words[slot];
        let partial = match operation {
            OperationKind::Ave => {
                let wide = words.wide.load(Ordering::Acquire);
                let (total, count) = match value_type {
                    AggregatorValueType::Int64 => {
                        let (total, count) = unpack_int64_average(wide);
                        (AggregateTotal::Int64(total), count.into())
                    }
                    AggregatorValueType::Float64 => {
                        let (total, count) = unpack_float64_average(wide);
                        (AggregateTotal::Float64(total), count)
                    }
                };
                (count > 0).then(|| -> PartialAggregate { PartialAggregate::new(total, count) })
            }
            OperationKind::Sum
            | OperationKind::Min
            | OperationKind::Max
            | OperationKind::NthLargest
            | OperationKind::NthSmallest
            | OperationKind::MapSum => (stage.load(Ordering::Acquire) != CellHeader::EMPTY)
                .then(|| -> PartialAggregate {
                    let narrow = words.narrow.load(Ordering::Acquire);
                    let total = match (value_type, operation) {
                        (AggregatorValueType::Int64, OperationKind::Sum) if is_closed(narrow) => {
                            wait_until_wide(stage);
                            AggregateTotal::Int64(words.wide.load(Ordering::Acquire))
                        }
                        (AggregatorValueType::Int64, OperationKind::Sum) => {
                            AggregateTotal::Int64(narrow.into())
                        }
                        (AggregatorValueType::Float64, OperationKind::Sum) => {
                            AggregateTotal::Float64(f64::from_bits(narrow.cast_unsigned()))
                        }
                        _ => operation.key_to_total(*value_type, narrow),
                    };
                    PartialAggregate::new(total, 1)
                }),
        };
        AggregatorState::from_partial(*operation, partial)
    }

    /// # Returns
    ///
    /// The current state of the aggregator at `slot`, as it is stored.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is out of bounds.
    pub(super) fn to_stored_state(&self, slot: usize) -> StoredAggregatorState {
        let header = &self.headers[slot];
        let partial = if header.operation.has_ranges() {
            let mut ranges = self.words[slot].lock_ranges().to_vec();
            sort_from_best_to_worst(&mut ranges);
            (!ranges.is_empty()).then(|| -> PartialState {
                PartialState::Ranges(RankedRanges::new(header.value_type, ranges))
            })
        } else {
            self.read(slot)
                .partial()
                .copied()
                .map(PartialState::Aggregate)
        };
        StoredAggregatorState::from_partial(self.operation(slot), partial)
    }
}

/// The maximum number of ranges that an aggregator holds between two contributions.
const MAX_NUM_RANGES_PER_AGGREGATOR: usize = 4096;

/// The maximum number of ranges that all aggregators of a list hold between two contributions.
///
/// A job stores two lists in one row of the database. A range takes at most 19 bytes there, so both
/// lists together take 5 MB, which fits in one packet.
const MAX_NUM_RANGES: usize = 1 << 17;

/// The largest absolute value that [`CellWords::narrow`] takes for a sum of integers.
const MAX_NARROW_CONTRIBUTION: i64 = 1 << 39;

/// The absolute value of [`CellWords::narrow`] above which it is closed for a sum of integers.
const MAX_NARROW_SUM: i64 = 1 << 60;

/// More threads than contribute to an aggregator. Linux runs at most 2^22 at a time.
const MAX_NUM_THREADS: i64 = 1 << 22;

/// How far one addition of each thread can move [`CellWords::narrow`].
const MAX_NARROW_DRIFT: i64 = MAX_NUM_THREADS * MAX_NARROW_CONTRIBUTION;

/// What replaces the sum in [`CellWords::narrow`] when it is closed.
const CLOSED_NARROW: i64 = i64::MIN + MAX_NARROW_DRIFT;

/// The largest value of [`CellWords::narrow`] after it was closed.
const MAX_CLOSED_NARROW: i64 = CLOSED_NARROW + MAX_NARROW_DRIFT;

// A thread that finds `narrow` above its limit closes it, and one that finds it closed never adds
// to it again. So each thread adds to it at most once above the limit, and at most once after it
// was closed. The additions can't overflow, and an open word never looks closed.
const _: () =
    assert!(-(MAX_NARROW_SUM + MAX_NARROW_CONTRIBUTION + MAX_NARROW_DRIFT) > MAX_CLOSED_NARROW);

/// What describes an aggregator, and which of its words holds its state.
struct CellHeader {
    operation: OperationKind,
    value_type: AggregatorValueType,

    /// Only grows, in the order of the constants below. Averages don't use it.
    stage: AtomicU8,
}

impl CellHeader {
    /// [`CellWords::narrow`] is closed, and the state is moving to [`CellWords::wide`].
    const CLOSED: u8 = 2;
    /// There are no contributions, or no value yet for an operation with ranges.
    const EMPTY: u8 = 0;
    /// [`CellWords::narrow`] holds the state, or has just been closed.
    const NARROW: u8 = 1;
    /// [`CellWords::wide`] holds the state.
    const WIDE: u8 = 3;

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The header of the aggregator that `descriptor` describes, without contributions.
    fn new(descriptor: &AggregatorDescriptor) -> Self {
        Self {
            operation: descriptor.operation.into(),
            value_type: descriptor.value_type,
            stage: AtomicU8::new(Self::EMPTY),
        }
    }
}

/// The words that every contribution to an aggregator goes to, in a cache line of their own.
#[repr(align(64))]
struct CellWords {
    /// The sum for a sum of integers until it is closed, the bits of the sum for a sum of floats,
    /// and the key of the value for a minimum, a maximum or an operation with ranges.
    narrow: AtomicI64,

    /// The sum for a sum of integers once `narrow` is closed, and the packed sum and count for an
    /// average.
    wide: AtomicI128,

    /// The ranges, for an operation with ranges.
    ranges: Option<SharedRanges>,
}

impl CellWords {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The words of the aggregator that `descriptor` describes, without contributions. It holds at
    /// most `max_num_ranges` ranges, if its operation has any.
    fn new(descriptor: &AggregatorDescriptor, max_num_ranges: usize) -> Self {
        let (narrow, wide) = match (descriptor.operation, descriptor.value_type) {
            (AggregatorOperation::Min, _) => (i64::MAX, 0),
            (
                AggregatorOperation::Max
                | AggregatorOperation::NthLargest { .. }
                | AggregatorOperation::NthSmallest { .. },
                _,
            ) => (i64::MIN, 0),
            (AggregatorOperation::Sum | AggregatorOperation::Ave, AggregatorValueType::Int64)
            | (AggregatorOperation::MapSum { .. }, _) => (0, 0),
            // -0.0 is the only float that no addition notices.
            (AggregatorOperation::Sum, AggregatorValueType::Float64) => {
                ((-0.0f64).to_bits().cast_signed(), 0)
            }
            (AggregatorOperation::Ave, AggregatorValueType::Float64) => {
                (0, pack_float64_average(-0.0, 0))
            }
        };
        let ranges = match descriptor.operation {
            AggregatorOperation::Sum
            | AggregatorOperation::Ave
            | AggregatorOperation::Min
            | AggregatorOperation::Max
            | AggregatorOperation::MapSum { .. } => None,
            AggregatorOperation::NthLargest { n } | AggregatorOperation::NthSmallest { n } => {
                Some(SharedRanges {
                    n,
                    held: Box::new(Mutex::new(HeldRanges::new(n, max_num_ranges))),
                })
            }
        };
        Self {
            narrow: AtomicI64::new(narrow),
            wide: AtomicI128::new(wide),
            ranges,
        }
    }

    /// Adds `total` to a sum of integers.
    ///
    /// The sum is in `narrow`, which takes one addition however many threads contribute, until a
    /// contribution or the sum gets large.
    fn add_int64(&self, stage: &AtomicU8, total: i128) {
        // `Relaxed` is enough: a thread that finds `narrow` closed raises the stage, so everything
        // that happens after its contribution also finds the higher stage here.
        if stage.load(Ordering::Relaxed) < CellHeader::CLOSED {
            let Some(narrow_total) = i64::try_from(total).ok().filter(|total| -> bool {
                total.unsigned_abs() <= MAX_NARROW_CONTRIBUTION.unsigned_abs()
            }) else {
                self.move_to_wide(stage, total);
                return;
            };
            let previous = self.narrow.fetch_add(narrow_total, Ordering::Release);
            if !is_closed(previous) {
                if previous.unsigned_abs() <= MAX_NARROW_SUM.unsigned_abs() {
                    raise_stage(stage, CellHeader::NARROW);
                } else {
                    self.move_to_wide(stage, 0);
                }
                return;
            }
            raise_stage(stage, CellHeader::CLOSED);
        }
        self.wide.fetch_add(total, Ordering::Release);
    }

    /// Adds `total` to a sum of integers and moves the sum from `narrow` to `wide`, unless another
    /// thread has closed `narrow` already.
    fn move_to_wide(&self, stage: &AtomicU8, total: i128) {
        let narrow = self.narrow.swap(CLOSED_NARROW, Ordering::Release);
        if is_closed(narrow) {
            raise_stage(stage, CellHeader::CLOSED);
            self.wide.fetch_add(total, Ordering::Release);
        } else {
            self.wide
                .fetch_add(i128::from(narrow) + total, Ordering::Release);
            raise_stage(stage, CellHeader::WIDE);
        }
    }

    /// Adds `total`, the sum of `count` integers, to an average.
    fn add_int64_average(&self, total: i128, count: u64) {
        let count = u32::try_from(count).unwrap_or(u32::MAX);
        self.wide
            .fetch_update(
                Ordering::Release,
                Ordering::Relaxed,
                |packed| -> Option<i128> {
                    let (previous_total, previous_count) = unpack_int64_average(packed);
                    let count = previous_count.saturating_add(count);
                    Some(((previous_total + total) << u32::BITS) | i128::from(count))
                },
            )
            .expect("an update that always gives a new value should succeed");
    }

    /// Adds `total` to a sum of floats.
    fn add_float64(&self, stage: &AtomicU8, total: f64) {
        self.narrow
            .update(Ordering::Release, Ordering::Relaxed, |bits| -> i64 {
                (f64::from_bits(bits.cast_unsigned()) + total)
                    .to_bits()
                    .cast_signed()
            });
        raise_stage(stage, CellHeader::NARROW);
    }

    /// Adds `total`, the sum of `count` floats, to an average.
    fn add_float64_average(&self, total: f64, count: u64) {
        self.wide
            .fetch_update(
                Ordering::Release,
                Ordering::Relaxed,
                |packed| -> Option<i128> {
                    let (previous_total, previous_count) = unpack_float64_average(packed);
                    Some(pack_float64_average(
                        previous_total + total,
                        previous_count + count,
                    ))
                },
            )
            .expect("an update that always gives a new value should succeed");
    }

    /// Replaces the current key of a minimum or a maximum with `key` if `key` is beyond it.
    fn apply_extreme(&self, header: &CellHeader, key: i64) {
        // It fails if `key` isn't beyond the current one. The key only moves in one direction, so
        // every read that happens after the load that found this gets a key at least as good.
        let _ = self.narrow.try_update(
            Ordering::Release,
            Ordering::Relaxed,
            |current| -> Option<i64> {
                let is_beyond = if header.operation == OperationKind::Max {
                    key > current
                } else {
                    key < current
                };
                is_beyond.then_some(key)
            },
        );
        raise_stage(&header.stage, CellHeader::NARROW);
    }

    /// Adds `ranges` to those of an operation with ranges, and replaces the current key if the
    /// ranges give a better one.
    fn add_ranges(&self, stage: &AtomicU8, ranges: &[KeyRange]) {
        // A range at the current key or below it can't improve the key any more. The key only gets
        // better, so every read that happens after this load gets one at least as good.
        let current = self.load_best_key(stage);
        let Some(improving) = SortedRanges::new(
            self.shared_ranges().n,
            ranges
                .iter()
                .filter(|range| current.is_none_or(|current| range.key > current))
                .copied(),
        ) else {
            return;
        };

        let mut held = self.lock_ranges();
        if let Some(key) = held.add(improving) {
            self.narrow.store(key, Ordering::Release);
            raise_stage(stage, CellHeader::NARROW);
        }
        // Only the lock keeps the key from being replaced with a worse one.
        drop(held);
    }

    /// # Returns
    ///
    /// The current key of an operation with ranges, or [`None`] if there is none yet.
    fn load_best_key(&self, stage: &AtomicU8) -> Option<i64> {
        (stage.load(Ordering::Acquire) != CellHeader::EMPTY)
            .then(|| self.narrow.load(Ordering::Acquire))
    }

    /// Locks the ranges of an operation with ranges.
    ///
    /// # Returns
    ///
    /// The ranges.
    ///
    /// # Panics
    ///
    /// Panics if a thread panicked while it held the lock.
    fn lock_ranges(&self) -> MutexGuard<'_, HeldRanges> {
        self.shared_ranges()
            .held
            .lock()
            .expect("the ranges should not be poisoned")
    }

    /// # Returns
    ///
    /// The ranges of an operation with ranges, and its parameter.
    ///
    /// # Panics
    ///
    /// Panics if the operation has no ranges.
    const fn shared_ranges(&self) -> &SharedRanges {
        self.ranges
            .as_ref()
            .expect("an operation with ranges should have them")
    }
}

/// The ranges of an operation with ranges.
struct SharedRanges {
    /// The parameter of the operation, which can be read without the lock.
    n: NonZeroU64,

    /// The ranges. They are apart from `n`, whose cache line the lock would otherwise keep busy.
    held: Box<Mutex<HeldRanges>>,
}

/// # Returns
///
/// Whether `narrow`, the value of [`CellWords::narrow`] for a sum of integers, is one that the word
/// has after it was closed.
const fn is_closed(narrow: i64) -> bool {
    narrow <= MAX_CLOSED_NARROW
}

/// Waits until `stage` is [`CellHeader::WIDE`]. The thread that closed [`CellWords::narrow`] is
/// about to set it.
fn wait_until_wide(stage: &AtomicU8) {
    const NUM_SPINS_BEFORE_YIELD: u32 = 100;

    let mut num_spins = 0;
    while stage.load(Ordering::Acquire) != CellHeader::WIDE {
        if num_spins < NUM_SPINS_BEFORE_YIELD {
            num_spins += 1;
            hint::spin_loop();
        } else {
            thread::yield_now();
        }
    }
}

/// Raises `stage` to `min_stage`, without writing to it if it is there already.
fn raise_stage(stage: &AtomicU8, min_stage: u8) {
    if stage.load(Ordering::Relaxed) < min_stage {
        stage.fetch_max(min_stage, Ordering::Release);
    }
}

/// Splits the packed form of an average of integers.
///
/// The sum of fewer than 2^32 integers fits in its 96 bits, and the count stays at its maximum once
/// it gets there.
///
/// # Returns
///
/// A tuple containing:
///
/// * The sum, which is in the upper 96 bits.
/// * The count, which is in the lower 32 bits.
///
/// # Panics
///
/// Never: the count has 32 bits.
fn unpack_int64_average(packed: i128) -> (i128, u32) {
    let count = u32::try_from(packed & i128::from(u32::MAX))
        .expect("the lower 32 bits should fit in `u32`");
    (packed >> u32::BITS, count)
}

/// # Returns
///
/// The packed form of an average of floats: the bits of `total` in the upper 64 bits, and `count`
/// in the lower 64.
fn pack_float64_average(total: f64, count: u64) -> i128 {
    ((u128::from(total.to_bits()) << u64::BITS) | u128::from(count)).cast_signed()
}

/// The inverse of [`pack_float64_average`].
///
/// # Returns
///
/// A tuple containing:
///
/// * The sum.
/// * The count.
///
/// # Panics
///
/// Never: both have 64 bits.
fn unpack_float64_average(packed: i128) -> (f64, u64) {
    let packed = packed.cast_unsigned();
    let to_u64 = |half: u128| -> u64 {
        u64::try_from(half).expect("half of a 128-bit word should fit in `u64`")
    };
    (
        f64::from_bits(to_u64(packed >> u64::BITS)),
        to_u64(packed & u128::from(u64::MAX)),
    )
}

#[cfg(test)]
mod tests {
    use std::cmp;
    use std::collections::HashSet;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread::ScopedJoinHandle;
    use std::time::Duration;
    use std::time::Instant;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::SliceRandom;
    use serde::Serialize;
    use spider_core::task::AggregatorValue;

    use super::*;

    const OPERATIONS: [AggregatorOperation; 4] = [
        AggregatorOperation::Sum,
        AggregatorOperation::Ave,
        AggregatorOperation::Min,
        AggregatorOperation::Max,
    ];

    /// A prime. All totals in the concurrent tests have a known remainder, which a value that mixes
    /// two states, or misses a carry, almost never has.
    const MODULUS: i32 = 1_000_003;

    #[test]
    fn integers_are_combined_by_each_operation() {
        for (contributions, expected_values) in [
            (
                vec![Some(5), None, Some(-3), Some(4)],
                [
                    AggregatorValue::Int64(6),
                    AggregatorValue::Float64(2.0),
                    AggregatorValue::Int64(-3),
                    AggregatorValue::Int64(5),
                ],
            ),
            (
                vec![Some(1), Some(2)],
                [
                    AggregatorValue::Int64(3),
                    AggregatorValue::Float64(1.5),
                    AggregatorValue::Int64(1),
                    AggregatorValue::Int64(2),
                ],
            ),
            (
                vec![Some(0)],
                [
                    AggregatorValue::Int64(0),
                    AggregatorValue::Float64(0.0),
                    AggregatorValue::Int64(0),
                    AggregatorValue::Int64(0),
                ],
            ),
            (vec![None, None], [AggregatorValue::Null; 4]),
            (Vec::new(), [AggregatorValue::Null; 4]),
        ] {
            for (operation, expected_value) in OPERATIONS.into_iter().zip(expected_values) {
                let state = combine_integers(operation, &contributions);
                assert_eq!(
                    state.value(),
                    expected_value,
                    "{operation:?} of {contributions:?}"
                );
            }
        }
    }

    #[test]
    fn floats_are_combined_by_each_operation() {
        for (contributions, expected_values) in [
            (
                vec![Some(0.5), None, Some(-2.0), Some(4.5)],
                [Some(3.0), Some(1.0), Some(-2.0), Some(4.5)],
            ),
            (
                vec![Some(f64::INFINITY), Some(1.0)],
                [
                    Some(f64::INFINITY),
                    Some(f64::INFINITY),
                    Some(1.0),
                    Some(f64::INFINITY),
                ],
            ),
            (vec![None, None], [None; 4]),
            (Vec::new(), [None; 4]),
        ] {
            for (operation, expected_value) in OPERATIONS.into_iter().zip(expected_values) {
                let state = combine_floats(operation, &contributions);
                assert_eq!(
                    state.value(),
                    expected_value.map_or(AggregatorValue::Null, AggregatorValue::Float64),
                    "{operation:?} of {contributions:?}"
                );
            }
        }
    }

    #[test]
    fn nan_is_above_every_other_float_and_negative_zero_below_zero() {
        for nan in [f64::NAN, -f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)] {
            for contributions in [
                [Some(nan), Some(f64::INFINITY)],
                [Some(f64::INFINITY), Some(nan)],
            ] {
                assert_eq!(
                    float_bits(combine_floats(AggregatorOperation::Min, &contributions)),
                    f64::INFINITY.to_bits()
                );
                assert_eq!(
                    float_bits(combine_floats(AggregatorOperation::Max, &contributions)),
                    f64::NAN.to_bits()
                );
                for operation in [AggregatorOperation::Sum, AggregatorOperation::Ave] {
                    assert!(
                        f64::from_bits(float_bits(combine_floats(operation, &contributions)))
                            .is_nan()
                    );
                }
            }
        }
        for contributions in [[Some(-0.0), Some(0.0)], [Some(0.0), Some(-0.0)]] {
            assert_eq!(
                float_bits(combine_floats(AggregatorOperation::Min, &contributions)),
                (-0.0f64).to_bits()
            );
            assert_eq!(
                float_bits(combine_floats(AggregatorOperation::Max, &contributions)),
                0.0f64.to_bits()
            );
        }
    }

    #[test]
    fn an_aggregator_with_one_contribution_has_its_value() {
        for value in [i64::MIN, -1, 0, i64::MAX] {
            for operation in [
                AggregatorOperation::Sum,
                AggregatorOperation::Min,
                AggregatorOperation::Max,
            ] {
                assert_eq!(
                    combine_integers(operation, &[Some(value)]).value(),
                    AggregatorValue::Int64(value),
                    "{operation:?}"
                );
            }
        }
        for value in [
            f64::NEG_INFINITY,
            f64::MIN,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        ] {
            for operation in OPERATIONS {
                assert_eq!(
                    float_bits(combine_floats(operation, &[Some(value)])),
                    value.to_bits(),
                    "{operation:?} of {value}"
                );
            }
        }
    }

    #[test]
    fn an_integer_sum_is_exact_in_any_order_and_overflows_only_at_the_end() {
        const NUM_ORDERS: usize = 50;
        const NARROW_LIMIT: i64 = MAX_NARROW_CONTRIBUTION;

        for (contributions, expected_sum) in [
            (
                vec![i64::MAX, i64::MAX, 7, i64::MIN, i64::MIN, 1],
                AggregatorValue::Int64(6),
            ),
            (
                vec![
                    NARROW_LIMIT,
                    -NARROW_LIMIT,
                    NARROW_LIMIT + 1,
                    -NARROW_LIMIT - 1,
                    5,
                ],
                AggregatorValue::Int64(5),
            ),
            (vec![i64::MAX, 0], AggregatorValue::Int64(i64::MAX)),
            (vec![i64::MIN, 0], AggregatorValue::Int64(i64::MIN)),
            (vec![i64::MAX, 1, 0], AggregatorValue::Overflow),
            (vec![i64::MIN, -1, 0], AggregatorValue::Overflow),
        ] {
            let mut contributions: Vec<Option<i64>> = contributions.into_iter().map(Some).collect();
            for _ in 0..NUM_ORDERS {
                contributions.shuffle(&mut rand::rng());
                let state = combine_integers(AggregatorOperation::Sum, &contributions);
                assert_eq!(state.value(), expected_sum, "sum of {contributions:?}");
            }
        }
    }

    #[test]
    fn integer_average_does_not_overflow() {
        let state = combine_integers(
            AggregatorOperation::Ave,
            &[
                Some(i64::MAX),
                Some(i64::MAX),
                Some(i64::MIN),
                Some(i64::MIN),
            ],
        );
        assert_eq!(state.value(), AggregatorValue::Float64(-0.5));
    }

    #[test]
    fn the_count_of_an_integer_average_does_not_wrap() {
        let max_count = u64::from(u32::MAX);
        let cells = create_cells(AggregatorOperation::Ave, AggregatorValueType::Int64);
        cells.apply(0, &integers(-3, max_count - 2));
        cells.apply(0, &integers(1, 1));
        assert_eq!(cells.read(0).partial(), Some(&integers(-2, max_count - 1)));
        for counts in [
            [max_count - 1, 1, 1],
            [2, max_count, 1],
            [1, u64::MAX, u64::MAX],
        ] {
            let cells = create_cells(AggregatorOperation::Ave, AggregatorValueType::Int64);
            for count in counts {
                cells.apply(0, &integers(1, count));
            }
            assert_eq!(
                cells.read(0).value(),
                AggregatorValue::Overflow,
                "{counts:?}"
            );
        }
    }

    #[test]
    fn combining_two_combined_states_equals_combining_their_contributions() {
        let first = [Some(4), None, Some(9)];
        let second = [Some(-7), Some(1), Some(i64::MAX)];
        for operation in OPERATIONS {
            let cells = create_cells(operation, AggregatorValueType::Int64);
            for contributions in [first, second] {
                cells.apply(
                    0,
                    combine_integers(operation, &contributions)
                        .partial()
                        .expect("the state should have contributions"),
                );
            }
            assert_eq!(
                cells.read(0),
                combine_integers(operation, &[first, second].concat()),
                "{operation:?}"
            );
        }
    }

    #[test]
    fn operations_without_ranges_have_no_lock_and_take_one_cache_line() {
        assert_eq!(size_of::<CellWords>(), 64);
        assert_eq!(size_of::<CellHeader>(), 3);
        for operation in [
            AggregatorOperation::Sum,
            AggregatorOperation::Ave,
            AggregatorOperation::Min,
            AggregatorOperation::Max,
        ] {
            let cells = create_cells(operation, AggregatorValueType::Int64);
            assert!(cells.words[0].ranges.is_none(), "{operation:?}");
        }
    }

    #[test]
    fn the_nth_value_can_be_the_worst_one_of_its_type() {
        for (operation, value_type, worst_value) in [
            (
                nth_largest(2),
                AggregatorValueType::Int64,
                AggregatorValue::Int64(i64::MIN),
            ),
            (
                nth_smallest(2),
                AggregatorValueType::Int64,
                AggregatorValue::Int64(i64::MAX),
            ),
        ] {
            let cells = create_cells(operation, value_type);
            let worst = |count| -> [KeyRange; 1] {
                [KeyRange {
                    key: i64::MIN,
                    count,
                }]
            };
            cells.apply_ranges(0, &worst(1));
            assert_eq!(cells.read(0).value(), AggregatorValue::Null);
            cells.apply_ranges(0, &worst(1));
            assert_eq!(cells.read(0).value(), worst_value);
            assert_eq!(cells.to_stored_state(0).value(), worst_value);
        }
    }

    #[test]
    fn ranges_that_cannot_improve_the_value_and_reads_do_not_wait_for_the_lock() {
        const TIMEOUT: Duration = Duration::from_secs(60);

        let cells = create_cells(nth_largest(2), AggregatorValueType::Int64);
        cells.apply_ranges(0, &[KeyRange { key: 5, count: 2 }]);
        let held = cells.words[0].lock_ranges();
        std::thread::scope(|scope| {
            let (sender, receiver) = mpsc::channel();
            let cells = &cells;
            scope.spawn(move || {
                cells.apply_ranges(
                    0,
                    &[KeyRange { key: 5, count: 9 }, KeyRange { key: 4, count: 9 }],
                );
                sender
                    .send(cells.read(0).value())
                    .expect("the receiver should wait");
            });
            let value = receiver.recv_timeout(TIMEOUT);
            // The thread must end before the scope does, also if it waits for the lock.
            drop(held);
            assert_eq!(value, Ok(AggregatorValue::Int64(5)));
        });
    }

    #[test]
    fn the_operation_is_known_without_the_lock() {
        const TIMEOUT: Duration = Duration::from_secs(60);

        for operation in [nth_largest(7), nth_smallest(7)] {
            let cells = create_cells(operation, AggregatorValueType::Int64);
            let held = cells.words[0].lock_ranges();
            std::thread::scope(|scope| {
                let (sender, receiver) = mpsc::channel();
                let cells = &cells;
                scope.spawn(move || {
                    sender
                        .send(cells.operation(0))
                        .expect("the receiver should wait");
                });
                let known_operation = receiver.recv_timeout(TIMEOUT);
                // The thread must end before the scope does, also if it waits for the lock.
                drop(held);
                assert_eq!(known_operation, Ok(operation));
            });
        }
    }

    #[test]
    fn the_first_nth_value_is_stored_before_reads_look_for_it() {
        const NUM_ROUNDS: usize = 10;
        const NUM_AGGREGATORS: usize = 50_000;
        const NUM_READERS: usize = 3;
        const KEY: i64 = 5;
        const TIMEOUT: Duration = Duration::from_secs(60);

        let descriptor = create_descriptor(nth_largest(1), AggregatorValueType::Int64);
        for _ in 0..NUM_ROUNDS {
            let cells = AggregatorCells::new(&vec![descriptor; NUM_AGGREGATORS]);
            let barrier = Barrier::new(NUM_READERS + 1);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    for slot in 0..NUM_AGGREGATORS {
                        cells.apply_ranges(slot, &[KeyRange { key: KEY, count: 1 }]);
                    }
                });
                for _ in 0..NUM_READERS {
                    scope.spawn(|| {
                        barrier.wait();
                        let start = Instant::now();
                        for slot in 0..NUM_AGGREGATORS {
                            let mut value = cells.read(slot).value();
                            while value == AggregatorValue::Null {
                                assert!(start.elapsed() < TIMEOUT, "aggregator {slot} is empty");
                                value = cells.read(slot).value();
                            }
                            assert_eq!(value, AggregatorValue::Int64(KEY), "aggregator {slot}");
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn aggregators_with_ranges_share_the_limit_of_a_list() {
        const NUM_RANGES_PER_REPORT: usize = 64;

        for (num_aggregators, expected_limit) in [(1, 4096), (32, 4096), (1023, 128)] {
            // An operation without ranges doesn't count.
            let mut descriptors =
                vec![
                    create_descriptor(nth_largest(1 << 32), AggregatorValueType::Int64);
                    num_aggregators
                ];
            descriptors.push(create_descriptor(
                AggregatorOperation::Sum,
                AggregatorValueType::Int64,
            ));
            let cells = AggregatorCells::new(&descriptors);
            let ranges = [KeyRange { key: 0, count: 1 }; NUM_RANGES_PER_REPORT];
            let last_slot = num_aggregators - 1;
            let num_ranges = || cells.words[last_slot].lock_ranges().to_vec().len();
            for _ in 0..expected_limit / NUM_RANGES_PER_REPORT {
                cells.apply_ranges(last_slot, &ranges);
            }
            assert_eq!(
                num_ranges(),
                expected_limit,
                "with {num_aggregators} aggregators"
            );
            cells.apply_ranges(last_slot, &ranges);
            assert!(num_ranges() < expected_limit);
        }
    }

    #[test]
    fn concurrent_sums_are_exact_and_never_read_torn() {
        let modulus = i64::from(MODULUS);
        let narrow_factor = MAX_NARROW_CONTRIBUTION / modulus;
        let max_factor = i64::MAX / modulus;
        for seed in 0..8 {
            for (what, value_type, factors, is_overflow_expected) in [
                (
                    "small integers",
                    AggregatorValueType::Int64,
                    -100..=100,
                    Some(false),
                ),
                (
                    "integers on both sides of the narrow limit",
                    AggregatorValueType::Int64,
                    -2 * narrow_factor..=2 * narrow_factor,
                    Some(false),
                ),
                (
                    "integers of every size",
                    AggregatorValueType::Int64,
                    -max_factor..=max_factor,
                    None,
                ),
                (
                    "large positive integers",
                    AggregatorValueType::Int64,
                    0..=max_factor,
                    Some(true),
                ),
                (
                    "large negative integers",
                    AggregatorValueType::Int64,
                    -max_factor..=0,
                    Some(true),
                ),
                (
                    "floats",
                    AggregatorValueType::Float64,
                    -1_000..=1_000,
                    Some(false),
                ),
            ] {
                let context = format!("{what}, seed {seed}");
                let mut rng = StdRng::seed_from_u64(seed);
                let contributions = create_contributions(|| -> PartialAggregate {
                    create_value(value_type, modulus * rng.random_range(factors.clone()))
                });
                let state = apply_concurrently(
                    AggregatorOperation::Sum,
                    value_type,
                    &contributions,
                    |partial| {
                        assert!(
                            is_multiple_of_modulus(partial.total(), 0),
                            "torn sum {partial:?}, {context}"
                        );
                    },
                );
                let expected_sum = add(&contributions);
                assert_eq!(
                    state.partial().map(PartialAggregate::total),
                    Some(expected_sum),
                    "{context}"
                );
                let expected_value = match expected_sum {
                    AggregateTotal::Int64(sum) => {
                        i64::try_from(sum).map_or(AggregatorValue::Overflow, AggregatorValue::Int64)
                    }
                    AggregateTotal::Float64(sum) => AggregatorValue::Float64(sum),
                };
                assert_eq!(state.value(), expected_value, "{context}");
                if let Some(is_overflow_expected) = is_overflow_expected {
                    assert_eq!(
                        expected_value == AggregatorValue::Overflow,
                        is_overflow_expected,
                        "{context}"
                    );
                }
            }
        }
    }

    #[test]
    fn concurrent_averages_are_exact_and_never_read_torn() {
        let modulus = i64::from(MODULUS);
        for seed in 0..8 {
            for (value_type, max_factor) in [
                (AggregatorValueType::Int64, i64::MAX / modulus - 1),
                (AggregatorValueType::Float64, 1_000),
            ] {
                let context = format!("{value_type:?}, seed {seed}");
                let mut rng = StdRng::seed_from_u64(seed);
                // The remainder of every total is that of the count.
                let contributions = create_contributions(|| -> PartialAggregate {
                    create_value(
                        value_type,
                        modulus * rng.random_range(-max_factor..=max_factor) + 1,
                    )
                });
                let state = apply_concurrently(
                    AggregatorOperation::Ave,
                    value_type,
                    &contributions,
                    |partial| {
                        assert!(
                            is_multiple_of_modulus(partial.total(), partial.count()),
                            "torn average {partial:?}, {context}"
                        );
                    },
                );
                let count = contributions.iter().map(Vec::len).sum::<usize>();
                assert_eq!(
                    state.partial(),
                    Some(&PartialAggregate::new(
                        add(&contributions),
                        u64::try_from(count).expect("the count should fit")
                    )),
                    "{context}"
                );
            }
        }
    }

    #[test]
    fn concurrent_extremes_only_move_in_one_direction_to_the_exact_one() {
        for seed in 0..8 {
            for value_type in [AggregatorValueType::Int64, AggregatorValueType::Float64] {
                for operation in [AggregatorOperation::Min, AggregatorOperation::Max] {
                    let context = format!("{operation:?} of {value_type:?}, seed {seed}");
                    let mut rng = StdRng::seed_from_u64(seed);
                    let contributions = create_contributions(|| -> PartialAggregate {
                        PartialAggregate::new(
                            match value_type {
                                AggregatorValueType::Int64 => {
                                    AggregateTotal::Int64(rng.random::<i64>().into())
                                }
                                AggregatorValueType::Float64 => {
                                    AggregateTotal::Float64(rng.random_range(-1e9..1e9))
                                }
                            },
                            1,
                        )
                    });
                    let totals: Vec<AggregateTotal> = contributions
                        .iter()
                        .flatten()
                        .map(PartialAggregate::total)
                        .collect();
                    let known_totals: HashSet<String> =
                        totals.iter().map(|total| format!("{total:?}")).collect();

                    let state =
                        apply_concurrently(operation, value_type, &contributions, |partial| {
                            let total = format!("{:?}", partial.total());
                            assert!(
                                known_totals.contains(&total),
                                "{total} was never contributed, {context}"
                            );
                        });

                    let expected_total = if operation == AggregatorOperation::Max {
                        totals.into_iter().max_by(compare)
                    } else {
                        totals.into_iter().min_by(compare)
                    };
                    assert_eq!(
                        state.partial().map(PartialAggregate::total),
                        expected_total,
                        "{context}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_narrow_sum_is_closed_before_it_can_overflow() {
        const NUM_THREADS: usize = 8;
        const NUM_ADDITIONS: usize = 10_000;

        for sign in [1, -1] {
            let words = CellWords {
                narrow: AtomicI64::new(sign * (MAX_NARROW_SUM - MAX_NARROW_CONTRIBUTION)),
                wide: AtomicI128::new(0),
                ranges: None,
            };
            let stage = AtomicU8::new(CellHeader::NARROW);
            let barrier = Barrier::new(NUM_THREADS);
            std::thread::scope(|scope| {
                for _ in 0..NUM_THREADS {
                    scope.spawn(|| {
                        barrier.wait();
                        for _ in 0..NUM_ADDITIONS {
                            words.add_int64(&stage, i128::from(sign * MAX_NARROW_CONTRIBUTION));
                        }
                    });
                }
            });

            assert_eq!(stage.load(Ordering::Relaxed), CellHeader::WIDE);
            let drift = words.narrow.load(Ordering::Relaxed) - CLOSED_NARROW;
            let num_threads = i64::try_from(NUM_THREADS).expect("8 should fit");
            assert!(
                (0..=num_threads * MAX_NARROW_CONTRIBUTION).contains(&(sign * drift)),
                "{drift} is more than one addition per thread after the narrow word was closed"
            );
            let num_additions = i128::try_from(NUM_THREADS * NUM_ADDITIONS)
                .expect("the number of additions should fit");
            assert_eq!(
                i128::from(sign) * words.wide.load(Ordering::Relaxed),
                i128::from(MAX_NARROW_SUM)
                    + (num_additions - 1) * i128::from(MAX_NARROW_CONTRIBUTION)
            );
        }
    }

    #[test]
    fn threads_that_miss_that_a_narrow_sum_was_closed_contribute_to_and_read_the_whole_sum() {
        const FIRST: i64 = 4;
        const LARGE: i64 = 1 << 50;
        const LATE: i64 = 1;
        const TIME_TO_READ: Duration = Duration::from_millis(50);

        let sum = create_cells(AggregatorOperation::Sum, AggregatorValueType::Int64);
        sum.apply(0, &integers(FIRST, 1));
        sum.apply(0, &integers(LARGE, 1));
        assert_eq!(sum.read(0).value(), AggregatorValue::Int64(FIRST + LARGE));

        // What a thread finds that has loaded the stage before the large contribution.
        let stage = &sum.headers[0].stage;
        stage.store(CellHeader::NARROW, Ordering::Release);
        for _ in 0..2 {
            sum.apply(0, &integers(LATE, 1));
        }
        assert_eq!(
            sum.words[0].narrow.load(Ordering::Relaxed),
            CLOSED_NARROW + LATE,
            "only the first late contribution should reach the narrow word"
        );
        let value = std::thread::scope(|scope| {
            let reader = scope.spawn(|| sum.read(0).value());
            std::thread::sleep(TIME_TO_READ);
            stage.store(CellHeader::WIDE, Ordering::Release);
            reader.join().expect("the reader should not panic")
        });
        assert_eq!(value, AggregatorValue::Int64(FIRST + LARGE + 2 * LATE));
    }

    #[test]
    fn concurrent_reads_of_a_sum_do_not_contradict_each_other_while_its_narrow_word_is_closed() {
        const NUM_ROUNDS: usize = 20;
        const NUM_SUMS: usize = 100_000;
        const NUM_READERS: usize = 3;
        const FIRST: i64 = 4;
        const LATER: [i64; 3] = [1, 1 << 50, 1 << 51];

        let descriptor = create_descriptor(AggregatorOperation::Sum, AggregatorValueType::Int64);
        for _ in 0..NUM_ROUNDS {
            let sums = AggregatorCells::new(&vec![descriptor; NUM_SUMS]);
            for slot in 0..NUM_SUMS {
                sums.apply(slot, &integers(FIRST, 1));
            }
            let read = |slot| -> i64 {
                match sums.read(slot).value() {
                    AggregatorValue::Int64(value) => value,
                    value => panic!("sum {slot} is {value:?}"),
                }
            };
            let barrier = Barrier::new(LATER.len() + NUM_READERS);
            let values: Vec<Vec<i64>> = std::thread::scope(|scope| {
                for contribution in LATER {
                    let (sums, barrier) = (&sums, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        for slot in 0..NUM_SUMS {
                            sums.apply(slot, &integers(contribution, 1));
                        }
                    });
                }
                let mut readers = Vec::with_capacity(NUM_READERS);
                for _ in 0..NUM_READERS {
                    readers.push(scope.spawn(|| -> Vec<i64> {
                        barrier.wait();
                        (0..NUM_SUMS).map(read).collect()
                    }));
                }
                readers
                    .into_iter()
                    .map(|reader| reader.join().expect("a reader should not panic"))
                    .collect()
            });
            for slot in 0..NUM_SUMS {
                // Every contribution is a power of two of its own, so a sum is a set of them. If
                // one of two sets contains the other, the larger number is the larger set.
                let mut contained: Vec<i64> = values.iter().map(|values| values[slot]).collect();
                contained.push(FIRST);
                contained.push(FIRST + LATER.iter().sum::<i64>());
                contained.sort_unstable();
                assert!(
                    contained.is_sorted_by(|smaller, larger| smaller & !larger == 0),
                    "sum {slot} was read as {contained:x?}"
                );
                assert_eq!(read(slot), FIRST + LATER.iter().sum::<i64>());
            }
        }
    }

    #[test]
    fn a_sum_contains_the_earlier_contributions_of_a_thread_while_its_narrow_word_is_closed() {
        const NUM_ROUNDS: usize = 20;
        const NUM_SUMS: usize = 200_000;
        const NUM_READERS: usize = 4;
        const SMALL: i64 = 1;
        const LARGE: i64 = 1 << 41;
        const LARGE_AFTER_SMALL: i64 = 1 << 42;

        let descriptor = create_descriptor(AggregatorOperation::Sum, AggregatorValueType::Int64);
        for _ in 0..NUM_ROUNDS {
            let sums = AggregatorCells::new(&vec![descriptor; NUM_SUMS]);
            let barrier = Barrier::new(NUM_READERS + 2);
            std::thread::scope(|scope| {
                for values in [vec![LARGE], vec![SMALL, LARGE_AFTER_SMALL]] {
                    let (sums, barrier) = (&sums, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        for slot in 0..NUM_SUMS {
                            for value in &values {
                                sums.apply(slot, &integers(*value, 1));
                            }
                        }
                    });
                }
                for _ in 0..NUM_READERS {
                    scope.spawn(|| {
                        barrier.wait();
                        for slot in 0..NUM_SUMS {
                            let value = read_until_containing(&sums, slot, LARGE_AFTER_SMALL);
                            assert_eq!(value & SMALL, SMALL, "sum {slot} is {value}");
                        }
                    });
                }
            });
            for slot in 0..NUM_SUMS {
                assert_eq!(
                    sums.read(slot).value(),
                    AggregatorValue::Int64(SMALL + LARGE + LARGE_AFTER_SMALL),
                    "sum {slot}"
                );
            }
        }
    }

    /// Reads the sum at `slot` of `sums` until it contains `contribution`, a power of two that no
    /// other contribution contains.
    ///
    /// # Returns
    ///
    /// The first sum with the contribution.
    ///
    /// # Panics
    ///
    /// Panics if the contribution doesn't appear for a minute.
    fn read_until_containing(sums: &AggregatorCells, slot: usize, contribution: i64) -> i64 {
        const TIMEOUT: Duration = Duration::from_secs(60);

        let start = Instant::now();
        loop {
            if let AggregatorValue::Int64(value) = sums.read(slot).value()
                && value & contribution != 0
            {
                return value;
            }
            assert!(
                start.elapsed() < TIMEOUT,
                "sum {slot} misses {contribution}"
            );
        }
    }

    /// Applies each list of `contributions` to one aggregator of `operation` and `value_type`, in a
    /// thread of its own, while other threads read the aggregator and pass what they read to
    /// `check`.
    ///
    /// # Returns
    ///
    /// The final state.
    ///
    /// # Panics
    ///
    /// Panics if `check` panics, or if a state that is read follows one with more contributions.
    fn apply_concurrently(
        operation: AggregatorOperation,
        value_type: AggregatorValueType,
        contributions: &[Vec<PartialAggregate>],
        check: impl Fn(&PartialAggregate) + Sync,
    ) -> AggregatorState {
        const NUM_READERS: usize = 2;

        let cells = create_cells(operation, value_type);
        let barrier = Barrier::new(contributions.len() + NUM_READERS);
        let is_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (cells, barrier) = (&cells, &barrier);
            let mut contributors = Vec::with_capacity(contributions.len());
            for partials in contributions {
                contributors.push(scope.spawn(move || {
                    barrier.wait();
                    for partial in partials {
                        cells.apply(0, partial);
                    }
                }));
            }
            for _ in 0..NUM_READERS {
                scope.spawn(|| {
                    let mut previous: Option<PartialAggregate> = None;
                    barrier.wait();
                    while !is_done.load(Ordering::Relaxed) {
                        let state = cells.read(0);
                        let Some(partial) = state.partial() else {
                            assert!(previous.is_none(), "contributions disappeared");
                            continue;
                        };
                        check(partial);
                        if let Some(previous) = previous {
                            let direction = compare(&partial.total(), &previous.total());
                            let is_going_back = match operation {
                                AggregatorOperation::Sum => false,
                                AggregatorOperation::Ave => partial.count() < previous.count(),
                                AggregatorOperation::Min => direction.is_gt(),
                                AggregatorOperation::Max => direction.is_lt(),
                                AggregatorOperation::NthLargest { .. }
                                | AggregatorOperation::NthSmallest { .. } => {
                                    panic!("{operation:?} takes ranges")
                                }
                                AggregatorOperation::MapSum { .. } => {
                                    panic!("{operation:?} takes maps")
                                }
                            };
                            assert!(!is_going_back, "{partial:?} was read after {previous:?}");
                        }
                        previous = Some(*partial);
                    }
                });
            }
            let results: Vec<_> = contributors
                .into_iter()
                .map(ScopedJoinHandle::join)
                .collect();
            is_done.store(true, Ordering::Relaxed);
            for result in results {
                result.expect("a contributing thread should not panic");
            }
        });
        cells.read(0)
    }

    /// # Returns
    ///
    /// The contributions of several threads, each made by `create`.
    fn create_contributions(
        mut create: impl FnMut() -> PartialAggregate,
    ) -> Vec<Vec<PartialAggregate>> {
        const NUM_THREADS: usize = 8;
        const NUM_CONTRIBUTIONS_PER_THREAD: usize = 2_000;

        std::iter::repeat_with(|| -> Vec<PartialAggregate> {
            std::iter::repeat_with(&mut create)
                .take(NUM_CONTRIBUTIONS_PER_THREAD)
                .collect()
        })
        .take(NUM_THREADS)
        .collect()
    }

    /// # Returns
    ///
    /// A descriptor of an aggregator that its job defines.
    const fn create_descriptor(
        operation: AggregatorOperation,
        value_type: AggregatorValueType,
    ) -> AggregatorDescriptor {
        AggregatorDescriptor {
            operation,
            value_type,
        }
    }

    /// # Returns
    ///
    /// The operation for the `n`th largest value.
    ///
    /// # Panics
    ///
    /// Panics if `n` is 0.
    fn nth_largest(n: u64) -> AggregatorOperation {
        AggregatorOperation::NthLargest {
            n: NonZeroU64::new(n).expect("`n` should not be 0"),
        }
    }

    /// # Returns
    ///
    /// The operation for the `n`th smallest value.
    ///
    /// # Panics
    ///
    /// Panics if `n` is 0.
    fn nth_smallest(n: u64) -> AggregatorOperation {
        AggregatorOperation::NthSmallest {
            n: NonZeroU64::new(n).expect("`n` should not be 0"),
        }
    }

    /// # Returns
    ///
    /// One aggregator without contributions.
    fn create_cells(
        operation: AggregatorOperation,
        value_type: AggregatorValueType,
    ) -> AggregatorCells {
        AggregatorCells::new(&[create_descriptor(operation, value_type)])
    }

    /// # Returns
    ///
    /// The combination of `count` integers with `total`.
    fn integers(total: i64, count: u64) -> PartialAggregate {
        PartialAggregate::new(AggregateTotal::Int64(total.into()), count)
    }

    /// # Returns
    ///
    /// The contribution `value` to an aggregator of `value_type`.
    ///
    /// # Panics
    ///
    /// Panics if `value` should be a float but doesn't fit in [`i32`].
    fn create_value(value_type: AggregatorValueType, value: i64) -> PartialAggregate {
        match value_type {
            AggregatorValueType::Int64 => integers(value, 1),
            AggregatorValueType::Float64 => {
                let value = i32::try_from(value).expect("the value should fit in `i32`");
                PartialAggregate::new(AggregateTotal::Float64(value.into()), 1)
            }
        }
    }

    /// # Returns
    ///
    /// The sum of `contributions`, of which there must be some, all of the same value type.
    ///
    /// # Panics
    ///
    /// Panics if there are no contributions, or if their value types differ.
    fn add(contributions: &[Vec<PartialAggregate>]) -> AggregateTotal {
        contributions
            .iter()
            .flatten()
            .map(PartialAggregate::total)
            .reduce(|left, right| match (left, right) {
                (AggregateTotal::Int64(left), AggregateTotal::Int64(right)) => {
                    AggregateTotal::Int64(left + right)
                }
                (AggregateTotal::Float64(left), AggregateTotal::Float64(right)) => {
                    AggregateTotal::Float64(left + right)
                }
                (left, right) => panic!("{left:?} and {right:?} should have the same type"),
            })
            .expect("there should be contributions")
    }

    /// # Returns
    ///
    /// Whether `total` minus `offset` is a multiple of [`MODULUS`].
    ///
    /// # Panics
    ///
    /// Panics if `offset` doesn't fit in [`u32`].
    fn is_multiple_of_modulus(total: AggregateTotal, offset: u64) -> bool {
        let offset = u32::try_from(offset).expect("the offset should fit in `u32`");
        match total {
            AggregateTotal::Int64(total) => (total - i128::from(offset)) % i128::from(MODULUS) == 0,
            AggregateTotal::Float64(total) => {
                (total - f64::from(offset)) % f64::from(MODULUS) == 0.0
            }
        }
    }

    /// # Returns
    ///
    /// The order of `left` and `right`.
    ///
    /// # Panics
    ///
    /// Panics if their value types differ.
    fn compare(left: &AggregateTotal, right: &AggregateTotal) -> cmp::Ordering {
        match (left, right) {
            (AggregateTotal::Int64(left), AggregateTotal::Int64(right)) => left.cmp(right),
            (AggregateTotal::Float64(left), AggregateTotal::Float64(right)) => {
                left.total_cmp(right)
            }
            (left, right) => panic!("{left:?} and {right:?} should have the same type"),
        }
    }

    /// # Returns
    ///
    /// The state of an aggregator of `operation` after `contributions`, in order.
    ///
    /// # Panics
    ///
    /// Panics if a contribution fails to serialize or to decode.
    fn combine_integers(
        operation: AggregatorOperation,
        contributions: &[Option<i64>],
    ) -> AggregatorState {
        combine(operation, AggregatorValueType::Int64, contributions)
    }

    /// # Returns
    ///
    /// The state of an aggregator of `operation` after `contributions`, in order.
    ///
    /// # Panics
    ///
    /// Panics if a contribution fails to serialize or to decode.
    fn combine_floats(
        operation: AggregatorOperation,
        contributions: &[Option<f64>],
    ) -> AggregatorState {
        combine(operation, AggregatorValueType::Float64, contributions)
    }

    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the contributed values.
    ///
    /// # Returns
    ///
    /// The state of an aggregator of `operation` and `value_type` after `contributions`, in order.
    ///
    /// # Panics
    ///
    /// Panics if a contribution fails to serialize or to decode.
    fn combine<ValueType: Serialize>(
        operation: AggregatorOperation,
        value_type: AggregatorValueType,
        contributions: &[ValueType],
    ) -> AggregatorState {
        let cells = create_cells(operation, value_type);
        for contribution in contributions {
            let payload =
                rmp_serde::to_vec(contribution).expect("the contribution should serialize");
            if let Some(partial) = PartialAggregate::decode(value_type, &payload)
                .expect("the contribution should decode")
            {
                cells.apply(0, &partial);
            }
        }
        cells.read(0)
    }

    /// # Returns
    ///
    /// The bits of the value of `state`.
    ///
    /// # Panics
    ///
    /// Panics if the value isn't a float.
    fn float_bits(state: AggregatorState) -> u64 {
        match state.value() {
            AggregatorValue::Float64(value) => value.to_bits(),
            value => panic!("{value:?} should be a float"),
        }
    }
}
