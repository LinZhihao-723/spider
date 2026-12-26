//! The aggregators that the tasks of a job update and read.

use std::sync::Arc;

use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::types::id::JobId;
use spider_core::types::io::TaskOutput;

use crate::aggregator::AggregatorState;
use crate::aggregator::InheritedAggregatorState;
use crate::aggregator::JobAggregatorState;
use crate::aggregator::OperationKind;
use crate::aggregator::PartialState;
use crate::aggregator::index_to_aggregator_id;
use crate::cache::aggregator_cell::AggregatorCells;
use crate::cache::error::ReportRejection;
use crate::db::DbError;
use crate::job_submission::JobSubmissionError;

/// The aggregators that the tasks of one job can use, by [`AggregatorId`].
///
/// A job shares the aggregators that it inherits with the job that defines them.
#[derive(Default)]
pub struct JobAggregators {
    /// The inherited aggregators, then those that the job defines.
    entries: Vec<AggregatorEntry>,

    /// What the job's own tasks contributed to each inherited aggregator. The shared value has no
    /// effect on it, because that can rest on jobs that start over after a restart.
    own_contributions: AggregatorCells,
}

impl JobAggregators {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The aggregators that the task graph of the job `job_id` lists as `descriptors`. Those that
    /// the job defines have no contributions.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::check_inheritance`] of `parent`, the aggregators of the job's parent,
    /// rejects `descriptors`.
    #[must_use]
    pub fn create(
        job_id: JobId,
        descriptors: &[AggregatorDescriptor],
        parent: Option<&Self>,
    ) -> Self {
        let num_inherited =
            descriptors.partition_point(|descriptor| descriptor.inherited_from.is_some());
        let (inherited, owned) = descriptors.split_at(num_inherited);
        let mut entries = Vec::with_capacity(descriptors.len());
        for descriptor in inherited {
            entries.push(
                parent
                    .and_then(|parent| parent.find_inherited(descriptor))
                    .expect("an inherited aggregator should exist in the parent job")
                    .clone(),
            );
        }
        if !owned.is_empty() {
            let cells = Arc::new(AggregatorCells::new(owned));
            entries.extend(
                owned
                    .iter()
                    .enumerate()
                    .map(|(slot, descriptor)| AggregatorEntry {
                        owner_id: job_id,
                        operation: descriptor.operation.into(),
                        value_type: descriptor.value_type,
                        cells: cells.clone(),
                        slot,
                    }),
            );
        }
        Self {
            entries,
            own_contributions: AggregatorCells::new(inherited),
        }
    }

    /// Checks that a child of the job can list `descriptors`: every inherited aggregator must be
    /// one of the job's, with the same operation and value type.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`JobSubmissionError::InvalidInheritedAggregator`] if an inherited aggregator is not one
    ///   of the job's, or has another operation or value type.
    pub fn check_inheritance(
        &self,
        descriptors: &[AggregatorDescriptor],
    ) -> Result<(), JobSubmissionError> {
        for (index, descriptor) in descriptors.iter().enumerate() {
            if let Some(inherited_from) = descriptor.inherited_from
                && self.find_inherited(descriptor).is_none()
            {
                return Err(JobSubmissionError::InvalidInheritedAggregator {
                    aggregator: index_to_aggregator_id(index),
                    inherited_from,
                });
            }
        }
        Ok(())
    }

    /// Decodes the outputs of a task that are connected to the aggregators `connected`, which are
    /// the last ones of `task_outputs`.
    ///
    /// # Returns
    ///
    /// The contributions that change anything, in the order of `connected`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`PartialState::decode`]'s errors, as [`ReportRejection::InvalidAggregatorContribution`],
    ///   if a connected output is not a contribution that its aggregator takes.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer outputs than connected aggregators.
    pub fn decode(
        &self,
        connected: &[AggregatorId],
        task_outputs: &[TaskOutput],
    ) -> Result<Vec<Contribution>, ReportRejection> {
        let num_ordinary_outputs = task_outputs
            .len()
            .checked_sub(connected.len())
            .expect("a report should have an output for every connected aggregator");
        let mut contributions = Vec::with_capacity(connected.len());
        for (position, (aggregator, payload)) in connected
            .iter()
            .zip(&task_outputs[num_ordinary_outputs..])
            .enumerate()
        {
            let entry = self.entry(*aggregator);
            let partial = PartialState::decode(entry.operation, entry.value_type, payload)
                .map_err(|source| ReportRejection::InvalidAggregatorContribution {
                    position: num_ordinary_outputs + position,
                    aggregator: *aggregator,
                    source,
                })?;
            if let Some(partial) = partial {
                contributions.push(Contribution {
                    aggregator: *aggregator,
                    partial,
                });
            }
        }
        Ok(contributions)
    }

    /// Reads the states of the job's aggregators `connected`, which must be in ascending order,
    /// from the highest index to the lowest.
    ///
    /// If the state read for an aggregator contains a report's contribution, the states read for
    /// all lower indices contain that report's contributions too.
    ///
    /// # Returns
    ///
    /// The states, in the order of `connected`.
    ///
    /// # Panics
    ///
    /// Panics if `connected` is not in ascending order.
    #[must_use]
    pub fn read(&self, connected: &[AggregatorId]) -> Vec<AggregatorState> {
        assert!(
            connected.is_sorted(),
            "the aggregators to read should be in ascending order"
        );
        let mut states = vec![AggregatorState::new(OperationKind::Sum); connected.len()];
        for (state, aggregator) in states.iter_mut().zip(connected).rev() {
            *state = self.entry(*aggregator).read();
        }
        states
    }

    /// Applies `contributions` to the job's aggregators. They must be in ascending order of their
    /// aggregators, and are applied from the lowest index to the highest.
    ///
    /// # Panics
    ///
    /// Panics if `contributions` is not in ascending order.
    pub fn apply(&self, contributions: &[Contribution]) {
        assert!(
            contributions.is_sorted_by_key(|contribution| contribution.aggregator),
            "contributions should be in ascending order of their aggregators"
        );
        for Contribution {
            aggregator,
            partial,
        } in contributions
        {
            let index = aggregator_id_to_index(*aggregator);
            self.entries[index].apply(partial);
            if index < self.own_contributions.len() {
                self.own_contributions.apply_partial(index, partial);
            }
        }
    }

    /// Combines `contribution`, what a succeeded descendant of the job stored for an aggregator
    /// that the job defines, into that aggregator.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if the job defines no such aggregator, or if it has another
    ///   operation or value type.
    pub fn merge_descendant(&self, contribution: &InheritedAggregatorState) -> Result<(), DbError> {
        let InheritedAggregatorState {
            owner_id,
            slot,
            state,
        } = contribution;
        let entry = self.entries[self.own_contributions.len()..]
            .get(slot_to_index(*slot))
            .filter(|entry| state.matches(entry.full_operation(), entry.value_type))
            .ok_or_else(|| {
                DbError::CorruptedDbState(format!(
                    "a succeeded job below job `{owner_id}` has a stored contribution that \
                     doesn't match aggregator {slot} of those that job `{owner_id}` defines"
                ))
            })?;
        if let Some(partial) = state.partial() {
            entry.apply(partial);
        }
        Ok(())
    }

    /// Applies what the job itself stored once its regular tasks were done: the states of the
    /// aggregators that it defines, and its contributions to those that it inherits.
    ///
    /// `state` must match the aggregators of the job's task graph.
    pub fn restore(&self, state: &JobAggregatorState) {
        let contributions: Vec<Contribution> = state
            .inherited
            .iter()
            .map(|inherited| &inherited.state)
            .chain(&state.owned)
            .enumerate()
            .filter_map(|(index, state)| {
                Some(Contribution {
                    aggregator: index_to_aggregator_id(index),
                    partial: state.partial()?.clone(),
                })
            })
            .collect();
        self.apply(&contributions);
    }

    /// # Returns
    ///
    /// Whether the job has no aggregators.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// # Returns
    ///
    /// Whether the job defines aggregators.
    #[must_use]
    pub const fn has_owned(&self) -> bool {
        self.own_contributions.len() < self.entries.len()
    }

    /// # Returns
    ///
    /// The value of each aggregator that the job defines, in ascending order of the IDs.
    #[must_use]
    pub fn owned_values(&self) -> Vec<(AggregatorId, AggregatorValue)> {
        let num_inherited = self.own_contributions.len();
        self.entries[num_inherited..]
            .iter()
            .enumerate()
            .map(|(slot, entry)| {
                (
                    index_to_aggregator_id(num_inherited + slot),
                    entry.read().value(),
                )
            })
            .collect()
    }

    /// # Returns
    ///
    /// The states of the aggregators that the job defines, and what the job's own tasks contributed
    /// to those that it inherits.
    ///
    /// # Panics
    ///
    /// Panics if a slot doesn't fit in `u32`, which the limit on the aggregators of a task graph
    /// rules out.
    #[must_use]
    pub fn to_job_state(&self) -> JobAggregatorState {
        let (inherited, owned) = self.entries.split_at(self.own_contributions.len());
        JobAggregatorState {
            owned: owned
                .iter()
                .map(|entry| entry.cells.to_stored_state(entry.slot))
                .collect(),
            inherited: inherited
                .iter()
                .enumerate()
                .map(|(index, entry)| InheritedAggregatorState {
                    owner_id: entry.owner_id,
                    slot: u32::try_from(entry.slot)
                        .expect("the slot of an aggregator should fit in `u32`"),
                    state: self.own_contributions.to_stored_state(index),
                })
                .collect(),
        }
    }

    /// # Returns
    ///
    /// The job's aggregator that `descriptor`, an aggregator of a child, refers to, or [`None`] if
    /// it refers to none or to one with another operation or value type.
    fn find_inherited(&self, descriptor: &AggregatorDescriptor) -> Option<&AggregatorEntry> {
        self.entries
            .get(aggregator_id_to_index(descriptor.inherited_from?))
            .filter(|entry| {
                entry.full_operation() == descriptor.operation
                    && entry.value_type == descriptor.value_type
            })
    }

    /// # Returns
    ///
    /// The entry of `aggregator`.
    ///
    /// # Panics
    ///
    /// Panics if the job has no such aggregator.
    fn entry(&self, aggregator: AggregatorId) -> &AggregatorEntry {
        &self.entries[aggregator_id_to_index(aggregator)]
    }
}

/// A value that a task reports to an aggregator.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    aggregator: AggregatorId,
    partial: PartialState,
}

/// An aggregator that the tasks of a job can use.
#[derive(Clone)]
struct AggregatorEntry {
    /// The job that defines the aggregator.
    owner_id: JobId,

    operation: OperationKind,
    value_type: AggregatorValueType,

    /// The aggregators that the owner defines.
    cells: Arc<AggregatorCells>,

    /// The position of the aggregator in `cells`.
    slot: usize,
}

impl AggregatorEntry {
    /// # Returns
    ///
    /// The operation with its parameters.
    fn full_operation(&self) -> AggregatorOperation {
        self.cells.operation(self.slot)
    }

    fn apply(&self, partial: &PartialState) {
        self.cells.apply_partial(self.slot, partial);
    }

    #[inline]
    fn read(&self) -> AggregatorState {
        self.cells.read(self.slot)
    }
}

/// # Returns
///
/// The index of `aggregator` in its task graph.
///
/// # Panics
///
/// Panics if the ID doesn't fit in `usize`.
fn aggregator_id_to_index(aggregator: AggregatorId) -> usize {
    slot_to_index(aggregator.get())
}

/// # Returns
///
/// `slot` as an index.
///
/// # Panics
///
/// Panics if `slot` doesn't fit in `usize`.
fn slot_to_index(slot: u32) -> usize {
    usize::try_from(slot).expect("the position of an aggregator should fit in `usize`")
}

#[cfg(test)]
mod tests {
    use std::cmp;
    use std::num::NonZeroU64;
    use std::num::NonZeroUsize;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::thread::ScopedJoinHandle;
    use std::time::Duration;
    use std::time::Instant;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::SliceRandom;
    use serde::Serialize;
    use spider_core::job::submission::MAX_AGGREGATORS_PER_JOB;
    use spider_core::job::submission::MAX_NTH;
    use spider_core::job::submission::MAX_RANGES_PER_CONTRIBUTION;
    use spider_tdl::r#std::RankedRange;

    use super::*;
    use crate::aggregator::AggregateTotal;
    use crate::aggregator::StoredAggregatorState;

    const ROOT_ID: JobId = JobId::from(1);
    const CHILD_ID: JobId = JobId::from(2);
    const GRANDCHILD_ID: JobId = JobId::from(3);

    /// An aggregator whose state tells how many reports of [`count_missed_reports`] it contains.
    #[derive(Debug, Clone, Copy)]
    enum Counter {
        /// A sum of small integers.
        NarrowSum,

        /// A sum of integers of at least 2^41.
        WideSum,

        FloatSum,
        Average(AggregatorValueType),
        Min(AggregatorValueType),
        Max(AggregatorValueType),

        /// The [`N`](Self::N)th largest value, where each report has a range of so many.
        NthLargest(AggregatorValueType),

        /// The [`N`](Self::N)th smallest value, where each report has a range of so many.
        NthSmallest(AggregatorValueType),
    }

    impl Counter {
        const ALL: [Self; 13] = [
            Self::NarrowSum,
            Self::WideSum,
            Self::FloatSum,
            Self::Average(AggregatorValueType::Int64),
            Self::Average(AggregatorValueType::Float64),
            Self::Min(AggregatorValueType::Int64),
            Self::Min(AggregatorValueType::Float64),
            Self::Max(AggregatorValueType::Int64),
            Self::Max(AggregatorValueType::Float64),
            Self::NthLargest(AggregatorValueType::Int64),
            Self::NthLargest(AggregatorValueType::Float64),
            Self::NthSmallest(AggregatorValueType::Int64),
            Self::NthSmallest(AggregatorValueType::Float64),
        ];
        const N: u32 = 3;
        const WIDE_VALUE: i64 = 1 << 41;

        fn descriptor(self) -> AggregatorDescriptor {
            let (operation, value_type) = match self {
                Self::NarrowSum | Self::WideSum => {
                    (AggregatorOperation::Sum, AggregatorValueType::Int64)
                }
                Self::FloatSum => (AggregatorOperation::Sum, AggregatorValueType::Float64),
                Self::Average(value_type) => (AggregatorOperation::Ave, value_type),
                Self::Min(value_type) => (AggregatorOperation::Min, value_type),
                Self::Max(value_type) => (AggregatorOperation::Max, value_type),
                Self::NthLargest(value_type) => (nth_largest(Self::N.into()), value_type),
                Self::NthSmallest(value_type) => (nth_smallest(Self::N.into()), value_type),
            };
            AggregatorDescriptor {
                operation,
                value_type,
                inherited_from: None,
            }
        }

        /// # Returns
        ///
        /// The contribution of the report `number`, which counts from 1.
        fn contribution(self, number: u32) -> PartialState {
            let value = match self {
                Self::NarrowSum | Self::FloatSum | Self::Average(_) => 1,
                Self::WideSum => Self::WIDE_VALUE,
                Self::Min(_) | Self::NthSmallest(_) => -i64::from(number),
                Self::Max(_) | Self::NthLargest(_) => i64::from(number),
            };
            let payload = match self {
                Self::NthLargest(value_type) | Self::NthSmallest(value_type) => {
                    serialize_ranges(value_type, &[(value, Self::N.into())])
                }
                _ => serialize(&value),
            };
            let AggregatorDescriptor {
                operation,
                value_type,
                ..
            } = self.descriptor();
            PartialState::decode(operation.into(), value_type, &payload)
                .expect("the contribution should decode")
                .expect("the contribution should not be NULL")
        }

        /// # Returns
        ///
        /// The number of reports in `state`, whose contributions are those of the first reports.
        fn count(self, state: &AggregatorState) -> f64 {
            let Some(partial) = state.partial() else {
                return 0.0;
            };
            match (self, state.value()) {
                (Self::Average(_), _) => f64::from(
                    u32::try_from(partial.count()).expect("the number of reports should fit"),
                ),
                (Self::WideSum, _) => match partial.total() {
                    AggregateTotal::Int64(total) => f64::from(
                        u32::try_from(total / i128::from(Self::WIDE_VALUE))
                            .expect("the number of reports should fit"),
                    ),
                    AggregateTotal::Float64(_) => panic!("{state:?} should have an integer"),
                },
                (_, AggregatorValue::Int64(value)) => f64::from(
                    u32::try_from(value.unsigned_abs()).expect("the number of reports should fit"),
                ),
                (_, AggregatorValue::Float64(value)) => value.abs(),
                (_, value) => panic!("{value:?} should be a number"),
            }
        }
    }

    /// What several threads report to an aggregator with ranges of integers.
    struct RangeReports {
        /// The ranges of each report of each thread, as pairs of a bound and a count.
        by_thread: Vec<Vec<Vec<(i64, i64)>>>,

        n: i64,

        /// 1 if larger values rank better, and -1 if smaller ones do.
        direction: i64,
    }

    impl RangeReports {
        /// The numbers of all reports.
        const ALL: [usize; Self::NUM_THREADS] = [400; Self::NUM_THREADS];
        const NUM_THREADS: usize = 6;

        /// Factory function.
        ///
        /// # Returns
        ///
        /// Random reports for `operation`. Later ones have better values, so that the value of the
        /// aggregator keeps changing.
        ///
        /// # Panics
        ///
        /// Panics if `operation` has no ranges.
        fn random(seed: u64, operation: AggregatorOperation) -> Self {
            let (n, direction) = match operation {
                AggregatorOperation::NthLargest { n } => (n, 1),
                AggregatorOperation::NthSmallest { n } => (n, -1),
                _ => panic!("{operation:?} has no ranges"),
            };
            let mut rng = StdRng::seed_from_u64(seed);
            let by_thread = Self::ALL
                .iter()
                .map(|num_reports| {
                    (0..)
                        .take(*num_reports)
                        .map(|base: i64| {
                            (0..rng.random_range(0..5))
                                .map(|_| {
                                    (
                                        direction * (base + rng.random_range(0..200)),
                                        rng.random_range(1..4),
                                    )
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            Self {
                by_thread,
                n: i64::try_from(n.get()).expect("`n` should fit"),
                direction,
            }
        }

        /// # Returns
        ///
        /// The bound after the first `num_reports` reports of each thread, times
        /// [`Self::direction`], or [`None`] if they hold too few values.
        fn bound_of(&self, num_reports: &[usize; Self::NUM_THREADS]) -> Option<i64> {
            let mut ranges: Vec<(i64, i64)> = self
                .by_thread
                .iter()
                .zip(num_reports)
                .flat_map(|(reports, num_reports)| reports[..*num_reports].iter())
                .flatten()
                .map(|(bound, count)| (self.direction * bound, *count))
                .collect();
            ranges.sort_unstable_by_key(|(bound, _)| cmp::Reverse(*bound));
            let mut num_missing = self.n;
            ranges.into_iter().find_map(|(bound, count)| {
                num_missing -= count;
                (num_missing <= 0).then_some(bound)
            })
        }

        /// Checks `reads`, those of one thread in their order. Each has the numbers of reports that
        /// were done before it, the value, and the numbers of reports that had begun after it.
        ///
        /// # Panics
        ///
        /// Panics if a value ranks below an earlier one, or isn't between the bounds of both
        /// numbers of reports, or if the last one isn't the bound of all reports.
        fn check_reads(
            &self,
            reads: &[(
                [usize; Self::NUM_THREADS],
                AggregatorValue,
                [usize; Self::NUM_THREADS],
            )],
            context: &str,
        ) {
            const MAX_NUM_BOUNDS: usize = 500;

            let mut previous = None;
            let stride = (reads.len() / MAX_NUM_BOUNDS).max(1);
            for (index, (done, value, begun)) in reads.iter().enumerate() {
                let value = as_integer(*value).map(|value| self.direction * value);
                assert!(value >= previous, "{value:?} after {previous:?}, {context}");
                previous = value;
                if index % stride == 0 {
                    let (least, greatest) = (self.bound_of(done), self.bound_of(begun));
                    assert!(
                        least <= value && value <= greatest,
                        "{value:?} isn't between {least:?} and {greatest:?}, {context}"
                    );
                }
            }
            assert_eq!(previous, self.bound_of(&Self::ALL), "{context}");
        }
    }

    #[test]
    fn a_descendant_contributes_through_a_job_that_only_lists_the_aggregator() -> anyhow::Result<()>
    {
        let root = JobAggregators::create(
            ROOT_ID,
            &[
                owned(AggregatorOperation::Sum),
                owned(AggregatorOperation::Min),
                owned(AggregatorOperation::Max),
            ],
            None,
        );
        let child = JobAggregators::create(
            CHILD_ID,
            &[
                inherited(AggregatorOperation::Min, 1),
                inherited(AggregatorOperation::Max, 2),
                owned(AggregatorOperation::Sum),
            ],
            Some(&root),
        );
        let grandchild_descriptors = [
            inherited(AggregatorOperation::Max, 1),
            inherited(AggregatorOperation::Sum, 2),
            owned(AggregatorOperation::Min),
        ];
        child.check_inheritance(&grandchild_descriptors)?;
        let grandchild =
            JobAggregators::create(GRANDCHILD_ID, &grandchild_descriptors, Some(&child));

        report(&grandchild, &[(0, Some(7)), (1, Some(8)), (2, Some(9))])?;

        assert_eq!(
            read_values(&root, &[0, 1, 2]),
            [
                AggregatorValue::Null,
                AggregatorValue::Null,
                AggregatorValue::Int64(7)
            ]
        );
        assert_eq!(
            read_values(&child, &[0, 1, 2]),
            [
                AggregatorValue::Null,
                AggregatorValue::Int64(7),
                AggregatorValue::Int64(8)
            ]
        );
        assert_eq!(
            read_values(&grandchild, &[0, 1, 2]),
            [
                AggregatorValue::Int64(7),
                AggregatorValue::Int64(8),
                AggregatorValue::Int64(9)
            ]
        );
        assert_eq!(
            grandchild
                .to_job_state()
                .inherited
                .iter()
                .map(|inherited| (inherited.owner_id, inherited.slot, inherited.state.value()))
                .collect::<Vec<_>>(),
            [
                (ROOT_ID, 2, AggregatorValue::Int64(7)),
                (CHILD_ID, 0, AggregatorValue::Int64(8)),
            ]
        );
        assert!(
            child
                .to_job_state()
                .inherited
                .iter()
                .all(|inherited| inherited.state.partial().is_none()),
            "a job should not store its descendants' contributions as its own"
        );
        Ok(())
    }

    #[test]
    fn siblings_share_the_aggregators_of_their_parent_and_keep_their_own() -> anyhow::Result<()> {
        let parent = JobAggregators::create(ROOT_ID, &[owned(AggregatorOperation::Sum)], None);
        let descriptors = [
            inherited(AggregatorOperation::Sum, 0),
            owned(AggregatorOperation::Sum),
        ];
        let siblings = [CHILD_ID, GRANDCHILD_ID]
            .map(|job_id| JobAggregators::create(job_id, &descriptors, Some(&parent)));

        report(&parent, &[(0, Some(1))])?;
        report(&siblings[0], &[(0, Some(10)), (1, Some(20))])?;
        report(&siblings[1], &[(0, Some(100)), (1, Some(200))])?;

        for (sibling, expected_own_value) in siblings.iter().zip([20, 200]) {
            assert_eq!(
                read_values(sibling, &[0, 1]),
                [
                    AggregatorValue::Int64(111),
                    AggregatorValue::Int64(expected_own_value)
                ]
            );
            assert_eq!(
                sibling.owned_values(),
                [(
                    AggregatorId::new(1),
                    AggregatorValue::Int64(expected_own_value)
                )]
            );
        }
        assert_eq!(
            parent.owned_values(),
            [(AggregatorId::new(0), AggregatorValue::Int64(111))]
        );
        Ok(())
    }

    #[test]
    fn an_inherited_aggregator_must_exist_with_the_same_operation_and_value_type() {
        let parent = JobAggregators::create(
            ROOT_ID,
            &[
                owned(AggregatorOperation::Sum),
                owned(AggregatorOperation::Min),
                owned(nth_largest(3)),
            ],
            None,
        );
        assert!(
            parent
                .check_inheritance(&[inherited(nth_largest(3), 2)])
                .is_ok()
        );
        let valid = inherited(AggregatorOperation::Sum, 0);
        for invalid in [
            inherited(AggregatorOperation::Min, 3),
            inherited(AggregatorOperation::Sum, 1),
            inherited(nth_largest(2), 2),
            inherited(nth_smallest(3), 2),
            AggregatorDescriptor {
                value_type: AggregatorValueType::Float64,
                ..inherited(nth_largest(3), 2)
            },
            AggregatorDescriptor {
                value_type: AggregatorValueType::Float64,
                ..inherited(AggregatorOperation::Min, 1)
            },
        ] {
            let result = parent.check_inheritance(&[valid, invalid]);
            assert!(
                matches!(
                    result,
                    Err(JobSubmissionError::InvalidInheritedAggregator {
                        aggregator,
                        inherited_from,
                    }) if aggregator == AggregatorId::new(1)
                        && Some(inherited_from) == invalid.inherited_from
                ),
                "{invalid:?} gave {result:?}"
            );
        }
        assert!(
            JobAggregators::default()
                .check_inheritance(&[valid])
                .is_err(),
            "a root should not inherit aggregators"
        );
    }

    #[test]
    fn one_bad_contribution_rejects_the_whole_report() {
        let aggregators = JobAggregators::create(
            ROOT_ID,
            &[
                owned(AggregatorOperation::Sum),
                owned(AggregatorOperation::Max),
            ],
            None,
        );
        let task_outputs = [vec![0xc1], serialize(&1), serialize("text")];
        let result = aggregators.decode(&ids(&[0, 1]), &task_outputs);
        assert!(
            matches!(
                result,
                Err(ReportRejection::InvalidAggregatorContribution {
                    position: 2,
                    aggregator,
                    ..
                }) if aggregator == AggregatorId::new(1)
            ),
            "unexpected result {result:?}"
        );
    }

    #[test]
    fn restoring_a_job_state_restores_the_aggregators_that_the_job_contributed_to()
    -> anyhow::Result<()> {
        let root_descriptors = [
            owned(AggregatorOperation::Sum),
            owned(AggregatorOperation::Ave),
        ];
        let child_descriptors = [
            inherited(AggregatorOperation::Ave, 1),
            owned(AggregatorOperation::Sum),
            owned(AggregatorOperation::Min),
        ];
        let create = || {
            let root = JobAggregators::create(ROOT_ID, &root_descriptors, None);
            let child = JobAggregators::create(CHILD_ID, &child_descriptors, Some(&root));
            (root, child)
        };
        let (root, child) = create();
        report(&root, &[(0, Some(3)), (1, Some(4))])?;
        let root_state = root.to_job_state();
        report(&child, &[(0, Some(8)), (1, Some(5)), (2, None)])?;
        let child_state = child.to_job_state();

        let (recovered_root, recovered_child) = create();
        recovered_root.restore(&root_state);
        recovered_child.restore(&child_state);

        assert_eq!(recovered_root.to_job_state(), root.to_job_state());
        assert_eq!(recovered_child.to_job_state(), child_state);
        assert_eq!(
            read_values(&recovered_child, &[0, 1, 2]),
            [
                AggregatorValue::Float64(6.0),
                AggregatorValue::Int64(5),
                AggregatorValue::Null
            ]
        );

        let (recovered_root, _) = create();
        recovered_root.restore(&root_state);
        for inherited in &child_state.inherited {
            assert_eq!(inherited.owner_id, ROOT_ID);
            recovered_root.merge_descendant(inherited)?;
        }
        assert_eq!(recovered_root.to_job_state(), root.to_job_state());
        Ok(())
    }

    #[test]
    fn a_contribution_takes_one_cache_line_for_every_operation() {
        assert_eq!(size_of::<Contribution>(), 64);
    }

    /// The shared value rests on a sibling that starts over after a restart. The contributions that
    /// don't matter while the sibling's exist are needed then.
    #[test]
    fn own_contributions_are_kept_whatever_the_shared_value_is() -> anyhow::Result<()> {
        let create = || {
            let root = JobAggregators::create(ROOT_ID, &[owned(nth_largest(2))], None);
            let children = [CHILD_ID, GRANDCHILD_ID].map(|job_id| {
                JobAggregators::create(job_id, &[inherited(nth_largest(2), 0)], Some(&root))
            });
            (root, children)
        };
        let (root, [running, done]) = create();
        report_ranges(&running, &[(100, 2)])?;
        report_ranges(&done, &[(150, 1), (50, 1)])?;
        report_ranges(&done, &[(40, 7)])?;
        report_ranges(&done, &[(60, 1)])?;
        assert_eq!(read_values(&root, &[0]), [AggregatorValue::Int64(100)]);
        let done_state = done.to_job_state();
        assert_eq!(
            done_state.inherited[0].state.value(),
            AggregatorValue::Int64(60)
        );

        for is_done_recovered_as_job in [true, false] {
            let (root, [running, done]) = create();
            root.restore(&JobAggregatorState {
                owned: vec![StoredAggregatorState::new(nth_largest(2))],
                inherited: Vec::new(),
            });
            if is_done_recovered_as_job {
                done.restore(&done_state);
                assert_eq!(done.to_job_state(), done_state);
            } else {
                root.merge_descendant(&done_state.inherited[0])?;
            }
            assert_eq!(read_values(&running, &[0]), [AggregatorValue::Int64(60)]);
            report_ranges(&running, &[(100, 2)])?;
            assert_eq!(read_values(&root, &[0]), [AggregatorValue::Int64(100)]);
        }
        Ok(())
    }

    /// The same check as that of the model of the design, `ranges_check.py`, but on the real code:
    /// random values of random tasks, both directions and both value types.
    #[test]
    fn a_bound_is_safe_complete_and_independent_of_the_order_and_of_merging() -> anyhow::Result<()>
    {
        const NUM_CASES: u64 = 10_000;

        let mut num_exact = 0;
        let mut num_null = 0;
        for seed in 0..NUM_CASES {
            let mut rng = StdRng::seed_from_u64(seed);
            let spread = [3, 20, 1000][rng.random_range(0..3)];
            let is_exact = if seed % 2 == 0 {
                check_random_reports(seed, AggregatorValueType::Int64, i64::cmp, |rng| match rng
                    .random_range(0..50)
                {
                    0 => i64::MIN,
                    1 => i64::MAX,
                    _ => rng.random_range(-spread..=spread),
                })?
            } else {
                let spread = f64::from(i32::try_from(spread)?);
                check_random_reports(seed, AggregatorValueType::Float64, f64::total_cmp, |rng| {
                    match rng.random_range(0..12) {
                        0 => 0.0,
                        1 => -0.0,
                        2 => f64::INFINITY,
                        3 => f64::NEG_INFINITY,
                        4 => 1e-310,
                        5 => f64::NAN,
                        _ => rng.random_range(-spread..spread),
                    }
                })?
            };
            match is_exact {
                Some(true) => num_exact += 1,
                Some(false) => {}
                None => num_null += 1,
            }
        }
        // The cases must be of all kinds.
        for num_cases in [num_exact, num_null, NUM_CASES - num_exact - num_null] {
            assert!(num_cases > NUM_CASES / 20, "{num_exact} {num_null}");
        }
        Ok(())
    }

    #[test]
    fn a_bound_stays_safe_and_never_falls_with_more_ranges_than_are_held() -> anyhow::Result<()> {
        // Enough aggregators for a limit of 128 ranges each, of which only one is used.
        const NUM_REPORTS: usize = 400;
        const N: u64 = 10_000;

        for (operation, seed) in [(nth_largest(N), 1), (nth_smallest(N), 2)] {
            let descriptors = vec![owned(operation); MAX_AGGREGATORS_PER_JOB];
            let limited = JobAggregators::create(ROOT_ID, &descriptors, None);
            let unlimited = JobAggregators::create(ROOT_ID, &descriptors[..1], None);
            let mut rng = StdRng::seed_from_u64(seed);
            let mut all_values: Vec<i64> = Vec::new();
            let mut previous = None;
            let mut num_weaker = 0;
            let rank = |left: &i64, right: &i64| match operation {
                AggregatorOperation::NthLargest { .. } => right.cmp(left),
                _ => left.cmp(right),
            };
            for _ in 0..NUM_REPORTS {
                let mut values: Vec<i64> = std::iter::repeat_with(|| rng.random_range(0..1 << 40))
                    .take(64)
                    .collect();
                values.sort_unstable_by(rank);
                all_values.extend(&values);
                let ranges: Vec<_> = values.iter().map(|value| (*value, 1)).collect();
                report_ranges(&limited, &ranges)?;
                report_ranges(&unlimited, &ranges)?;

                all_values.sort_unstable_by(rank);
                let nth = all_values.get(usize::try_from(N)? - 1).copied();
                let read = |aggregators| as_integer(read_values(aggregators, &[0])[0]);
                let value = read(&limited);
                assert_eq!(value.is_some(), nth.is_some());
                for (better, worse) in [nth.zip(value), value.zip(previous)].into_iter().flatten() {
                    assert!(rank(&better, &worse).is_le(), "{better} and {worse}");
                }
                if all_values.len() <= 4096 {
                    assert_eq!(read(&unlimited), nth, "every value has a range of its own");
                }
                num_weaker += usize::from(value != nth);
                previous = value;
            }
            assert!(num_weaker > 0, "the limit should have an effect");
        }
        Ok(())
    }

    #[test]
    fn the_largest_job_state_fits_in_one_packet_of_the_database() {
        const MAX_SIZE: usize = 5 * 1024 * 1024;

        let operation = nth_largest(MAX_NTH);
        let num_inherited = MAX_AGGREGATORS_PER_JOB / 2;
        let descriptors = vec![owned(operation); num_inherited];
        let root = JobAggregators::create(ROOT_ID, &descriptors, None);
        let mut child_descriptors: Vec<_> = (0..)
            .take(num_inherited)
            .map(|index| inherited(operation, index))
            .collect();
        child_descriptors.extend(&descriptors);
        let child = JobAggregators::create(CHILD_ID, &child_descriptors, Some(&root));

        // Both numbers have the longest form that so many ranges can have.
        let ranges = vec![(i64::MIN / 2, 1 << 20); MAX_RANGES_PER_CONTRIBUTION];
        let payload = serialize(&ranges);
        let connected: Vec<_> = (0..).take(MAX_AGGREGATORS_PER_JOB).collect();
        let contributions = child
            .decode(&ids(&connected), &vec![payload; MAX_AGGREGATORS_PER_JOB])
            .expect("the report should be accepted");
        let mut max_size = 0;
        for _ in 0..10 {
            child.apply(&contributions);
            max_size = max_size.max(child.to_job_state().to_bytes().len());
        }
        assert!(
            (MAX_SIZE / 2..MAX_SIZE).contains(&max_size),
            "the state takes {max_size} bytes"
        );
    }

    /// Several threads report ranges to an aggregator, through the job that defines it and through
    /// two children, while others read it. Every value must lie between the bound of the reports
    /// that were done before the read and that of the reports that had begun after it.
    #[test]
    fn concurrent_reports_of_ranges_give_a_bound_that_never_falls_and_is_never_too_good() {
        const NUM_REPORTING_THREADS: usize = RangeReports::NUM_THREADS;
        const NUM_READING_THREADS: usize = 4;

        for (seed, n, value_type) in [
            (1, 1, AggregatorValueType::Int64),
            (2, 50, AggregatorValueType::Int64),
            (3, 50, AggregatorValueType::Float64),
            (4, 3000, AggregatorValueType::Int64),
        ] {
            for operation in [nth_largest(n), nth_smallest(n)] {
                let descriptor = AggregatorDescriptor {
                    value_type,
                    ..owned(operation)
                };
                let child_descriptor = AggregatorDescriptor {
                    inherited_from: Some(AggregatorId::new(0)),
                    ..descriptor
                };
                let root = JobAggregators::create(ROOT_ID, &[descriptor], None);
                let children = [CHILD_ID, GRANDCHILD_ID]
                    .map(|job_id| JobAggregators::create(job_id, &[child_descriptor], Some(&root)));
                let jobs = [&root, &children[0], &children[1]];

                let reports = RangeReports::random(seed, operation);
                // A thread that panics here would keep the reading ones from ending.
                let contributions: Vec<Vec<_>> = reports
                    .by_thread
                    .iter()
                    .map(|reports| {
                        reports
                            .iter()
                            .map(|ranges| {
                                root.decode(&ids(&[0]), &[serialize_ranges(value_type, ranges)])
                                    .expect("the report should be accepted")
                            })
                            .collect()
                    })
                    .collect();
                let num_begun = [const { AtomicUsize::new(0) }; NUM_REPORTING_THREADS];
                let num_done = [const { AtomicUsize::new(0) }; NUM_REPORTING_THREADS];
                let load = |counters: &[AtomicUsize; NUM_REPORTING_THREADS]| {
                    [0, 1, 2, 3, 4, 5].map(|thread: usize| counters[thread].load(Ordering::SeqCst))
                };
                let barrier = Barrier::new(NUM_REPORTING_THREADS + NUM_READING_THREADS);
                let reads = std::thread::scope(|scope| {
                    for (thread, contributions) in contributions.iter().enumerate() {
                        let (barrier, num_begun, num_done) = (&barrier, &num_begun, &num_done);
                        let aggregators = jobs[thread % jobs.len()];
                        scope.spawn(move || {
                            barrier.wait();
                            for contributions in contributions {
                                num_begun[thread].fetch_add(1, Ordering::SeqCst);
                                aggregators.apply(contributions);
                                num_done[thread].fetch_add(1, Ordering::SeqCst);
                            }
                        });
                    }
                    let readers: Vec<_> = (0..NUM_READING_THREADS)
                        .map(|_| {
                            scope.spawn(|| {
                                let mut reads = Vec::new();
                                barrier.wait();
                                loop {
                                    let done = load(&num_done);
                                    let value = read_values(&root, &[0])[0];
                                    let begun = load(&num_begun);
                                    reads.push((done, value, begun));
                                    if done == RangeReports::ALL {
                                        return reads;
                                    }
                                }
                            })
                        })
                        .collect();
                    readers
                        .into_iter()
                        .map(|reader| reader.join().expect("a reading thread should not panic"))
                        .collect::<Vec<_>>()
                });

                let context = format!("{operation:?} of {value_type:?}");
                for reads in reads {
                    reports.check_reads(&reads, &context);
                }
                assert_ne!(
                    read_values(&root, &[0]),
                    [AggregatorValue::Null],
                    "{context}: the reports should hold enough values"
                );
            }
        }
    }

    #[test]
    fn a_contribution_seen_at_an_index_is_seen_at_every_lower_index() -> anyhow::Result<()> {
        const NUM_READS: usize = 50_000;

        for (what, aggregators) in ordered_aggregator_pairs() {
            let num_violations = count_order_violations(
                &aggregators,
                |aggregators, connected| {
                    let states = aggregators.read(connected);
                    [states[0], states[1]]
                },
                |num_reads, _| num_reads == NUM_READS,
            )?;
            assert_eq!(num_violations, 0, "{what}");
        }
        Ok(())
    }

    /// Checks that [`count_order_violations`] finds reads in the wrong order.
    #[test]
    fn reading_the_lower_index_first_misses_contributions() -> anyhow::Result<()> {
        const TIMEOUT: Duration = Duration::from_secs(60);

        for (what, aggregators) in ordered_aggregator_pairs() {
            let deadline = Instant::now() + TIMEOUT;
            let num_violations = count_order_violations(
                &aggregators,
                |aggregators, connected| {
                    let lower = aggregators.read(&connected[..1])[0];
                    let upper = aggregators.read(&connected[1..])[0];
                    [lower, upper]
                },
                |_, num_violations| num_violations > 0 || Instant::now() > deadline,
            )?;
            assert!(num_violations > 0, "{what}");
        }
        Ok(())
    }

    #[test]
    fn a_report_seen_in_an_aggregator_is_seen_in_those_below_whatever_their_operations() {
        const NUM_READS: usize = 5_000;

        for lower in Counter::ALL {
            for upper in Counter::ALL {
                for has_two_owners in [false, true] {
                    let num_violations = count_missed_reports(
                        [lower, upper],
                        has_two_owners,
                        |aggregators, connected| {
                            let states = aggregators.read(connected);
                            [states[0], states[1]]
                        },
                        |num_reads, _| num_reads == NUM_READS,
                    );
                    assert_eq!(
                        num_violations, 0,
                        "{lower:?} below {upper:?}, two owners: {has_two_owners}"
                    );
                }
            }
        }
    }

    /// Checks that [`count_missed_reports`] finds reads in the wrong order.
    #[test]
    fn reading_the_lower_index_first_misses_reports_whatever_the_operations() {
        const TIMEOUT: Duration = Duration::from_secs(60);

        for lower in Counter::ALL {
            for upper in Counter::ALL {
                for has_two_owners in [false, true] {
                    let deadline = Instant::now() + TIMEOUT;
                    let num_violations = count_missed_reports(
                        [lower, upper],
                        has_two_owners,
                        |aggregators, connected| {
                            let lower = aggregators.read(&connected[..1])[0];
                            let upper = aggregators.read(&connected[1..])[0];
                            [lower, upper]
                        },
                        |_, num_violations| num_violations > 0 || Instant::now() > deadline,
                    );
                    assert!(
                        num_violations > 0,
                        "{lower:?} below {upper:?}, two owners: {has_two_owners}"
                    );
                }
            }
        }
    }

    #[test]
    fn restoring_a_job_state_keeps_totals_outside_i64() -> anyhow::Result<()> {
        let create = || {
            let root = JobAggregators::create(
                ROOT_ID,
                &[
                    owned(AggregatorOperation::Sum),
                    owned(AggregatorOperation::Ave),
                ],
                None,
            );
            let child = JobAggregators::create(
                CHILD_ID,
                &[
                    inherited(AggregatorOperation::Sum, 0),
                    inherited(AggregatorOperation::Ave, 1),
                    owned(AggregatorOperation::Sum),
                ],
                Some(&root),
            );
            (root, child)
        };
        let (root, child) = create();
        for aggregators in [&root, &child, &child] {
            report(aggregators, &[(0, Some(i64::MAX)), (1, Some(i64::MAX))])?;
        }
        report(&child, &[(2, Some(i64::MIN))])?;
        report(&child, &[(2, Some(-1))])?;
        let child_state = child.to_job_state();

        let (recovered_root, recovered_child) = create();
        report(&recovered_root, &[(0, Some(i64::MAX)), (1, Some(i64::MAX))])?;
        recovered_child.restore(&child_state);
        assert_eq!(recovered_root.to_job_state(), root.to_job_state());
        assert_eq!(recovered_child.to_job_state(), child_state);
        assert_eq!(
            read_values(&recovered_child, &[0, 2]),
            [AggregatorValue::Overflow; 2]
        );

        report(&recovered_child, &[(0, Some(i64::MIN)), (2, Some(1))])?;
        report(&recovered_child, &[(0, Some(i64::MIN))])?;
        assert_eq!(
            read_values(&recovered_child, &[0, 2]),
            [
                AggregatorValue::Int64(i64::MAX - 2),
                AggregatorValue::Int64(i64::MIN)
            ]
        );
        Ok(())
    }

    #[test]
    fn concurrent_reports_are_all_applied_and_never_read_torn() {
        const NUM_THREADS: i64 = 8;
        const NUM_REPORTS_PER_THREAD: i64 = 2_000;
        const NUM_REPORTS: i64 = NUM_THREADS * NUM_REPORTS_PER_THREAD;

        let root = JobAggregators::create(
            ROOT_ID,
            &[
                owned(AggregatorOperation::Sum),
                owned(AggregatorOperation::Ave),
                owned(AggregatorOperation::Min),
                owned(AggregatorOperation::Max),
            ],
            None,
        );
        let child = JobAggregators::create(
            CHILD_ID,
            &[
                inherited(AggregatorOperation::Sum, 0),
                inherited(AggregatorOperation::Ave, 1),
                inherited(AggregatorOperation::Min, 2),
                inherited(AggregatorOperation::Max, 3),
            ],
            Some(&root),
        );

        std::thread::scope(|scope| {
            for thread_index in 0..NUM_THREADS {
                let aggregators = if thread_index % 2 == 0 { &root } else { &child };
                scope.spawn(move || {
                    for report_index in 0..NUM_REPORTS_PER_THREAD {
                        let value = thread_index * NUM_REPORTS_PER_THREAD + report_index;
                        report(
                            aggregators,
                            &[
                                (0, Some(value)),
                                (1, Some(42)),
                                (2, Some(value)),
                                (3, Some(value)),
                            ],
                        )
                        .expect("the report should be accepted");
                        assert_eq!(
                            read_values(aggregators, &[1]),
                            [AggregatorValue::Float64(42.0)],
                            "an average of equal values should never be read torn"
                        );
                    }
                });
            }
        });

        assert_eq!(
            read_values(&root, &[0, 1, 2, 3]),
            [
                AggregatorValue::Int64(NUM_REPORTS * (NUM_REPORTS - 1) / 2),
                AggregatorValue::Float64(42.0),
                AggregatorValue::Int64(0),
                AggregatorValue::Int64(NUM_REPORTS - 1),
            ]
        );
    }

    /// Reports to two aggregators, described by `counters`, from one thread, while several threads
    /// read both with `read`. Each reading thread stops once `is_done` returns true for its numbers
    /// of reads and violations.
    ///
    /// # Returns
    ///
    /// The number of reads whose second state contains a report that the first one doesn't.
    ///
    /// # Panics
    ///
    /// Panics if a thread panics.
    fn count_missed_reports(
        counters: [Counter; 2],
        has_two_owners: bool,
        read: impl Fn(&JobAggregators, &[AggregatorId]) -> [AggregatorState; 2] + Sync,
        is_done: impl Fn(usize, usize) -> bool + Sync,
    ) -> usize {
        const NUM_READING_THREADS: usize = 2;

        let connected = ids(&[0, 1]);
        let descriptors = counters.map(Counter::descriptor);
        let aggregators = if has_two_owners {
            let inherited = AggregatorDescriptor {
                inherited_from: Some(AggregatorId::new(0)),
                ..descriptors[0]
            };
            JobAggregators::create(
                CHILD_ID,
                &[inherited, descriptors[1]],
                Some(&JobAggregators::create(ROOT_ID, &descriptors[..1], None)),
            )
        } else {
            JobAggregators::create(ROOT_ID, &descriptors, None)
        };
        let barrier = Barrier::new(NUM_READING_THREADS + 1);
        let is_stopped = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                for number in 1.. {
                    if is_stopped.load(Ordering::Relaxed) {
                        break;
                    }
                    aggregators.apply(&[0, 1].map(|index| -> Contribution {
                        Contribution {
                            aggregator: connected[index],
                            partial: counters[index].contribution(number),
                        }
                    }));
                }
            });
            let readers: Vec<_> = (0..NUM_READING_THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut num_reads = 0;
                        let mut num_violations = 0;
                        barrier.wait();
                        while !is_done(num_reads, num_violations) {
                            let [lower, upper] = read(&aggregators, &connected);
                            num_reads += 1;
                            if counters[0].count(&lower) < counters[1].count(&upper) {
                                num_violations += 1;
                            }
                        }
                        num_violations
                    })
                })
                .collect();
            let results: Vec<_> = readers.into_iter().map(ScopedJoinHandle::join).collect();
            is_stopped.store(true, Ordering::Relaxed);
            results
                .into_iter()
                .map(|result| result.expect("a reading thread should not panic"))
                .sum()
        })
    }

    /// # Returns
    ///
    /// The aggregators of two unrelated jobs, each with two SUMs at the indices 0 and 1, and a
    /// description:
    ///
    /// * One job defines both.
    /// * The other inherits the first one and defines the second one.
    fn ordered_aggregator_pairs() -> [(&'static str, JobAggregators); 2] {
        let sum = owned(AggregatorOperation::Sum);
        [
            (
                "aggregators of one owner",
                JobAggregators::create(ROOT_ID, &[sum, sum], None),
            ),
            (
                "aggregators of two owners",
                JobAggregators::create(
                    CHILD_ID,
                    &[inherited(AggregatorOperation::Sum, 0), sum],
                    Some(&JobAggregators::create(ROOT_ID, &[sum], None)),
                ),
            ),
        ]
    }

    /// Reports `(1, 3)` to the aggregators 0 and 1 of `aggregators`, which must be SUMs, from
    /// several threads, while several threads read them with `read`. Each reading thread stops once
    /// `is_done` returns true for its numbers of reads and violations.
    ///
    /// # Returns
    ///
    /// The number of reads whose second value contains a report that the first one doesn't, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::decode`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if a thread panics.
    fn count_order_violations(
        aggregators: &JobAggregators,
        read: impl Fn(&JobAggregators, &[AggregatorId]) -> [AggregatorState; 2] + Sync,
        is_done: impl Fn(usize, usize) -> bool + Sync,
    ) -> anyhow::Result<usize> {
        const NUM_REPORTING_THREADS: usize = 4;
        const NUM_READING_THREADS: usize = 4;

        let connected = ids(&[0, 1]);
        let contributions = aggregators.decode(&connected, &[serialize(&1), serialize(&3)])?;
        let is_stopped = AtomicBool::new(false);
        let as_integer = |state: AggregatorState| match state.value() {
            AggregatorValue::Null => 0,
            AggregatorValue::Int64(value) => value,
            value => panic!("{value:?} should be an integer"),
        };
        Ok(std::thread::scope(|scope| {
            for _ in 0..NUM_REPORTING_THREADS {
                scope.spawn(|| {
                    while !is_stopped.load(Ordering::Relaxed) {
                        aggregators.apply(&contributions);
                    }
                });
            }
            let readers: Vec<_> = (0..NUM_READING_THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut num_reads = 0;
                        let mut num_violations = 0;
                        while !is_done(num_reads, num_violations) {
                            let [first, second] = read(aggregators, &connected).map(as_integer);
                            num_reads += 1;
                            if 3 * first < second {
                                num_violations += 1;
                            }
                        }
                        num_violations
                    })
                })
                .collect();
            let results: Vec<_> = readers.into_iter().map(ScopedJoinHandle::join).collect();
            is_stopped.store(true, Ordering::Relaxed);
            results
                .into_iter()
                .map(|result| result.expect("a reading thread should not panic"))
                .sum()
        }))
    }

    /// Reports random values of random tasks, made by `draw`, to an aggregator of a random `n` and
    /// direction, in all ways of [`final_values_of`], and checks the final value against the sorted
    /// values. `compare` must be the order of the values.
    ///
    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the values.
    ///
    /// # Returns
    ///
    /// Whether the final value is the exact `n`th value, or [`None`] if there are fewer values, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`final_values_of`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if a check doesn't hold.
    fn check_random_reports<ValueType: Copy + Serialize>(
        seed: u64,
        value_type: AggregatorValueType,
        compare: impl Fn(&ValueType, &ValueType) -> cmp::Ordering,
        mut draw: impl FnMut(&mut StdRng) -> ValueType,
    ) -> anyhow::Result<Option<bool>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let n: usize = rng.random_range(1..=30);
        let is_largest: bool = rng.random();
        let raw_n = u64::try_from(n).expect("`n` should fit");
        let descriptor = AggregatorDescriptor {
            value_type,
            ..owned(if is_largest {
                nth_largest(raw_n)
            } else {
                nth_smallest(raw_n)
            })
        };
        let rank = |left: &ValueType, right: &ValueType| {
            if is_largest {
                compare(right, left)
            } else {
                compare(left, right)
            }
        };
        let num_ranges = NonZeroUsize::new([1, 2, 4, 64][rng.random_range(0..4)])
            .expect("the number of ranges should not be 0");
        let mut all_values: Vec<ValueType> = Vec::new();
        let mut reports: Vec<TaskOutput> = Vec::new();
        for _ in 0..rng.random_range(0..12) {
            let num_values = rng.random_range(0..25);
            let mut values: Vec<ValueType> = std::iter::repeat_with(|| draw(&mut rng))
                .take(num_values)
                .collect();
            all_values.extend(&values);
            values.sort_by(rank);
            values.truncate(n);
            let mut ranges = RankedRange::split_sorted(&values, num_ranges);
            assert!(ranges.len() <= num_ranges.get());
            ranges.shuffle(&mut rng);
            reports.push(serialize(&Some(ranges)));
        }
        all_values.sort_by(rank);
        let nth = all_values
            .get(n - 1)
            .map(|value| key_of(value_type, is_largest, &serialize(value)));

        let final_keys: Vec<_> = final_values_of(&mut rng, descriptor, reports)?
            .into_iter()
            .map(|value| {
                let value = match value {
                    AggregatorValue::Null => return None,
                    AggregatorValue::Int64(value) => serialize(&value),
                    AggregatorValue::Float64(value) => serialize(&value),
                    AggregatorValue::Overflow => panic!("a bound should not overflow"),
                };
                Some(key_of(value_type, is_largest, &value))
            })
            .collect();
        assert!(
            final_keys.iter().all(|key| *key == final_keys[0]),
            "seed {seed}: the bound depends on the order: {final_keys:?}"
        );
        let (Some(key), Some(nth)) = (final_keys[0], nth) else {
            assert_eq!(final_keys[0], nth, "seed {seed}: only one of them exists");
            return Ok(None);
        };
        assert!(key <= nth, "seed {seed}: the bound is too good");
        if num_ranges.get() >= n {
            assert_eq!(key, nth, "seed {seed}: one value per range should be exact");
        }
        Ok(Some(key == nth))
    }

    /// Reports `reports` to an aggregator of `descriptor` in several ways. Checks after each report
    /// that the value is the one that the stored state has.
    ///
    /// # Returns
    ///
    /// The final values on success, each of which should be the same:
    ///
    /// * That of a job after the reports in a random order, two times.
    /// * That of a job after the reports to three children.
    /// * That of the same job after a restart, from the stored states of its children.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::decode`]'s errors.
    /// * [`JobAggregators::merge_descendant`]'s errors.
    /// * [`JobAggregatorState::from_bytes`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the check doesn't hold.
    fn final_values_of(
        rng: &mut StdRng,
        descriptor: AggregatorDescriptor,
        mut reports: Vec<TaskOutput>,
    ) -> anyhow::Result<Vec<AggregatorValue>> {
        const NUM_CHILDREN: usize = 3;

        let connected = ids(&[0]);
        let apply = |aggregators: &JobAggregators, report: &TaskOutput| -> anyhow::Result<()> {
            aggregators.apply(&aggregators.decode(&connected, std::slice::from_ref(report))?);
            Ok(())
        };
        let read = |aggregators: &JobAggregators| aggregators.read(&connected)[0].value();

        let mut final_values = Vec::new();
        for _ in 0..2 {
            reports.shuffle(rng);
            let aggregators = JobAggregators::create(ROOT_ID, &[descriptor], None);
            for report in &reports {
                apply(&aggregators, report)?;
                // The debug form is the same for equal values, also for NaN.
                assert_eq!(
                    format!("{:?}", aggregators.to_job_state().owned[0].value()),
                    format!("{:?}", read(&aggregators)),
                );
            }
            final_values.push(read(&aggregators));
        }

        let root = JobAggregators::create(ROOT_ID, &[descriptor], None);
        let recovered_root = JobAggregators::create(ROOT_ID, &[descriptor], None);
        let child_descriptor = AggregatorDescriptor {
            inherited_from: Some(AggregatorId::new(0)),
            ..descriptor
        };
        let children: Vec<_> = (0..NUM_CHILDREN)
            .map(|_| JobAggregators::create(CHILD_ID, &[child_descriptor], Some(&root)))
            .collect();
        for report in &reports {
            apply(&children[rng.random_range(0..NUM_CHILDREN)], report)?;
        }
        final_values.push(read(&root));
        for child in &children {
            let state = JobAggregatorState::from_bytes(&child.to_job_state().to_bytes())?;
            recovered_root.merge_descendant(&state.inherited[0])?;
        }
        final_values.push(read(&recovered_root));
        Ok(final_values)
    }

    /// # Returns
    ///
    /// A number that is larger for values that rank better, for the serialized `value`.
    ///
    /// # Panics
    ///
    /// Panics if `value` isn't of `value_type`.
    fn key_of(value_type: AggregatorValueType, is_largest: bool, value: &[u8]) -> i64 {
        let key = match value_type {
            AggregatorValueType::Int64 => {
                rmp_serde::from_slice(value).expect("the value should be an integer")
            }
            AggregatorValueType::Float64 => {
                let value: f64 = rmp_serde::from_slice(value).expect("the value should be a float");
                let bits = value.to_bits().cast_signed();
                if bits < 0 { bits ^ i64::MAX } else { bits }
            }
        };
        if is_largest { key } else { !key }
    }

    /// # Returns
    ///
    /// `value`, or [`None`] if it is NULL.
    ///
    /// # Panics
    ///
    /// Panics if `value` is neither NULL nor an integer, also as a float.
    fn as_integer(value: AggregatorValue) -> Option<i64> {
        match value {
            AggregatorValue::Null => None,
            AggregatorValue::Int64(value) => Some(value),
            AggregatorValue::Float64(value) => Some(
                format!("{value}")
                    .parse()
                    .expect("the float should be an integer"),
            ),
            AggregatorValue::Overflow => panic!("the value should not be an overflow"),
        }
    }

    /// Reports `ranges`, pairs of a bound and a count, to the only aggregator of `aggregators`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::decode`]'s errors.
    fn report_ranges(
        aggregators: &JobAggregators,
        ranges: &[(i64, i64)],
    ) -> Result<(), ReportRejection> {
        aggregators.apply(&aggregators.decode(&ids(&[0]), &[serialize(ranges)])?);
        Ok(())
    }

    /// # Returns
    ///
    /// The report of `ranges`, pairs of a bound and a count, to an aggregator of `value_type`.
    ///
    /// # Panics
    ///
    /// Panics if `value_type` is [`AggregatorValueType::Float64`] and a bound doesn't fit in
    /// [`i32`].
    fn serialize_ranges(value_type: AggregatorValueType, ranges: &[(i64, i64)]) -> TaskOutput {
        match value_type {
            AggregatorValueType::Int64 => serialize(ranges),
            AggregatorValueType::Float64 => {
                let ranges: Vec<(f64, i64)> = ranges
                    .iter()
                    .map(|(bound, count)| {
                        let bound = i32::try_from(*bound).expect("the bound should fit in `i32`");
                        (f64::from(bound), *count)
                    })
                    .collect();
                serialize(&ranges)
            }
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
    /// The descriptor of an integer aggregator that its job defines.
    const fn owned(operation: AggregatorOperation) -> AggregatorDescriptor {
        AggregatorDescriptor {
            operation,
            value_type: AggregatorValueType::Int64,
            inherited_from: None,
        }
    }

    /// # Returns
    ///
    /// The descriptor of an integer aggregator inherited from the parent's aggregator
    /// `inherited_from`.
    const fn inherited(
        operation: AggregatorOperation,
        inherited_from: u32,
    ) -> AggregatorDescriptor {
        AggregatorDescriptor {
            inherited_from: Some(AggregatorId::new(inherited_from)),
            ..owned(operation)
        }
    }

    /// # Returns
    ///
    /// The aggregator IDs of `raw_ids`.
    fn ids(raw_ids: &[u32]) -> Vec<AggregatorId> {
        raw_ids.iter().copied().map(AggregatorId::new).collect()
    }

    /// Reports the integers `values`, each with the index of its aggregator, to `aggregators`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::decode`]'s errors.
    fn report(
        aggregators: &JobAggregators,
        values: &[(u32, Option<i64>)],
    ) -> Result<(), ReportRejection> {
        let connected: Vec<AggregatorId> = values
            .iter()
            .map(|(id, _)| AggregatorId::new(*id))
            .collect();
        let task_outputs: Vec<TaskOutput> =
            values.iter().map(|(_, value)| serialize(value)).collect();
        aggregators.apply(&aggregators.decode(&connected, &task_outputs)?);
        Ok(())
    }

    /// # Returns
    ///
    /// The values of the aggregators `raw_ids` of `aggregators`.
    fn read_values(aggregators: &JobAggregators, raw_ids: &[u32]) -> Vec<AggregatorValue> {
        aggregators
            .read(&ids(raw_ids))
            .iter()
            .map(AggregatorState::value)
            .collect()
    }

    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the value.
    ///
    /// # Returns
    ///
    /// The msgpack serialization of `value`.
    ///
    /// # Panics
    ///
    /// Panics if the serialization fails.
    fn serialize<ValueType: Serialize + ?Sized>(value: &ValueType) -> TaskOutput {
        rmp_serde::to_vec(value).expect("the value should serialize")
    }
}
