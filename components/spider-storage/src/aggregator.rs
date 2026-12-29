//! The states of aggregators, and the rules that combine the contributions of tasks into them.

use std::fmt;
use std::marker::PhantomData;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::de;
use serde::de::DeserializeOwned;
use serde::de::SeqAccess;
use serde::de::Visitor;
use spider_core::job::submission::MAX_RANGES_PER_CONTRIBUTION;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::MapResult;
use spider_core::types::id::JobId;
use spider_core::types::io::TaskInputsSerializer;
use spider_utils::wire::WireError;

/// Combined contributions to an aggregator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PartialAggregate {
    total: AggregateTotal,

    /// The number of combined values for an average, and 1 for the operations that don't need it.
    count: u64,
}

impl PartialAggregate {
    /// Decodes `payload`, a msgpack value that a task reports to an aggregator of `value_type`.
    ///
    /// The bytes after the value are ignored.
    ///
    /// # Returns
    ///
    /// The contribution on success, or [`None`] if the value is nil.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`rmp_serde::from_slice`]'s errors, if the value is neither nil nor:
    ///   * For [`AggregatorValueType::Int64`], an integer in the range of [`i64`].
    ///   * For [`AggregatorValueType::Float64`], a number.
    pub fn decode(
        value_type: AggregatorValueType,
        payload: &[u8],
    ) -> Result<Option<Self>, rmp_serde::decode::Error> {
        let total = match value_type {
            AggregatorValueType::Int64 => rmp_serde::from_slice::<Option<i64>>(payload)?
                .map(|value| AggregateTotal::Int64(value.into())),
            AggregatorValueType::Float64 => rmp_serde::from_slice::<Option<f64>>(payload)?
                .map(|value| AggregateTotal::Float64(canonicalize_nan(value))),
        };
        Ok(total.map(|total| Self { total, count: 1 }))
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The contribution of a task that updates an aggregator with `value`, or [`None`] if the value
    /// is NULL.
    pub(crate) fn from_update(value: AggregatorUpdateValue) -> Option<Self> {
        let total = match value {
            AggregatorUpdateValue::Null => return None,
            AggregatorUpdateValue::Int64(value) => AggregateTotal::Int64(value.into()),
            AggregatorUpdateValue::Float64(value) => {
                AggregateTotal::Float64(canonicalize_nan(value))
            }
        };
        Some(Self { total, count: 1 })
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The combination of `count` values with `total`. `count` must be 1 unless `total` belongs to
    /// an average.
    pub(crate) const fn new(total: AggregateTotal, count: u64) -> Self {
        Self { total, count }
    }

    pub(crate) const fn total(&self) -> AggregateTotal {
        self.total
    }

    pub(crate) const fn count(&self) -> u64 {
        self.count
    }

    /// # Returns
    ///
    /// The average of the combined values, whose total must be their sum, or [`None`] if there are
    /// [`MAX_INT64_AVERAGE_COUNT`] or more integers.
    #[expect(
        clippy::cast_precision_loss,
        reason = "an average is reported as a double"
    )]
    fn average(&self) -> Option<f64> {
        let total = match self.total {
            AggregateTotal::Int64(_) if self.count >= MAX_INT64_AVERAGE_COUNT => return None,
            AggregateTotal::Int64(total) => total as f64,
            AggregateTotal::Float64(total) => total,
        };
        Some(total / self.count as f64)
    }
}

/// The state of an aggregator, as far as its value depends on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AggregatorState {
    operation: OperationKind,

    /// The combined contributions, or [`None`] if there are none. For an operation with ranges, it
    /// is the bound, or [`None`] if there is none yet.
    partial: Option<PartialAggregate>,
}

impl AggregatorState {
    /// # Returns
    ///
    /// The value of the aggregator.
    #[must_use]
    pub fn value(&self) -> AggregatorValue {
        match (self.operation, &self.partial) {
            (_, None) => AggregatorValue::Null,
            (OperationKind::Ave, Some(partial)) => partial
                .average()
                .map_or(AggregatorValue::Overflow, AggregatorValue::Float64),
            (_, Some(partial)) => match partial.total {
                AggregateTotal::Int64(total) => {
                    i64::try_from(total).map_or(AggregatorValue::Overflow, AggregatorValue::Int64)
                }
                AggregateTotal::Float64(total) => AggregatorValue::Float64(total),
            },
        }
    }

    /// Appends the value of the aggregator to `serializer` as a task input: nil if it has no value,
    /// the nearest [`i64`] for a sum of integers outside the range of [`i64`], and NaN for an
    /// average of [`MAX_INT64_AVERAGE_COUNT`] or more integers.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskInputsSerializer::append_serialize`]'s errors.
    pub fn append_as_task_input(
        &self,
        serializer: &mut TaskInputsSerializer,
    ) -> Result<(), WireError> {
        match (self.operation, &self.partial) {
            (_, None) => serializer.append_serialize(&None::<i64>),
            (OperationKind::Ave, Some(partial)) => {
                serializer.append_serialize(&partial.average().unwrap_or(f64::NAN))
            }
            (_, Some(partial)) => match partial.total {
                AggregateTotal::Int64(total) => {
                    serializer.append_serialize(&i64::try_from(total).unwrap_or(if total < 0 {
                        i64::MIN
                    } else {
                        i64::MAX
                    }))
                }
                AggregateTotal::Float64(total) => serializer.append_serialize(&total),
            },
        }
    }

    /// # Returns
    ///
    /// The combined contributions, or [`None`] if there are none. For an operation with ranges, it
    /// is the bound, or [`None`] if there is none yet.
    #[must_use]
    pub const fn partial(&self) -> Option<&PartialAggregate> {
        self.partial.as_ref()
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The state of an aggregator of `operation` without contributions.
    pub(crate) const fn new(operation: OperationKind) -> Self {
        Self {
            operation,
            partial: None,
        }
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The state of an aggregator of `operation` whose combined contributions are `partial`, or
    /// that has none.
    pub(crate) const fn from_partial(
        operation: OperationKind,
        partial: Option<PartialAggregate>,
    ) -> Self {
        Self { operation, partial }
    }
}

/// `count` values that all rank at the bound `key` or better. Ranges are ordered by their keys, and
/// a larger key always ranks better (see [`OperationKind::rank_key`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KeyRange {
    pub(crate) key: i64,
    pub(crate) count: u64,
}

/// Ranges of values of one type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankedRanges {
    value_type: AggregatorValueType,
    ranges: Vec<KeyRange>,
}

impl RankedRanges {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// `ranges`, whose keys are those of values of `value_type`.
    pub(crate) const fn new(value_type: AggregatorValueType, ranges: Vec<KeyRange>) -> Self {
        Self { value_type, ranges }
    }

    pub(crate) fn as_slice(&self) -> &[KeyRange] {
        &self.ranges
    }

    /// Decodes `payload`, a msgpack value that a task reports to an aggregator of `operation` and
    /// `value_type`.
    ///
    /// The bytes after the value are ignored.
    ///
    /// # Returns
    ///
    /// The ranges on success, or [`None`] if the value is nil or an empty list.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`decode_ranges`]'s errors.
    fn decode(
        operation: OperationKind,
        value_type: AggregatorValueType,
        payload: &[u8],
    ) -> Result<Option<Self>, rmp_serde::decode::Error> {
        let ranges = match value_type {
            AggregatorValueType::Int64 => {
                decode_ranges(payload, |bound| -> i64 { operation.rank_key(bound) })?
            }
            AggregatorValueType::Float64 => decode_ranges(payload, |bound: FloatBound| -> i64 {
                operation.rank_key(float_to_key(canonicalize_nan(bound.value)))
            })?,
        };
        Ok((!ranges.is_empty()).then_some(Self { value_type, ranges }))
    }

    /// # Returns
    ///
    /// The best key so that the ranges with that key or a better one hold `n` values, or [`None`]
    /// if all ranges together hold fewer. The ranges must be in descending order.
    fn nth_key(&self, n: u64) -> Option<i64> {
        let mut num_missing = n;
        for range in &self.ranges {
            if range.count >= num_missing {
                return Some(range.key);
            }
            num_missing -= range.count;
        }
        None
    }
}

/// What one task contributes to an aggregator, or several contributions combined.
#[derive(Debug, Clone, PartialEq)]
pub enum PartialState {
    Aggregate(PartialAggregate),

    /// Ranges for [`AggregatorOperation::NthLargest`] and [`AggregatorOperation::NthSmallest`].
    Ranges(RankedRanges),
}

impl PartialState {
    /// Decodes `payload`, a msgpack value that a task reports to an aggregator of `operation` and
    /// `value_type`.
    ///
    /// # Returns
    ///
    /// The contribution on success, or [`None`] if it changes nothing.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`RankedRanges::decode`]'s errors, for an operation with ranges.
    /// * [`PartialAggregate::decode`]'s errors, for all other operations.
    pub(crate) fn decode(
        operation: OperationKind,
        value_type: AggregatorValueType,
        payload: &[u8],
    ) -> Result<Option<Self>, rmp_serde::decode::Error> {
        Ok(if operation.has_ranges() {
            RankedRanges::decode(operation, value_type, payload)?.map(Self::Ranges)
        } else {
            PartialAggregate::decode(value_type, payload)?.map(Self::Aggregate)
        })
    }
}

/// The state of an aggregator, as it is stored: with everything that later contributions can be
/// combined with.
///
/// It is serialized as a pair of the operation and the combined contributions, whose type follows
/// from the operation.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredAggregatorState {
    operation: AggregatorOperation,

    /// The combined contributions, or [`None`] if there are none. Ranges are in descending order.
    partial: Option<PartialState>,
}

impl StoredAggregatorState {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The state of an aggregator of `operation` without contributions.
    #[must_use]
    pub const fn new(operation: AggregatorOperation) -> Self {
        Self {
            operation,
            partial: None,
        }
    }

    /// # Returns
    ///
    /// The value of the aggregator.
    #[must_use]
    pub fn value(&self) -> AggregatorValue {
        let operation = OperationKind::from(self.operation);
        let partial = match (&self.partial, self.operation) {
            (Some(PartialState::Aggregate(partial)), _) => Some(*partial),
            (
                Some(PartialState::Ranges(ranges)),
                AggregatorOperation::NthLargest { n } | AggregatorOperation::NthSmallest { n },
            ) => ranges.nth_key(n.get()).map(|key| {
                PartialAggregate::new(operation.key_to_total(ranges.value_type, key), 1)
            }),
            _ => None,
        };
        AggregatorState::from_partial(operation, partial).value()
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The state of an aggregator of `operation` whose combined contributions are `partial`, or
    /// that has none.
    pub(crate) const fn from_partial(
        operation: AggregatorOperation,
        partial: Option<PartialState>,
    ) -> Self {
        Self { operation, partial }
    }

    /// # Returns
    ///
    /// The combined contributions, or [`None`] if there are none.
    pub(crate) const fn partial(&self) -> Option<&PartialState> {
        self.partial.as_ref()
    }

    /// # Returns
    ///
    /// Whether the state is one of an aggregator of `operation` and `value_type`.
    #[must_use]
    pub(crate) fn matches(
        &self,
        operation: AggregatorOperation,
        value_type: AggregatorValueType,
    ) -> bool {
        let is_partial_matching = match &self.partial {
            None => true,
            Some(PartialState::Aggregate(partial)) => match partial.total {
                _ if matches!(operation, AggregatorOperation::MapSum { .. }) => false,
                AggregateTotal::Int64(total) => {
                    value_type == AggregatorValueType::Int64
                        && (matches!(
                            operation,
                            AggregatorOperation::Sum | AggregatorOperation::Ave
                        ) || i64::try_from(total).is_ok())
                }
                AggregateTotal::Float64(_) => value_type == AggregatorValueType::Float64,
            },
            Some(PartialState::Ranges(ranges)) => ranges.value_type == value_type,
        };
        self.operation == operation && is_partial_matching
    }
}

impl Serialize for StoredAggregatorState {
    fn serialize<SerializerType: Serializer>(
        &self,
        serializer: SerializerType,
    ) -> Result<SerializerType::Ok, SerializerType::Error> {
        match &self.partial {
            None => (self.operation, None::<PartialAggregate>).serialize(serializer),
            Some(PartialState::Aggregate(partial)) => {
                (self.operation, partial).serialize(serializer)
            }
            Some(PartialState::Ranges(ranges)) => (self.operation, ranges).serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for StoredAggregatorState {
    fn deserialize<DeserializerType: Deserializer<'de>>(
        deserializer: DeserializerType,
    ) -> Result<Self, DeserializerType::Error> {
        struct StateVisitor;

        impl<'de> Visitor<'de> for StateVisitor {
            type Value = StoredAggregatorState;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("an operation and the combined contributions")
            }

            fn visit_seq<SeqAccessType: SeqAccess<'de>>(
                self,
                mut seq: SeqAccessType,
            ) -> Result<Self::Value, SeqAccessType::Error> {
                let operation: AggregatorOperation = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let partial = if OperationKind::from(operation).has_ranges() {
                    seq.next_element::<Option<RankedRanges>>()?
                        .map(|ranges| ranges.map(PartialState::Ranges))
                } else {
                    seq.next_element::<Option<PartialAggregate>>()?
                        .map(|partial| partial.map(PartialState::Aggregate))
                }
                .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                Ok(StoredAggregatorState { operation, partial })
            }
        }

        deserializer.deserialize_tuple(2, StateVisitor)
    }
}

/// The aggregator states that a job stores once its regular tasks are done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobAggregatorState {
    /// The ID of the first aggregator that the job defines, which is the number of aggregators
    /// that its ancestors define.
    pub first_aggregator_id: AggregatorId,

    /// The states of the aggregators that the job defines, by slot.
    pub owned: Vec<StoredAggregatorState>,

    /// What the job's own regular tasks contributed to the aggregators of its ancestors. Those
    /// without a contribution are left out.
    pub contributions: Vec<StoredContribution>,
}

impl JobAggregatorState {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The state that [`Self::to_bytes`] serialized into `bytes` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`rmp_serde::from_slice`]'s errors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(bytes)
    }

    /// # Returns
    ///
    /// The serialized state.
    ///
    /// # Panics
    ///
    /// Panics if the serialization fails, which writing to memory rules out.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("aggregator states should serialize")
    }

    /// # Returns
    ///
    /// The value of each aggregator that the job defines, in ascending order of the IDs.
    #[must_use]
    pub fn owned_values(&self) -> Vec<(AggregatorId, AggregatorValue)> {
        (self.first_aggregator_id.get()..)
            .map(AggregatorId::new)
            .zip(self.owned.iter().map(StoredAggregatorState::value))
            .collect()
    }

    /// # Returns
    ///
    /// The position of `aggregator` among those that the job defines, and what the job leaves
    /// behind for it, or [`None`] if the job defines no aggregator of maps with this ID.
    #[must_use]
    pub(crate) fn find_map(&self, aggregator: AggregatorId) -> Option<(u16, MapResult)> {
        let position = aggregator
            .get()
            .checked_sub(self.first_aggregator_id.get())?;
        let position = u16::try_from(position).ok()?;
        match self.owned.get(usize::from(position))?.operation {
            AggregatorOperation::MapSum { result } => Some((position, result)),
            _ => None,
        }
    }

    /// # Returns
    ///
    /// Whether the state is one of a job whose task graph defines `descriptors`.
    #[must_use]
    pub(crate) fn matches(&self, descriptors: &[AggregatorDescriptor]) -> bool {
        self.owned.len() == descriptors.len()
            && self
                .owned
                .iter()
                .zip(descriptors)
                .all(|(state, descriptor)| {
                    state.matches(descriptor.operation, descriptor.value_type)
                })
    }
}

/// What the regular tasks of one job contributed to an aggregator of one of its ancestors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredContribution {
    /// The job that defines the aggregator.
    pub owner_id: JobId,

    /// The position of the aggregator among those that its owner defines.
    pub slot: u32,

    pub state: StoredAggregatorState,
}

/// The number of integers from which on their average is [`AggregatorValue::Overflow`].
pub(crate) const MAX_INT64_AVERAGE_COUNT: u64 = u32::MAX as u64;

/// An [`AggregatorOperation`] without its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OperationKind {
    Sum,
    Ave,
    Min,
    Max,
    NthLargest,
    NthSmallest,

    /// Its maps are added up elsewhere, so its state never has contributions.
    MapSum,
}

impl OperationKind {
    /// # Returns
    ///
    /// Whether tasks contribute ranges of values instead of single values.
    pub(crate) const fn has_ranges(self) -> bool {
        matches!(self, Self::NthLargest | Self::NthSmallest)
    }

    /// # Returns
    ///
    /// The value of `value_type` whose [`Self::rank_key`] is `key`.
    pub(crate) fn key_to_total(self, value_type: AggregatorValueType, key: i64) -> AggregateTotal {
        let key = self.rank_key(key);
        match value_type {
            AggregatorValueType::Int64 => AggregateTotal::Int64(key.into()),
            AggregatorValueType::Float64 => AggregateTotal::Float64(key_to_float(key)),
        }
    }

    /// Converts between `key`, which orders like the values, and a key for which larger always
    /// ranks better. It is its own inverse.
    ///
    /// # Returns
    ///
    /// The converted key, which is `key` itself for all operations but [`Self::NthSmallest`].
    const fn rank_key(self, key: i64) -> i64 {
        if matches!(self, Self::NthSmallest) {
            !key
        } else {
            key
        }
    }
}

impl From<AggregatorOperation> for OperationKind {
    fn from(operation: AggregatorOperation) -> Self {
        match operation {
            AggregatorOperation::Sum => Self::Sum,
            AggregatorOperation::Ave => Self::Ave,
            AggregatorOperation::Min => Self::Min,
            AggregatorOperation::Max => Self::Max,
            AggregatorOperation::NthLargest { .. } => Self::NthLargest,
            AggregatorOperation::NthSmallest { .. } => Self::NthSmallest,
            AggregatorOperation::MapSum { .. } => Self::MapSum,
        }
    }
}

/// The sum, the minimum or the maximum of the values of a [`PartialAggregate`], or the bound of an
/// operation with ranges.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum AggregateTotal {
    Int64(i128),
    Float64(f64),
}

/// # Returns
///
/// The ID of the aggregator at `index` among all those that a job can use.
///
/// # Panics
///
/// Panics if `index` doesn't fit in an [`AggregatorId`], which the limit on the aggregators of a
/// job rules out.
#[must_use]
pub(crate) fn index_to_aggregator_id(index: usize) -> AggregatorId {
    AggregatorId::new(u32::try_from(index).expect("an aggregator index should fit in `u32`"))
}

/// # Returns
///
/// An integer that orders like `value` under [`f64::total_cmp`].
pub(crate) const fn float_to_key(value: f64) -> i64 {
    flip_if_negative(value.to_bits().cast_signed())
}

/// # Returns
///
/// The float whose [`float_to_key`] is `key`.
pub(crate) const fn key_to_float(key: i64) -> f64 {
    f64::from_bits(flip_if_negative(key).cast_unsigned())
}

/// Ranges as a task reports them: a list of at most [`MAX_RANGES_PER_CONTRIBUTION`] pairs of a
/// bound and a count of at least 1.
///
/// # Type Parameters
///
/// * `BoundType` - The type of the bounds.
struct ReportedRanges<BoundType> {
    ranges: Vec<(BoundType, u64)>,
}

impl<'de, BoundType: Deserialize<'de>> Deserialize<'de> for ReportedRanges<BoundType> {
    fn deserialize<DeserializerType: Deserializer<'de>>(
        deserializer: DeserializerType,
    ) -> Result<Self, DeserializerType::Error> {
        struct RangesVisitor<BoundType> {
            bound_type: PhantomData<BoundType>,
        }

        impl<'de, BoundType: Deserialize<'de>> Visitor<'de> for RangesVisitor<BoundType> {
            type Value = ReportedRanges<BoundType>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a list of bounds with their counts")
            }

            fn visit_seq<SeqAccessType: SeqAccess<'de>>(
                self,
                mut seq: SeqAccessType,
            ) -> Result<Self::Value, SeqAccessType::Error> {
                let mut ranges = Vec::with_capacity(
                    seq.size_hint()
                        .unwrap_or(0)
                        .min(MAX_RANGES_PER_CONTRIBUTION),
                );
                while let Some((bound, count)) = seq.next_element::<(BoundType, i64)>()? {
                    if ranges.len() == MAX_RANGES_PER_CONTRIBUTION {
                        return Err(de::Error::custom(format_args!(
                            "a contribution can't have more than {MAX_RANGES_PER_CONTRIBUTION} \
                             ranges"
                        )));
                    }
                    let count = u64::try_from(count)
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| {
                            de::Error::custom(format_args!(
                                "a range must hold at least 1 value, but range {} has the count \
                                 {count}",
                                ranges.len()
                            ))
                        })?;
                    ranges.push((bound, count));
                }
                Ok(ReportedRanges { ranges })
            }
        }

        deserializer.deserialize_seq(RangesVisitor {
            bound_type: PhantomData,
        })
    }
}

/// A bound of floats. It can't be decoded from an integer, whose nearest float can rank above it.
struct FloatBound {
    value: f64,
}

impl<'de> Deserialize<'de> for FloatBound {
    fn deserialize<DeserializerType: Deserializer<'de>>(
        deserializer: DeserializerType,
    ) -> Result<Self, DeserializerType::Error> {
        struct FloatVisitor;

        impl Visitor<'_> for FloatVisitor {
            type Value = FloatBound;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a float")
            }

            fn visit_f64<ErrorType: de::Error>(self, value: f64) -> Result<Self::Value, ErrorType> {
                Ok(FloatBound { value })
            }
        }

        deserializer.deserialize_f64(FloatVisitor)
    }
}

/// Decodes `payload`, a msgpack value that is nil or ranges as a task reports them.
///
/// # Type Parameters
///
/// * `BoundType` - The type of the bounds.
///
/// # Returns
///
/// The ranges, whose keys `to_key` makes from their bounds, on success. There are none if the value
/// is nil.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`rmp_serde::from_slice`]'s errors, if the value is neither nil nor a list of pairs, or if:
///   * There are more than [`MAX_RANGES_PER_CONTRIBUTION`] pairs.
///   * A bound is not a `BoundType`.
///   * A count is not an integer in the range of [`i64`], or is below 1.
fn decode_ranges<BoundType: DeserializeOwned>(
    payload: &[u8],
    to_key: impl Fn(BoundType) -> i64,
) -> Result<Vec<KeyRange>, rmp_serde::decode::Error> {
    let reported = rmp_serde::from_slice::<Option<ReportedRanges<BoundType>>>(payload)?;
    Ok(reported.map_or_else(Vec::new, |reported| -> Vec<KeyRange> {
        reported
            .ranges
            .into_iter()
            .map(|(bound, count)| KeyRange {
                key: to_key(bound),
                count,
            })
            .collect()
    }))
}

/// # Returns
///
/// `value`, or [`f64::NAN`] if it is any NaN.
const fn canonicalize_nan(value: f64) -> f64 {
    if value.is_nan() { f64::NAN } else { value }
}

/// # Returns
///
/// `bits`, with all bits but the sign flipped if the sign is set.
const fn flip_if_negative(bits: i64) -> i64 {
    if bits < 0 { bits ^ i64::MAX } else { bits }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use spider_core::types::io::TaskInputsSerializer;
    use spider_utils::wire::unframe;

    use super::*;

    const OPERATIONS: [OperationKind; 4] = [
        OperationKind::Sum,
        OperationKind::Ave,
        OperationKind::Min,
        OperationKind::Max,
    ];

    #[test]
    fn task_input_is_nil_without_contributions_and_the_value_otherwise() {
        for operation in OPERATIONS {
            let state = AggregatorState::new(operation);
            assert_eq!(task_input::<Option<i64>>(&state), None);
            assert_eq!(task_input::<Option<f64>>(&state), None);
        }
        assert_eq!(
            task_input::<i64>(&integer_state(OperationKind::Max, 4, 1)),
            4
        );
        assert_eq!(
            task_input::<f64>(&integer_state(OperationKind::Ave, 5, 2)).to_bits(),
            2.5f64.to_bits()
        );
        assert_eq!(
            task_input::<f64>(&float_state(OperationKind::Min, -1.5)).to_bits(),
            (-1.5f64).to_bits()
        );
    }

    #[test]
    fn a_sum_outside_i64_is_an_overflow_and_the_nearest_bound_as_a_task_input() {
        let max = i128::from(i64::MAX);
        let min = i128::from(i64::MIN);
        for (sum, expected_value, expected_input) in [
            (max, AggregatorValue::Int64(i64::MAX), i64::MAX),
            (max + 1, AggregatorValue::Overflow, i64::MAX),
            (min, AggregatorValue::Int64(i64::MIN), i64::MIN),
            (min - 1, AggregatorValue::Overflow, i64::MIN),
        ] {
            let state = integer_state(OperationKind::Sum, sum, 1);
            assert_eq!(state.value(), expected_value, "{sum}");
            assert_eq!(task_input::<i64>(&state), expected_input, "{sum}");
        }
    }

    #[test]
    fn an_average_of_too_many_integers_is_an_overflow_and_nan_as_a_task_input() {
        let state = integer_state(OperationKind::Ave, 0, MAX_INT64_AVERAGE_COUNT - 1);
        assert_eq!(state.value(), AggregatorValue::Float64(0.0));
        let state = integer_state(OperationKind::Ave, 0, MAX_INT64_AVERAGE_COUNT);
        assert_eq!(state.value(), AggregatorValue::Overflow);
        assert!(task_input::<f64>(&state).is_nan());
        let state = AggregatorState::from_partial(
            OperationKind::Ave,
            Some(PartialAggregate::new(
                AggregateTotal::Float64(0.0),
                MAX_INT64_AVERAGE_COUNT,
            )),
        );
        assert_eq!(state.value(), AggregatorValue::Float64(0.0));
    }

    #[test]
    fn contributions_are_decoded_by_value_type() -> anyhow::Result<()> {
        let decode_integer = |payload: &[u8]| decode_value(AggregatorValueType::Int64, payload);
        let decode_float = |payload: &[u8]| decode_value(AggregatorValueType::Float64, payload);

        let nil = rmp_serde::to_vec(&None::<i64>)?;
        assert_eq!(decode_integer(&nil), Some(AggregatorValue::Null));
        assert_eq!(decode_float(&nil), Some(AggregatorValue::Null));

        for narrow_integer in [rmp_serde::to_vec(&-3i8)?, rmp_serde::to_vec(&-3i64)?] {
            assert_eq!(
                decode_integer(&narrow_integer),
                Some(AggregatorValue::Int64(-3))
            );
            assert_eq!(
                decode_float(&narrow_integer),
                Some(AggregatorValue::Float64(-3.0))
            );
        }

        let large_integer = rmp_serde::to_vec(&(1u64 << 63))?;
        assert_eq!(decode_integer(&large_integer), None);
        assert_eq!(
            decode_float(&large_integer),
            Some(AggregatorValue::Float64(9_223_372_036_854_775_808.0))
        );

        for float in [rmp_serde::to_vec(&1.0f32)?, rmp_serde::to_vec(&1.0f64)?] {
            assert_eq!(decode_integer(&float), None);
            assert_eq!(decode_float(&float), Some(AggregatorValue::Float64(1.0)));
        }

        for payload in [
            rmp_serde::to_vec("1")?,
            rmp_serde::to_vec(&true)?,
            rmp_serde::to_vec(&vec![1])?,
            Vec::new(),
        ] {
            assert_eq!(decode_integer(&payload), None, "{payload:?}");
            assert_eq!(decode_float(&payload), None, "{payload:?}");
        }
        Ok(())
    }

    #[test]
    fn ranges_are_decoded_with_a_key_that_is_larger_for_better_bounds() -> anyhow::Result<()> {
        let bounds = [i64::MIN, -1, 0, 1, i64::MAX];
        check_order_of_keys(AggregatorValueType::Int64, &bounds, &bounds)?;
        check_order_of_keys(
            AggregatorValueType::Float64,
            &[
                f64::NEG_INFINITY,
                f64::MIN,
                -1.5,
                -0.0,
                0.0,
                f64::MIN_POSITIVE,
                1.5,
                f64::INFINITY,
                f64::NAN,
            ],
            &[
                f64::NEG_INFINITY,
                f64::MIN,
                -1.5,
                -0.0,
                0.0,
                f64::MIN_POSITIVE,
                1.5,
                f64::INFINITY,
                -f64::NAN,
            ],
        )
    }

    #[test]
    fn an_integer_is_not_a_bound_of_floats() -> anyhow::Result<()> {
        // The nearest float of the first two is above them, and that of the next two below them.
        const INEXACT_INTEGERS: [i64; 4] =
            [(1 << 53) + 3, -(1 << 53) - 1, (1 << 53) + 1, -(1 << 53) - 3];

        for operation in [OperationKind::NthLargest, OperationKind::NthSmallest] {
            let decode = |payload: &[u8]| {
                PartialState::decode(operation, AggregatorValueType::Float64, payload)
            };
            for bound in INEXACT_INTEGERS.into_iter().chain([-3, 0, 5, i64::MAX]) {
                let result = decode(&rmp_serde::to_vec(&[(bound, 1)])?);
                assert!(result.is_err(), "{bound} gave {result:?}");
            }
            let result = decode(&rmp_serde::to_vec(&[(1_u64 << 63, 1)])?);
            assert!(result.is_err(), "2^63 gave {result:?}");
            assert_eq!(
                decode(&rmp_serde::to_vec(&[(-1.5_f32, 1)])?)?,
                decode(&rmp_serde::to_vec(&[(-1.5_f64, 1)])?)?
            );
        }
        Ok(())
    }

    #[test]
    fn a_report_without_ranges_contributes_nothing() -> anyhow::Result<()> {
        for operation in [OperationKind::NthLargest, OperationKind::NthSmallest] {
            for value_type in [AggregatorValueType::Int64, AggregatorValueType::Float64] {
                for payload in [
                    rmp_serde::to_vec(&None::<i64>)?,
                    rmp_serde::to_vec(&Vec::<(i64, i64)>::new())?,
                ] {
                    assert_eq!(
                        PartialState::decode(operation, value_type, &payload)?,
                        None,
                        "{payload:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn malformed_ranges_are_rejected() -> anyhow::Result<()> {
        const VALID: (i64, i64) = (5, 1);

        let max_ranges = vec![VALID; MAX_RANGES_PER_CONTRIBUTION];
        let too_many_ranges = vec![VALID; MAX_RANGES_PER_CONTRIBUTION + 1];
        let mut truncated = rmp_serde::to_vec(&[VALID, VALID])?;
        truncated.pop();
        // The header of a list of 2^32 - 1 elements.
        let huge = vec![0xdd, 0xff, 0xff, 0xff, 0xff];
        for (what, payload) in [
            (
                "more ranges than allowed",
                rmp_serde::to_vec(&too_many_ranges)?,
            ),
            ("a count of 0", rmp_serde::to_vec(&[VALID, (5, 0)])?),
            ("a negative count", rmp_serde::to_vec(&[VALID, (5, -1)])?),
            ("a count above i64", rmp_serde::to_vec(&[(5, 1_u64 << 63)])?),
            ("a float as a count", rmp_serde::to_vec(&[(5, 1.0)])?),
            ("NULL as a count", rmp_serde::to_vec(&[(5, None::<i64>)])?),
            ("NULL as a bound", rmp_serde::to_vec(&[(None::<i64>, 1)])?),
            ("a string as a bound", rmp_serde::to_vec(&[("5", 1)])?),
            ("NULL as a range", rmp_serde::to_vec(&[Some(VALID), None])?),
            ("a bound without a count", rmp_serde::to_vec(&[(5,)])?),
            ("three numbers", rmp_serde::to_vec(&[(5, 1, 1)])?),
            ("numbers without pairs", rmp_serde::to_vec(&[5, 1])?),
            ("a number", rmp_serde::to_vec(&5)?),
            ("a string", rmp_serde::to_vec("51")?),
            ("a map", rmp_serde::to_vec(&serde_json::json!({"5": 1}))?),
            (
                "ranges with names",
                rmp_serde::to_vec(&serde_json::json!([{"bound": 5, "count": 1}]))?,
            ),
            ("a truncated list", truncated),
            ("a list that claims to be huge", huge),
            ("no value", Vec::new()),
        ] {
            for operation in [OperationKind::NthLargest, OperationKind::NthSmallest] {
                for value_type in [AggregatorValueType::Int64, AggregatorValueType::Float64] {
                    let result = PartialState::decode(operation, value_type, &payload);
                    assert!(result.is_err(), "{what} gave {result:?}");
                }
            }
        }

        for payload in [
            rmp_serde::to_vec(&[(1.0, 1)])?,
            rmp_serde::to_vec(&[(1_u64 << 63, 1)])?,
        ] {
            let result = PartialState::decode(
                OperationKind::NthLargest,
                AggregatorValueType::Int64,
                &payload,
            );
            assert!(result.is_err(), "{payload:?} gave {result:?}");
        }
        assert_eq!(
            decode_ranges_of(
                OperationKind::NthLargest,
                AggregatorValueType::Int64,
                &max_ranges
            )?
            .len(),
            MAX_RANGES_PER_CONTRIBUTION
        );
        Ok(())
    }

    #[test]
    fn a_stored_state_with_ranges_keeps_them_and_has_the_nth_value() -> anyhow::Result<()> {
        let third = NonZeroU64::try_from(3)?;
        for (operation, value_type, ranges, expected_value) in [
            (
                AggregatorOperation::NthLargest { n: third },
                AggregatorValueType::Int64,
                vec![(9, 1), (7, 2)],
                AggregatorValue::Int64(7),
            ),
            (
                AggregatorOperation::NthLargest { n: third },
                AggregatorValueType::Int64,
                vec![(9, 1), (7, 1)],
                AggregatorValue::Null,
            ),
            (
                AggregatorOperation::NthSmallest { n: third },
                AggregatorValueType::Int64,
                vec![(!-4, 2), (!6, 1)],
                AggregatorValue::Int64(6),
            ),
            (
                AggregatorOperation::NthLargest { n: third },
                AggregatorValueType::Float64,
                vec![(float_to_key(f64::INFINITY), 2), (float_to_key(-0.5), 4)],
                AggregatorValue::Float64(-0.5),
            ),
            (
                AggregatorOperation::NthSmallest { n: third },
                AggregatorValueType::Float64,
                vec![(!float_to_key(f64::NEG_INFINITY), 3)],
                AggregatorValue::Float64(f64::NEG_INFINITY),
            ),
        ] {
            let ranges = ranges
                .into_iter()
                .map(|(key, count)| KeyRange { key, count })
                .collect();
            let state = StoredAggregatorState::from_partial(
                operation,
                Some(PartialState::Ranges(RankedRanges::new(value_type, ranges))),
            );
            let bytes = rmp_serde::to_vec(&state)?;
            let decoded_state: StoredAggregatorState = rmp_serde::from_slice(&bytes)?;
            assert_eq!(decoded_state, state);
            assert_eq!(decoded_state.value(), expected_value, "{state:?}");
        }
        Ok(())
    }

    #[test]
    fn a_stored_state_without_ranges_takes_no_additional_bytes() -> anyhow::Result<()> {
        let mut sum_of_two = b"\x92\xa3Sum\x92\x81\xa5Int64\xc4\x10".to_vec();
        sum_of_two.extend(2_i128.to_be_bytes());
        sum_of_two.push(1);
        for (state, expected_bytes) in [
            (
                StoredAggregatorState::new(AggregatorOperation::Max),
                b"\x92\xa3Max\xc0".to_vec(),
            ),
            (
                stored_state(AggregatorOperation::Sum, AggregateTotal::Int64(2)),
                sum_of_two,
            ),
        ] {
            assert_eq!(rmp_serde::to_vec(&state)?, expected_bytes, "{state:?}");
            assert_eq!(
                rmp_serde::from_slice::<StoredAggregatorState>(&expected_bytes)?,
                state
            );
        }
        Ok(())
    }

    #[test]
    fn a_stored_state_matches_only_an_aggregator_with_the_same_n_and_value_type()
    -> anyhow::Result<()> {
        let [second, third] = [NonZeroU64::try_from(2)?, NonZeroU64::try_from(3)?];
        let operation = AggregatorOperation::NthLargest { n: third };
        let ranges = RankedRanges::new(
            AggregatorValueType::Int64,
            vec![KeyRange { key: 1, count: 1 }],
        );
        let state =
            StoredAggregatorState::from_partial(operation, Some(PartialState::Ranges(ranges)));
        assert!(state.matches(operation, AggregatorValueType::Int64));
        assert!(!state.matches(operation, AggregatorValueType::Float64));
        for other_operation in [
            AggregatorOperation::NthLargest { n: second },
            AggregatorOperation::NthSmallest { n: third },
            AggregatorOperation::Max,
        ] {
            assert!(
                !state.matches(other_operation, AggregatorValueType::Int64),
                "{other_operation:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn job_state_survives_serialization_and_numbers_owned_values_from_its_first_id()
    -> anyhow::Result<()> {
        let contribution = StoredContribution {
            owner_id: JobId::from(7),
            slot: 3,
            state: stored_state(
                AggregatorOperation::Min,
                AggregateTotal::Int64(i64::MIN.into()),
            ),
        };
        let state = JobAggregatorState {
            first_aggregator_id: AggregatorId::new(7),
            owned: vec![
                stored_state(
                    AggregatorOperation::Sum,
                    AggregateTotal::Int64(2 * i128::from(i64::MAX)),
                ),
                StoredAggregatorState::new(AggregatorOperation::Ave),
                stored_state(AggregatorOperation::Max, AggregateTotal::Float64(-0.0)),
            ],
            contributions: vec![contribution.clone(), contribution],
        };

        assert_eq!(JobAggregatorState::from_bytes(&state.to_bytes())?, state);
        assert_eq!(
            state.owned_values(),
            [
                (AggregatorId::new(7), AggregatorValue::Overflow),
                (AggregatorId::new(8), AggregatorValue::Null),
                (AggregatorId::new(9), AggregatorValue::Float64(-0.0)),
            ]
        );
        Ok(())
    }

    #[test]
    fn job_state_matches_only_the_descriptors_that_it_was_created_for() {
        let min = AggregatorDescriptor {
            operation: AggregatorOperation::Min,
            value_type: AggregatorValueType::Int64,
        };
        let sum = AggregatorDescriptor {
            operation: AggregatorOperation::Sum,
            value_type: AggregatorValueType::Float64,
        };
        let state = JobAggregatorState {
            first_aggregator_id: AggregatorId::new(1),
            owned: vec![
                StoredAggregatorState::new(AggregatorOperation::Min),
                stored_state(AggregatorOperation::Sum, AggregateTotal::Float64(1.0)),
            ],
            contributions: vec![StoredContribution {
                owner_id: JobId::from(1),
                slot: 0,
                state: StoredAggregatorState::new(AggregatorOperation::Min),
            }],
        };

        assert!(state.matches(&[min, sum]));
        for descriptors in [
            vec![],
            vec![min],
            vec![min, sum, sum],
            vec![sum, min],
            vec![
                min,
                AggregatorDescriptor {
                    operation: AggregatorOperation::Max,
                    ..sum
                },
            ],
            vec![
                min,
                AggregatorDescriptor {
                    value_type: AggregatorValueType::Int64,
                    ..sum
                },
            ],
        ] {
            assert!(!state.matches(&descriptors), "{descriptors:?}");
        }
    }

    #[test]
    fn a_minimum_of_integers_outside_i64_matches_no_aggregator() {
        let outside = i128::from(i64::MAX) + 1;
        for (operation, is_matching) in [
            (AggregatorOperation::Sum, true),
            (AggregatorOperation::Ave, true),
            (AggregatorOperation::Min, false),
            (AggregatorOperation::Max, false),
        ] {
            assert_eq!(
                stored_state(operation, AggregateTotal::Int64(outside))
                    .matches(operation, AggregatorValueType::Int64),
                is_matching,
                "{operation:?}"
            );
        }
    }

    /// # Returns
    ///
    /// The state of an aggregator of `operation` whose `count` integers have `total`.
    const fn integer_state(operation: OperationKind, total: i128, count: u64) -> AggregatorState {
        AggregatorState::from_partial(
            operation,
            Some(PartialAggregate::new(AggregateTotal::Int64(total), count)),
        )
    }

    /// Checks that the keys of ranges with `bounds`, which must be in ascending order, are
    /// ascending for [`OperationKind::NthLargest`] and descending for
    /// [`OperationKind::NthSmallest`], and that those of `equal_bounds` are the same.
    ///
    /// # Type Parameters
    ///
    /// * `BoundType` - The type of the bounds.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`decode_ranges_of`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if a check doesn't hold.
    fn check_order_of_keys<BoundType: Copy + Serialize>(
        value_type: AggregatorValueType,
        bounds: &[BoundType],
        equal_bounds: &[BoundType],
    ) -> anyhow::Result<()> {
        for operation in [OperationKind::NthLargest, OperationKind::NthSmallest] {
            let decode = |bounds: &[BoundType]| {
                let pairs: Vec<_> = bounds.iter().map(|bound| (*bound, 7)).collect();
                decode_ranges_of(operation, value_type, &pairs)
            };
            let ranges = decode(bounds)?;
            assert_eq!(decode(equal_bounds)?, ranges, "{operation:?}");
            assert_eq!(ranges.len(), bounds.len());
            assert!(ranges.iter().all(|range| range.count == 7));
            let mut keys: Vec<i64> = ranges.iter().map(|range| range.key).collect();
            if operation == OperationKind::NthSmallest {
                keys.reverse();
            }
            assert!(
                keys.is_sorted_by(|left, right| left < right),
                "{operation:?} of {value_type:?} has the keys {keys:?}"
            );
        }
        Ok(())
    }

    /// # Type Parameters
    ///
    /// * `BoundType` - The type of the bounds.
    /// * `CountType` - The type of the counts.
    ///
    /// # Returns
    ///
    /// The ranges that a report of `pairs` contributes to an aggregator of `operation` and
    /// `value_type`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`rmp_serde::to_vec`]'s errors.
    /// * [`PartialState::decode`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the report contributes no ranges.
    fn decode_ranges_of<BoundType: Serialize, CountType: Serialize>(
        operation: OperationKind,
        value_type: AggregatorValueType,
        pairs: &[(BoundType, CountType)],
    ) -> anyhow::Result<Vec<KeyRange>> {
        match PartialState::decode(operation, value_type, &rmp_serde::to_vec(pairs)?)? {
            Some(PartialState::Ranges(ranges)) => Ok(ranges.as_slice().to_vec()),
            partial => panic!("the report should contribute ranges, not {partial:?}"),
        }
    }

    /// # Returns
    ///
    /// The stored state of an aggregator of `operation` whose contributions are one with `total`.
    const fn stored_state(
        operation: AggregatorOperation,
        total: AggregateTotal,
    ) -> StoredAggregatorState {
        StoredAggregatorState::from_partial(
            operation,
            Some(PartialState::Aggregate(PartialAggregate::new(total, 1))),
        )
    }

    /// # Returns
    ///
    /// The state of an aggregator of `operation` whose only contribution is `value`.
    const fn float_state(operation: OperationKind, value: f64) -> AggregatorState {
        AggregatorState::from_partial(
            operation,
            Some(PartialAggregate::new(AggregateTotal::Float64(value), 1)),
        )
    }

    /// # Returns
    ///
    /// The value of a contribution of `payload` to a sum of `value_type`, or [`None`] if the
    /// payload is rejected.
    fn decode_value(value_type: AggregatorValueType, payload: &[u8]) -> Option<AggregatorValue> {
        let partial = PartialAggregate::decode(value_type, payload).ok()?;
        Some(AggregatorState::from_partial(OperationKind::Sum, partial).value())
    }

    /// # Type Parameters
    ///
    /// * `InputType` - The type of the task's input.
    ///
    /// # Returns
    ///
    /// The input that a task gets from an aggregator in `state`.
    ///
    /// # Panics
    ///
    /// Panics if the input fails to serialize or to deserialize.
    fn task_input<InputType: DeserializeOwned>(state: &AggregatorState) -> InputType {
        let mut serializer = TaskInputsSerializer::new();
        state
            .append_as_task_input(&mut serializer)
            .expect("the input should serialize");
        let payloads = unframe(&serializer.release()).expect("the inputs should unframe");
        let [payload] = payloads.as_slice() else {
            panic!("expected one input, got {payloads:?}");
        };
        rmp_serde::from_slice(payload).expect("the input should deserialize")
    }
}
