//! Aggregators: values that the tasks of a job and its descendants update and read while they run.

use std::num::NonZeroU64;

use serde::Deserialize;
use serde::Serialize;

/// The stable index of an aggregator in a task graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AggregatorId {
    raw: u32,
}

impl AggregatorId {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The ID of the aggregator at position `raw` in its task graph.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self { raw }
    }

    /// # Returns
    ///
    /// The underlying raw ID.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.raw
    }
}

/// How an aggregator combines the values applied to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AggregatorOperation {
    Sum,

    /// The average, which is a [`f64`] for every [`AggregatorValueType`].
    Ave,

    Min,
    Max,

    /// A safe bound for the `n`th largest value: it never ranks above the true `n`th largest value,
    /// and it never falls while the storage service runs. So a value that ranks below it isn't one
    /// of the `n` largest.
    ///
    /// Tasks don't apply single values, but ranges of values: a bound, and how many values rank at
    /// the bound or above it. Smaller ranges usually give a better bound. The bound is NULL until
    /// the ranges hold `n` values.
    ///
    /// NaN ranks above every other float, and -0.0 below 0.0.
    NthLargest {
        /// At most [`MAX_NTH`](crate::job::submission::MAX_NTH).
        n: NonZeroU64,
    },

    /// As [`Self::NthLargest`], but for the `n`th smallest value: smaller values rank above larger
    /// ones.
    NthSmallest {
        /// At most [`MAX_NTH`](crate::job::submission::MAX_NTH).
        n: NonZeroU64,
    },
}

/// The type of the values applied to an aggregator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AggregatorValueType {
    Int64,
    Float64,
}

/// The definition of an aggregator in a task graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggregatorDescriptor {
    pub operation: AggregatorOperation,
    pub value_type: AggregatorValueType,

    /// The parent job's aggregator that this one refers to, or [`None`] if this job defines it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<AggregatorId>,
}

/// The final value of an aggregator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AggregatorValue {
    /// The aggregator has no value: none was applied to it, or, for
    /// [`AggregatorOperation::NthLargest`] and [`AggregatorOperation::NthSmallest`], the applied
    /// ranges hold fewer than `n` values.
    Null,

    Int64(i64),
    Float64(f64),

    /// The sum of integers is outside the range of [`i64`], or there are 2^32 - 1 integers or more
    /// to average.
    Overflow,
}
