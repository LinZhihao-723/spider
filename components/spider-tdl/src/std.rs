//! Standard TDL type aliases for cross-language compatibility.
//!
//! Rust task functions accept any type that implements the appropriate serde traits (`Serialize`,
//! `Deserialize`). However, for task signatures that must remain compatible with other language
//! front-ends (e.g., a future Python or C++ Spider TDL), it is recommended to use the aliases
//! defined in this module (`spider_tdl::std::int32`, `spider_tdl::std::List<T>`, etc.). These names
//! map one-to-one with the TDL type system and guarantee compatibility across languages through
//! TDL-compiler-generated serde wrapper.
//!
//! # Example
//!
//! ```ignore
//! use spider_tdl::std::{int32, List};
//!
//! #[task]
//! fn sum(ctx: TaskContext, values: List<int32>) -> Result<int32, TdlError> {
//!     Ok(values.iter().sum())
//! }
//! ```

// The lowercase primitive aliases (`int8`, `float`, `boolean`, ...) intentionally mirror the TDL
// language's primitive type spelling, so that TDL package source reads like TDL rather than Rust.
#![allow(non_camel_case_types)]

use std::num::NonZeroUsize;

use serde::Deserialize;
use serde::Serialize;

/// Signed 8-bit integer.
pub type int8 = i8;

/// Signed 16-bit integer.
pub type int16 = i16;

/// Signed 32-bit integer.
pub type int32 = i32;

/// Signed 64-bit integer.
pub type int64 = i64;

/// 32-bit IEEE-754 floating-point number.
pub type float = f32;

/// 64-bit IEEE-754 floating-point number.
pub type double = f64;

/// Boolean value.
pub type boolean = bool;

/// Opaque byte string.
pub type Bytes = Vec<u8>;

/// Homogeneous list of values.
///
/// # Type Parameters
///
/// * `ElementType` - The type of the list's elements.
pub type List<ElementType> = Vec<ElementType>;

/// Homogeneous key-value map.
///
/// The key type must satisfy [`MapKey`]. Because Rust does not enforce `where` clauses on type
/// aliases on stable, the bound is enforced by the `#[task]` proc-macro at parse time rather than
/// by the type alias itself.
///
/// # Type Parameters
///
/// * `KeyType` - The type of the map's keys.
/// * `ValueType` - The type of the map's values.
pub type Map<KeyType, ValueType> = std::collections::HashMap<KeyType, ValueType>;

/// `count` values that all rank at `bound` or better.
///
/// A task reports a [`List`] of these to an
/// [`NthLargest`](spider_core::task::AggregatorOperation::NthLargest) aggregator, for which larger
/// values rank better, or to an
/// [`NthSmallest`](spider_core::task::AggregatorOperation::NthSmallest) one, for which smaller
/// values do.
///
/// # Type Parameters
///
/// * `ValueType` - The type of the values, [`int64`] or [`double`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankedRange<ValueType> {
    pub bound: ValueType,

    /// At least 1.
    pub count: int64,
}

impl<ValueType: Copy> RankedRange<ValueType> {
    /// Splits `sorted`, values from best to worst, into ranges of equal size, except that the last
    /// one can be smaller.
    ///
    /// For an aggregator of the `n`th value, a task needs to report only its best `n` values.
    ///
    /// # Returns
    ///
    /// The ranges, from best to worst: at most `num_ranges`, and none if there are no values. A
    /// report can have at most
    /// [`MAX_RANGES_PER_CONTRIBUTION`](spider_core::job::submission::MAX_RANGES_PER_CONTRIBUTION).
    ///
    /// # Panics
    ///
    /// Panics if the size of a range doesn't fit in [`int64`], which the size of memory rules out.
    #[must_use]
    pub fn split_sorted(sorted: &[ValueType], num_ranges: NonZeroUsize) -> List<Self> {
        let range_size = sorted.len().div_ceil(num_ranges.get()).max(1);
        sorted
            .chunks(range_size)
            .filter_map(|range| {
                Some(Self {
                    bound: *range.last()?,
                    count: int64::try_from(range.len())
                        .expect("the size of a range should fit in `int64`"),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_values_are_split_into_ranges_of_equal_size() {
        const VALUES: [int64; 7] = [9, 7, 7, 4, 3, 2, 1];

        for (num_values, num_ranges, expected_ranges) in [
            (7, 1, vec![(1, 7)]),
            (7, 2, vec![(4, 4), (1, 3)]),
            (7, 3, vec![(7, 3), (2, 3), (1, 1)]),
            // Ranges of 2 values, of which there are only 4.
            (7, 5, vec![(7, 2), (4, 2), (2, 2), (1, 1)]),
            (3, 3, vec![(9, 1), (7, 1), (7, 1)]),
            (3, 64, vec![(9, 1), (7, 1), (7, 1)]),
            (0, 8, vec![]),
        ] {
            let num_ranges =
                NonZeroUsize::new(num_ranges).expect("the number of ranges should not be 0");
            let ranges: Vec<_> = RankedRange::split_sorted(&VALUES[..num_values], num_ranges)
                .into_iter()
                .map(|RankedRange { bound, count }| (bound, count))
                .collect();
            assert_eq!(
                ranges, expected_ranges,
                "{num_values} values in at most {num_ranges} ranges"
            );
        }
    }
}
