//! The maps that a task adds to aggregators, as they travel to storage.

use std::collections::BTreeMap;
use std::collections::HashMap;

use serde::Deserialize;
use serde::Serialize;
use sha2::Digest;
use sha2::Sha256;

use crate::job::submission::MAX_AGGREGATOR_MAPS_SIZE;
use crate::job::submission::MAX_AGGREGATORS_PER_JOB;
use crate::job::submission::MAX_TOP_PAIRS;
use crate::task::AggregatorId;
use crate::task::PairOrder;

/// Keys of this length or more are shortened.
pub const MAX_KEY: usize = 1000;

/// The maximum size of an [`AggregatorMapPage`]: that of its keys, and [`PAGE_PAIR_OVERHEAD`] for
/// each pair. It fits in a gRPC message of the default size limit of 4 MiB.
pub const MAX_PAGE_SIZE: usize = 2 * 1024 * 1024;

/// More bytes than a pair takes in a message besides its key.
pub const PAGE_PAIR_OVERHEAD: usize = 32;

/// The map that a task hands in.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct AggregatorMap {
    pairs: HashMap<Vec<u8>, i64>,
    keys_size: usize,
}

impl AggregatorMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`AggregatorMapError::Overflow`] if the value of the key leaves the range of [`i64`].
    pub fn add(&mut self, key: &[u8], value: i64) -> Result<(), AggregatorMapError> {
        if key.len() >= MAX_KEY {
            return self.add_short(&shorten(key), value);
        }
        self.add_short(key, value)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], i64)> {
        self.pairs
            .iter()
            .map(|(key, value)| (key.as_slice(), *value))
    }

    fn add_short(&mut self, key: &[u8], value: i64) -> Result<(), AggregatorMapError> {
        if let Some(sum) = self.pairs.get_mut(key) {
            *sum = sum.checked_add(value).ok_or(AggregatorMapError::Overflow)?;
        } else {
            self.pairs.insert(key.to_vec(), value);
            self.keys_size += key.len();
        }
        Ok(())
    }

    fn frame_size(&self) -> usize {
        MAP_HEADER_SIZE + self.len() * PAIR_HEADER_SIZE + self.keys_size
    }

    fn check_total(&self) -> Result<(), AggregatorMapError> {
        self.pairs
            .values()
            .try_fold(0_u64, |total, value| {
                total
                    .checked_add(value.unsigned_abs())
                    .filter(|total| *total < 1 << 63)
            })
            .map(drop)
            .ok_or(AggregatorMapError::Overflow)
    }
}

/// The maps that one task instance adds to aggregators: at most one per aggregator.
///
/// They are serialized as the frame of a [`FrameBuilder`], in ascending order of the aggregators.
/// The index of a map is the raw ID of its aggregator.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct AggregatorMaps {
    maps: BTreeMap<AggregatorId, AggregatorMap>,
}

impl AggregatorMaps {
    /// Sets the map for `aggregator`, in place of an earlier one. If it fails, the earlier one
    /// stays.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`AggregatorMapError::IdOutOfRange`] if no job can have `aggregator`.
    /// * [`AggregatorMapError::TooLarge`] if the serialized maps would exceed
    ///   [`MAX_AGGREGATOR_MAPS_SIZE`].
    ///
    /// ## Forwarded from calls
    ///
    /// * [`AggregatorMap::check_total`]'s errors.
    pub fn set(
        &mut self,
        aggregator: AggregatorId,
        map: AggregatorMap,
    ) -> Result<(), AggregatorMapError> {
        if aggregator.get() as usize >= MAX_AGGREGATORS_PER_JOB {
            return Err(AggregatorMapError::IdOutOfRange { aggregator });
        }
        map.check_total()?;
        let replaced_size = self.maps.get(&aggregator).map_or(0, AggregatorMap::frame_size);
        let size = self.frame_size() - replaced_size + map.frame_size();
        if size > MAX_AGGREGATOR_MAPS_SIZE {
            return Err(AggregatorMapError::TooLarge {
                size,
                limit: MAX_AGGREGATOR_MAPS_SIZE,
            });
        }
        self.maps.insert(aggregator, map);
        Ok(())
    }

    /// # Returns
    ///
    /// Whether no map was set. An empty map counts as one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }

    /// # Returns
    ///
    /// The ID and the map of each aggregator, in ascending order of the IDs.
    pub fn iter(&self) -> impl Iterator<Item = (AggregatorId, &AggregatorMap)> {
        self.maps.iter().map(|(aggregator, map)| (*aggregator, map))
    }

    /// # Returns
    ///
    /// The serialized maps.
    ///
    /// # Panics
    ///
    /// Never: [`Self::set`] only accepts IDs that fit in [`u16`].
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut builder = FrameBuilder::with_capacity(self.frame_size());
        for (aggregator, map) in &self.maps {
            let index = u16::try_from(aggregator.get()).expect("the ID should fit in `u16`");
            builder.map(index, map.iter());
        }
        builder.finish()
    }

    fn frame_size(&self) -> usize {
        FRAME_HEADER_SIZE
            + self
                .maps
                .values()
                .map(AggregatorMap::frame_size)
                .sum::<usize>()
    }
}

/// Reasons why a map can't be added to an aggregator.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum AggregatorMapError {
    #[error("the sum of the absolute values of a map reaches 2^63")]
    Overflow,

    #[error("the maps of the task take {size} bytes, which exceeds the limit of {limit} bytes")]
    TooLarge { size: usize, limit: usize },

    #[error("no job can have an aggregator with the ID {}", aggregator.get())]
    IdOutOfRange { aggregator: AggregatorId },
}

/// Which pairs of a map to read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregatorMapQuery {
    pub order: PairOrder,

    /// The maximum number of pairs. It must be set for [`PairOrder::ValueDescending`], and can be
    /// at most [`MAX_TOP_PAIRS`] then.
    pub limit: Option<u64>,

    /// Only pairs with larger keys are read. It can only be set for [`PairOrder::KeyAscending`].
    pub after_key: Option<Vec<u8>>,

    pub with_num_keys: bool,
}

impl AggregatorMapQuery {
    /// # Returns
    ///
    /// The number of pairs from which [`AggregatorMapPage::collect`] can tell whether more follow
    /// the page.
    #[must_use]
    pub fn num_pairs_to_read(&self) -> usize {
        self.max_num_pairs() + 1
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InvalidAggregatorMapQuery`] if the query is one in the order of the values that has no
    ///   limit, a limit above [`MAX_TOP_PAIRS`], or a first key.
    pub fn validate(&self) -> Result<(), InvalidAggregatorMapQuery> {
        if self.order == PairOrder::KeyAscending {
            return Ok(());
        }
        if self.after_key.is_some() {
            return Err(InvalidAggregatorMapQuery::AfterKeyInValueOrder);
        }
        if self.limit.is_none_or(|limit| limit > MAX_TOP_PAIRS) {
            return Err(InvalidAggregatorMapQuery::LimitInValueOrder(self.limit));
        }
        Ok(())
    }

    fn max_num_pairs(&self) -> usize {
        const MAX_NUM_PAIRS: usize = MAX_PAGE_SIZE / PAGE_PAIR_OVERHEAD;

        self.limit
            .and_then(|limit| usize::try_from(limit).ok())
            .map_or(MAX_NUM_PAIRS, |limit| limit.min(MAX_NUM_PAIRS))
    }
}

/// Reasons why an [`AggregatorMapQuery`] is invalid.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InvalidAggregatorMapQuery {
    #[error("pairs in the order of their values can't be read from a key on")]
    AfterKeyInValueOrder,

    #[error(
        "pairs in the order of their values need a limit of at most {MAX_TOP_PAIRS}, but it is \
         {0:?}"
    )]
    LimitInValueOrder(Option<u64>),
}

/// Consecutive pairs of a map.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AggregatorMapPage {
    pub pairs: Vec<(Vec<u8>, i64)>,

    /// For [`PairOrder::KeyAscending`], the [`AggregatorMapQuery::after_key`] of the next page, if
    /// there are more pairs.
    pub next_after_key: Option<Vec<u8>>,

    /// The number of keys of the whole map, if the query asks for it.
    pub num_keys: Option<u64>,
}

impl AggregatorMapPage {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The page that answers `query` from `pairs`: those that the query selects, in its order. Only
    /// the first [`AggregatorMapQuery::num_pairs_to_read`] are needed.
    #[must_use]
    pub fn collect(
        query: &AggregatorMapQuery,
        pairs: impl IntoIterator<Item = (Vec<u8>, i64)>,
        num_keys: Option<u64>,
    ) -> Self {
        let max_num_pairs = query.max_num_pairs();
        let mut page = Self {
            num_keys,
            ..Self::default()
        };
        let mut size = 0;
        for (key, value) in pairs {
            size += key.len() + PAGE_PAIR_OVERHEAD;
            if page.pairs.len() == max_num_pairs || size > MAX_PAGE_SIZE {
                if query.order == PairOrder::KeyAscending {
                    page.next_after_key = page.pairs.last().map(|(key, _)| key.clone());
                }
                break;
            }
            page.pairs.push((key, value));
        }
        page
    }
}

/// All maps of a report: `u16` maps, then for each its index, the number of pairs, and the pairs.
/// A pair is the length of the key, the number and the key.
pub struct FrameBuilder {
    buf: Vec<u8>,
    maps: u16,
}

impl FrameBuilder {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A builder for a frame of up to `capacity` bytes without reallocation.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let mut buf = Vec::with_capacity(capacity.max(FRAME_HEADER_SIZE));
        buf.extend_from_slice(&[0; FRAME_HEADER_SIZE]);
        Self { buf, maps: 0 }
    }

    /// # Panics
    ///
    /// Panics if there are more maps than fit in [`u16`], if a key is longer than [`MAX_KEY`], or
    /// if there are more pairs than fit in [`u32`].
    pub fn map<'a>(&mut self, index: u16, pairs: impl Iterator<Item = (&'a [u8], i64)>) {
        self.maps = self
            .maps
            .checked_add(1)
            .expect("the number of maps should fit in `u16`");
        self.buf.extend_from_slice(&index.to_le_bytes());
        let count_at = self.buf.len();
        self.buf.extend_from_slice(&[0; size_of::<u32>()]);
        let mut count = 0_usize;
        for (key, value) in pairs {
            assert!(key.len() <= MAX_KEY, "a key should be shortened");
            let key_len = u16::try_from(key.len()).expect("the length of a key should fit");
            self.buf.extend_from_slice(&key_len.to_le_bytes());
            self.buf.extend_from_slice(&value.to_le_bytes());
            self.buf.extend_from_slice(key);
            count += 1;
        }
        let count = u32::try_from(count).expect("the number of pairs should fit in `u32`");
        self.buf[count_at..count_at + size_of::<u32>()].copy_from_slice(&count.to_le_bytes());
    }

    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        self.buf[..FRAME_HEADER_SIZE].copy_from_slice(&self.maps.to_le_bytes());
        self.buf
    }
}

impl Default for FrameBuilder {
    fn default() -> Self {
        Self::with_capacity(FRAME_HEADER_SIZE)
    }
}

/// # Returns
///
/// `key`, or its first bytes and its SHA-256 if it has [`MAX_KEY`] bytes or more.
#[must_use]
pub fn shorten(key: &[u8]) -> Vec<u8> {
    if key.len() < MAX_KEY {
        return key.to_vec();
    }
    let mut shortened = key[..KEPT].to_vec();
    shortened.extend_from_slice(&Sha256::digest(key));
    shortened
}

/// One key out of the values of several columns. It keeps their order and borders.
#[must_use]
pub fn columns(values: &[Option<&[u8]>]) -> Vec<u8> {
    let mut key = Vec::new();
    for value in values {
        match value {
            None => key.extend_from_slice(&[0, 0]),
            Some(value) => {
                for byte in *value {
                    key.push(*byte);
                    if *byte == 0 {
                        key.push(0xff);
                    }
                }
            }
        }
        key.extend_from_slice(&[0, 1]);
    }
    key
}

const KEPT: usize = MAX_KEY - 32;
const FRAME_HEADER_SIZE: usize = size_of::<u16>();
const MAP_HEADER_SIZE: usize = size_of::<u16>() + size_of::<u32>();
const PAIR_HEADER_SIZE: usize = size_of::<u16>() + size_of::<i64>();

const _: () = assert!(
    MAX_TOP_PAIRS as usize * (MAX_KEY + PAGE_PAIR_OVERHEAD) <= MAX_PAGE_SIZE,
    "all pairs that a request reads in the order of their values should fit in one page"
);

const _: () = assert!(
    MAX_AGGREGATORS_PER_JOB <= 1 << u16::BITS,
    "the ID of an aggregator should fit in the index of a map"
);

#[cfg(test)]
mod tests {
    use super::*;

    const ID: AggregatorId = AggregatorId::new(3);

    fn create_map(pairs: &[(&[u8], i64)]) -> AggregatorMap {
        let mut map = AggregatorMap::new();
        for (key, value) in pairs {
            map.add(key, *value).expect("the value should fit");
        }
        map
    }

    fn sorted_pairs(map: &AggregatorMap) -> Vec<(&[u8], i64)> {
        let mut pairs: Vec<_> = map.iter().collect();
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn values_of_equal_keys_are_added_and_zeros_stay() {
        let map = create_map(&[(b"b", 2), (b"", 7), (b"a", 0), (b"b", -5), (b"c", 1), (b"c", -1)]);
        assert_eq!(map.len(), 4);
        assert_eq!(
            sorted_pairs(&map),
            [(&b""[..], 7), (b"a", 0), (b"b", -3), (b"c", 0)]
        );
    }

    #[test]
    fn long_keys_are_shortened_and_stay_distinct() {
        let longest_kept = vec![b'x'; MAX_KEY - 1];
        let shortened = [vec![b'x'; MAX_KEY], vec![b'x'; MAX_KEY + 1]];
        let mut map = create_map(&[
            (&longest_kept, 1),
            (&shortened[0], 2),
            (&shortened[1], 3),
        ]);
        map.add(&shortened[1], 4).expect("the value should fit");
        assert_eq!(map.len(), 3);
        for (key, value) in map.iter() {
            if value == 1 {
                assert_eq!(key, longest_kept);
            } else {
                let original = &shortened[usize::from(value == 7)];
                assert_eq!(key.len(), MAX_KEY);
                assert_eq!(key, shorten(original));
                assert_eq!(key[..KEPT], original[..KEPT]);
            }
        }
        assert_eq!(
            map.keys_size,
            map.iter().map(|(key, _)| key.len()).sum::<usize>()
        );
    }

    #[test]
    fn values_and_totals_must_stay_in_range() {
        let mut map = create_map(&[(b"a", i64::MAX)]);
        assert_eq!(map.add(b"a", 1), Err(AggregatorMapError::Overflow));
        assert_eq!(sorted_pairs(&map), [(&b"a"[..], i64::MAX)]);

        let mut maps = AggregatorMaps::default();
        maps.set(ID, map.clone()).expect("2^63 - 1 should fit");
        for (key, value) in [(&b"b"[..], 1), (b"b", -1)] {
            let mut over = map.clone();
            over.add(key, value).expect("the value should fit");
            assert_eq!(maps.set(ID, over), Err(AggregatorMapError::Overflow));
        }
        assert_eq!(
            maps.set(ID, create_map(&[(b"a", i64::MIN)])),
            Err(AggregatorMapError::Overflow)
        );
        assert_eq!(maps.iter().collect::<Vec<_>>(), [(ID, &map)]);
    }

    #[test]
    fn the_latest_map_of_an_aggregator_wins() {
        let mut maps = AggregatorMaps::default();
        assert!(maps.is_empty());
        for (raw_id, map) in [
            (5, create_map(&[(b"a", 1), (b"b", 2)])),
            (0, create_map(&[(b"c", 3)])),
            (5, create_map(&[(b"b", 4)])),
            (0, AggregatorMap::new()),
        ] {
            maps.set(AggregatorId::new(raw_id), map)
                .expect("the map should be accepted");
        }
        assert!(!maps.is_empty());
        assert_eq!(
            maps.iter().collect::<Vec<_>>(),
            [
                (AggregatorId::new(0), &AggregatorMap::new()),
                (AggregatorId::new(5), &create_map(&[(b"b", 4)])),
            ]
        );
        let expected = [
            &[2, 0][..],
            &[0, 0, 0, 0, 0, 0],
            &[5, 0, 1, 0, 0, 0],
            &[1, 0, 4, 0, 0, 0, 0, 0, 0, 0, b'b'],
        ]
        .concat();
        assert_eq!(maps.to_bytes(), expected);
        assert_eq!(maps.frame_size(), expected.len());
    }

    #[test]
    fn the_limit_counts_the_serialized_maps_of_all_aggregators() {
        const KEY_SIZE: usize = 502;
        const PAIR_SIZE: usize = KEY_SIZE + PAIR_HEADER_SIZE;

        let create_filler = |size: usize| {
            let mut map = AggregatorMap::new();
            for index in 0..size / PAIR_SIZE {
                let mut key = index.to_le_bytes().to_vec();
                key.resize(KEY_SIZE, 0);
                map.add(&key, 1).expect("the value should fit");
            }
            map
        };
        let half = create_filler(MAX_AGGREGATOR_MAPS_SIZE / 2);
        let mut maps = AggregatorMaps::default();
        maps.set(AggregatorId::new(0), half.clone())
            .expect("half of the limit should be accepted");
        let num_free = MAX_AGGREGATOR_MAPS_SIZE - maps.frame_size() - MAP_HEADER_SIZE;
        let mut rest = create_filler(num_free - 2 * PAIR_SIZE);
        let num_missing = num_free - (rest.frame_size() - MAP_HEADER_SIZE);
        let last_keys = [
            vec![1; 900],
            vec![2; num_missing - 900 - 2 * PAIR_HEADER_SIZE],
        ];
        for key in &last_keys {
            assert!(key.len() < MAX_KEY);
            rest.add(key, 1).expect("the value should fit");
        }
        maps.set(ID, rest.clone())
            .expect("exactly the limit should be accepted");
        let bytes = maps.to_bytes();
        assert_eq!(bytes.len(), MAX_AGGREGATOR_MAPS_SIZE);

        let mut too_large = rest.clone();
        too_large.add(b"", 1).expect("the value should fit");
        let error = maps
            .set(ID, too_large)
            .expect_err("a byte over the limit should be rejected");
        assert_eq!(
            error,
            AggregatorMapError::TooLarge {
                size: MAX_AGGREGATOR_MAPS_SIZE + PAIR_HEADER_SIZE,
                limit: MAX_AGGREGATOR_MAPS_SIZE,
            }
        );
        assert!(error.to_string().contains("exceeds the limit of 10485760"));
        assert_eq!(
            maps.iter().collect::<Vec<_>>(),
            [(AggregatorId::new(0), &half), (ID, &rest)]
        );
    }

    #[test]
    fn ids_that_no_job_can_have_are_rejected() {
        let mut maps = AggregatorMaps::default();
        let max_raw_id = u32::try_from(MAX_AGGREGATORS_PER_JOB).expect("the limit should fit") - 1;
        maps.set(AggregatorId::new(max_raw_id), AggregatorMap::new())
            .expect("the largest ID should be accepted");
        for raw_id in [max_raw_id + 1, 1 << 16, u32::MAX] {
            let aggregator = AggregatorId::new(raw_id);
            assert_eq!(
                maps.set(aggregator, AggregatorMap::new()),
                Err(AggregatorMapError::IdOutOfRange { aggregator })
            );
        }
    }

    #[test]
    fn pages_end_at_the_limit_or_before_they_get_too_large() {
        let query = |order, limit| AggregatorMapQuery {
            order,
            limit,
            after_key: None,
            with_num_keys: false,
        };
        let create_pairs = |num_pairs: u32, key_size: usize| {
            (0..num_pairs).map(move |index| {
                let mut key = index.to_be_bytes().to_vec();
                key.resize(key_size, 0);
                (key, i64::from(index))
            })
        };

        for (order, limit, num_pairs, expected_len, has_next) in [
            (PairOrder::KeyAscending, None, 0, 0, false),
            (PairOrder::KeyAscending, None, 5, 5, false),
            (PairOrder::KeyAscending, Some(5), 5, 5, false),
            (PairOrder::KeyAscending, Some(5), 6, 5, true),
            (PairOrder::KeyAscending, Some(0), 6, 0, false),
            (PairOrder::ValueDescending, Some(5), 6, 5, false),
        ] {
            let page =
                AggregatorMapPage::collect(&query(order, limit), create_pairs(num_pairs, 4), None);
            assert_eq!(
                page.pairs,
                create_pairs(num_pairs, 4)
                    .take(expected_len)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                page.next_after_key,
                has_next.then(|| page.pairs[expected_len - 1].0.clone())
            );
        }

        for (key_size, max_len) in [(4, MAX_PAGE_SIZE / 36), (MAX_KEY, MAX_PAGE_SIZE / 1032)] {
            let query = query(PairOrder::KeyAscending, Some(u64::MAX));
            assert!(query.num_pairs_to_read() > max_len);
            let num_pairs = u32::try_from(max_len).expect("the number should fit");
            let page =
                AggregatorMapPage::collect(&query, create_pairs(num_pairs + 1, key_size), Some(7));
            assert_eq!(page.pairs.len(), max_len);
            assert_eq!(page.next_after_key.as_ref(), page.pairs.last().map(|p| &p.0));
            assert_eq!(page.num_keys, Some(7));
        }
    }

    #[test]
    fn queries_in_the_order_of_the_values_need_a_limit() {
        for (order, limit, after_key, is_valid) in [
            (PairOrder::KeyAscending, None, Some(vec![1]), true),
            (PairOrder::KeyAscending, Some(u64::MAX), None, true),
            (PairOrder::ValueDescending, Some(MAX_TOP_PAIRS), None, true),
            (PairOrder::ValueDescending, Some(MAX_TOP_PAIRS + 1), None, false),
            (PairOrder::ValueDescending, None, None, false),
            (PairOrder::ValueDescending, Some(1), Some(vec![1]), false),
        ] {
            let query = AggregatorMapQuery {
                order,
                limit,
                after_key,
                with_num_keys: false,
            };
            assert_eq!(query.validate().is_ok(), is_valid, "{query:?}");
        }
    }

    #[test]
    fn keys_of_columns_keep_their_order_and_borders() {
        let rows: [&[Option<&[u8]>]; 9] = [
            &[None, None],
            &[None, Some(b"")],
            &[Some(b""), None],
            &[Some(b""), Some(b"a")],
            &[Some(b"\0"), Some(b"")],
            &[Some(b"a"), Some(b"bc")],
            &[Some(b"a\0"), Some(b"b")],
            &[Some(b"a\x01"), Some(b"")],
            &[Some(b"ab"), Some(b"c")],
        ];
        let keys: Vec<_> = rows.iter().map(|row| columns(row)).collect();
        assert!(keys.is_sorted_by(|left, right| left < right), "{keys:?}");
        assert_eq!(keys[1], [0, 0, 0, 1, 0, 1]);
        assert_eq!(keys[4], [0, 0xff, 0, 1, 0, 1]);
    }
}
