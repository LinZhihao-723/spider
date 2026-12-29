use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

pub use spider_core::task::aggregator_map::{
    AggregatorMap, FrameBuilder, MAX_KEY, columns, shorten,
};

use crate::region::{Buf, Region};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MapError {
    #[error("the sum of the absolute values reaches 2^63")]
    Overflow,
    #[error("bad report: {0}")]
    Format(&'static str),
}

/// A pair of a frame: where it is, and the hash of its key.
#[derive(Clone, Copy)]
pub struct Item {
    pub at: u32,
    pub hash: u32,
}

pub struct DecodedMap {
    pub index: u16,
    pub items: Buf<Item>,
    /// The sum of the absolute values.
    pub total: u64,
}

#[must_use]
pub fn hash(k: &[u8]) -> u32 {
    let mut h = foldhash::fast::FixedState::with_seed(0x5351).build_hasher();
    h.write(k);
    (h.finish() >> 32) as u32
}

#[inline]
#[must_use]
pub fn pair(f: &[u8], at: u32) -> (&[u8], i64) {
    let at = at as usize;
    let l = u16::from_le_bytes([f[at], f[at + 1]]) as usize;
    let n = i64::from_le_bytes(f[at + 2..at + 10].try_into().unwrap());
    (&f[at + 10..at + 10 + l], n)
}

/// # Errors
///
/// * [`MapError::Format`] if the frame isn't well formed.
/// * [`MapError::Overflow`] if the absolute values of a map reach 2^63.
pub fn decode(f: &[u8], visible: usize) -> Result<Vec<DecodedMap>, MapError> {
    decode_in(f, visible, None)
}

/// Like [`decode`], with the items in `region`.
///
/// # Errors
///
/// The same as those of [`decode`].
pub fn decode_in(
    f: &[u8],
    visible: usize,
    region: Option<&Arc<Region>>,
) -> Result<Vec<DecodedMap>, MapError> {
    const BAD: MapError = MapError::Format("truncated");
    let u16_at = |p: usize| -> Result<u16, MapError> {
        Ok(u16::from_le_bytes(f.get(p..p + 2).ok_or(BAD)?.try_into().unwrap()))
    };
    if f.is_empty() {
        return Ok(Vec::new());
    }
    let maps = u16_at(0)?;
    let mut p = 2;
    let mut out: Vec<DecodedMap> = Vec::with_capacity((maps as usize).min(visible));
    for _ in 0..maps {
        let index = u16_at(p)?;
        if index as usize >= visible || out.iter().any(|m| m.index == index) {
            return Err(MapError::Format("unknown or repeated map"));
        }
        let count =
            u32::from_le_bytes(f.get(p + 2..p + 6).ok_or(BAD)?.try_into().unwrap()) as usize;
        p += 6;
        if count > (f.len() - p) / 10 {
            return Err(BAD);
        }
        let mut items = Buf::with_capacity(region, count);
        let mut total = 0u64;
        for _ in 0..count {
            let l = u16_at(p)? as usize;
            if l > MAX_KEY {
                return Err(MapError::Format("key too long"));
            }
            if p + 10 + l > f.len() {
                return Err(BAD);
            }
            let (k, n) = pair(f, p as u32);
            total = total
                .checked_add(n.unsigned_abs())
                .filter(|t| *t < 1 << 63)
                .ok_or(MapError::Overflow)?;
            items.push(Item { at: p as u32, hash: hash(k) });
            p += 10 + l;
        }
        out.push(DecodedMap { index, items, total });
    }
    if p != f.len() {
        return Err(MapError::Format("trailing bytes"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use spider_core::task::{AggregatorId, AggregatorMaps};

    use super::*;

    #[test]
    fn maps_of_a_task_are_decoded_with_the_ids_of_their_aggregators() {
        let long = vec![b'x'; 3000];
        let mut maps = AggregatorMaps::default();
        for (id, pairs) in [
            (1023, vec![(&b"a"[..], 1), (b"zero", 0), (&long, -5)]),
            (2, vec![]),
            (300, vec![(b"", i64::MAX)]),
        ] {
            let mut m = AggregatorMap::new();
            for (k, n) in pairs {
                m.add(k, n).unwrap();
            }
            maps.set(AggregatorId::new(id), m).unwrap();
        }
        let f = maps.to_bytes();
        let decoded = decode(&f, 1024).unwrap();
        let have: Vec<_> = decoded
            .iter()
            .map(|m| {
                let mut pairs: Vec<_> = m.items.iter().map(|i| pair(&f, i.at)).collect();
                pairs.sort_unstable();
                (m.index, m.total, pairs)
            })
            .collect();
        let short = shorten(&long);
        assert_eq!(
            have,
            [
                (2, 0, vec![]),
                (300, (1 << 63) - 1, vec![(&b""[..], i64::MAX)]),
                (1023, 6, vec![(b"a", 1), (&short, -5), (b"zero", 0)]),
            ]
        );
        assert!(decode(&f, 1023).is_err());
    }
}
