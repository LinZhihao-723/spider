use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use sha2::Digest;

use crate::region::{Buf, Region};

/// Keys of this length or more are shortened.
pub const MAX_KEY: usize = 1000;
const KEPT: usize = MAX_KEY - 32;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MapError {
    #[error("the sum of the absolute values reaches 2^63")]
    Overflow,
    #[error("bad report: {0}")]
    Format(&'static str),
}

/// The map that a task hands in.
#[derive(Default, Clone, Debug)]
pub struct AggregatorMap {
    pairs: HashMap<Vec<u8>, i64>,
}

#[must_use]
pub fn shorten(k: &[u8]) -> Vec<u8> {
    if k.len() < MAX_KEY {
        return k.to_vec();
    }
    let mut v = k[..KEPT].to_vec();
    v.extend_from_slice(&sha2::Sha256::digest(k));
    v
}

impl AggregatorMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// # Errors
    ///
    /// * [`MapError::Overflow`] if the value of the key leaves `int64`.
    pub fn add(&mut self, k: &[u8], n: i64) -> Result<(), MapError> {
        let put = |v: &mut i64| {
            *v = v.checked_add(n).ok_or(MapError::Overflow)?;
            Ok(())
        };
        if k.len() < MAX_KEY {
            if let Some(v) = self.pairs.get_mut(k) {
                return put(v);
            }
        }
        put(self.pairs.entry(shorten(k)).or_insert(0))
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
        self.pairs.iter().map(|(k, n)| (k.as_slice(), *n))
    }
}

/// All maps of a report: `u16` maps, then for each its index, the number of pairs, and the pairs.
/// A pair is the length of the key, the number and the key.
pub struct FrameBuilder {
    buf: Vec<u8>,
    maps: u16,
}

impl Default for FrameBuilder {
    fn default() -> Self {
        Self { buf: vec![0, 0], maps: 0 }
    }
}

impl FrameBuilder {
    pub fn map<'a>(&mut self, index: u16, pairs: impl Iterator<Item = (&'a [u8], i64)>) {
        self.maps += 1;
        self.buf.extend_from_slice(&index.to_le_bytes());
        let at = self.buf.len();
        self.buf.extend_from_slice(&[0; 4]);
        let mut count = 0u32;
        for (k, n) in pairs {
            self.buf.extend_from_slice(&(k.len() as u16).to_le_bytes());
            self.buf.extend_from_slice(&n.to_le_bytes());
            self.buf.extend_from_slice(k);
            count += 1;
        }
        self.buf[at..at + 4].copy_from_slice(&count.to_le_bytes());
    }

    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        self.buf[..2].copy_from_slice(&self.maps.to_le_bytes());
        self.buf
    }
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

/// One key out of the values of several columns. It keeps their order and borders.
#[must_use]
pub fn columns(values: &[Option<&[u8]>]) -> Vec<u8> {
    let mut k = Vec::new();
    for v in values {
        match v {
            None => k.extend_from_slice(&[0, 0]),
            Some(v) => {
                for b in *v {
                    k.push(*b);
                    if *b == 0 {
                        k.push(0xff);
                    }
                }
            }
        }
        k.extend_from_slice(&[0, 1]);
    }
    k
}
