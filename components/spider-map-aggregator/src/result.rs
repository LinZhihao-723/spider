use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub use spider_core::task::{MapResult, PairOrder};

use crate::block::Block;
use crate::map::MAX_KEY;

/// The entries for which another thread pays off.
const ENTRIES_PER_THREAD: usize = 100_000;
const THREADS: usize = 8;

/// What a map leaves behind instead of its pairs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    KeyCount(u64),
    /// The first pairs in the order of the result. In the order of the keys there is one more than
    /// the result has, if the map has one more.
    Top(Vec<(Vec<u8>, i128)>),
}

/// How many pairs [`Outcome::Top`] has at most.
#[must_use]
pub fn stored_pairs(n: usize, by: PairOrder) -> usize {
    n + usize::from(by == PairOrder::KeyAscending)
}

/// Pairs as bytes: the length of the key, the sum and the key.
#[must_use]
pub fn pairs_to_bytes(pairs: &[(Vec<u8>, i128)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.iter().map(|(k, _)| 18 + k.len()).sum());
    for (k, n) in pairs {
        out.extend_from_slice(&(k.len() as u16).to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(k);
    }
    out
}

/// The reverse of [`pairs_to_bytes`]. `None` if the bytes aren't well formed.
#[must_use]
pub fn pairs_from_bytes(mut bytes: &[u8]) -> Option<Vec<(Vec<u8>, i128)>> {
    let mut pairs = Vec::new();
    while !bytes.is_empty() {
        let (len, rest) = bytes.split_first_chunk::<2>()?;
        let (n, rest) = rest.split_first_chunk::<16>()?;
        let len = usize::from(u16::from_le_bytes(*len));
        let (k, rest) = rest.split_at_checked(len).filter(|_| len <= MAX_KEY)?;
        pairs.push((k.to_vec(), i128::from_le_bytes(*n)));
        bytes = rest;
    }
    Some(pairs)
}

/// Runs `f` on parts of `blocks`, on several threads if there are many entries.
pub(crate) fn in_parts<T: Send>(
    blocks: &mut [Block],
    f: impl Fn(&mut [Block]) -> T + Sync,
) -> Vec<T> {
    let entries: usize = blocks.iter().map(Block::len).sum();
    let most = std::thread::available_parallelism().map_or(1, usize::from).min(THREADS);
    let threads = (entries / ENTRIES_PER_THREAD).clamp(1, most);
    if threads == 1 {
        return vec![f(blocks)];
    }
    let per = blocks.len().div_ceil(threads);
    std::thread::scope(|s| {
        let all: Vec<_> = blocks.chunks_mut(per).map(|b| s.spawn(|| f(b))).collect();
        let joined = all.into_iter().map(std::thread::ScopedJoinHandle::join);
        joined.map(|r| r.unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// The smallest is the first in the order of the result.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Ranked<'a> {
    rank: Reverse<i64>,
    key: &'a [u8],
    n: i64,
}

fn keep<'a>(first: &mut BinaryHeap<Ranked<'a>>, most: usize, x: Ranked<'a>) {
    if first.len() < most {
        first.push(x);
    } else if let Some(mut last) = first.peek_mut() {
        if x < *last {
            *last = x;
        }
    }
}

/// The result of all pairs of a map. Each key is in one of `blocks`, and only once.
#[must_use]
pub fn compute(result: MapResult, mut blocks: Vec<Block>) -> Option<Outcome> {
    let (n, by) = match result {
        MapResult::AllPairs => return None,
        MapResult::KeyCount => {
            return Some(Outcome::KeyCount(blocks.iter().map(|b| b.len() as u64).sum()));
        }
        MapResult::Top { n, by } => (n.get() as usize, by),
    };
    let most = stored_pairs(n, by);
    let parts = in_parts(&mut blocks, |blocks| {
        let mut first = BinaryHeap::new();
        for b in blocks.iter() {
            b.each(|o, _| {
                let (key, n) = b.pair(o);
                let rank = Reverse(if by == PairOrder::ValueDescending { n } else { 0 });
                keep(&mut first, most, Ranked { rank, key, n });
            });
        }
        first.into_iter().map(|x| (x.key.to_vec(), x.n)).collect::<Vec<_>>()
    });
    let mut first = BinaryHeap::new();
    for (key, n) in parts.iter().flatten() {
        let rank = Reverse(if by == PairOrder::ValueDescending { *n } else { 0 });
        keep(&mut first, most, Ranked { rank, key, n: *n });
    }
    let pairs = first.into_sorted_vec().into_iter().map(|x| (x.key.to_vec(), x.n.into()));
    Some(Outcome::Top(pairs.collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_survive_their_way_through_the_database() {
        let pairs = vec![
            (Vec::new(), 0),
            (vec![0xff; MAX_KEY], i128::from(i64::MAX) * 3),
            (b"a".to_vec(), i128::from(i64::MIN) - 1),
        ];
        let bytes = pairs_to_bytes(&pairs);
        assert_eq!(pairs_from_bytes(&bytes), Some(pairs));
        assert_eq!(pairs_from_bytes(&[]), Some(Vec::new()));
        for end in 1..18 {
            assert_eq!(pairs_from_bytes(&bytes[..end]), None);
        }
        assert_eq!(pairs_from_bytes(&bytes[..bytes.len() - 1]), None);
    }
}
