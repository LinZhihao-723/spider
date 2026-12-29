//! Moving entries from one lock to 16, 64 and more loses and doubles nothing, with many threads.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use spider_map_aggregator::cache::{Cache, CacheKey, MapWork, Step};
use spider_map_aggregator::channel::Channel;
use spider_map_aggregator::config::Config;
use spider_map_aggregator::job::JobCore;
use spider_map_aggregator::map::{FrameBuilder, decode};
use spider_map_aggregator::metrics::Metrics;
use spider_map_aggregator::pool::Pool;
use spider_map_aggregator::testkit::{Rng, database, mix, write_keys};

#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
async fn pairs_survive_every_move() {
    for tokio_locks in [false, true] {
        for (parts, keys, per) in [(1, 60_000, 3000), (16, 60_000, 3000), (64, 100_000, 5000), (256, 400_000, 20_000), (64, 100_000, 10), (64, 3_000, 750)] {
            for seed in 0..6u64 {
                let pool = Pool::new(1 << 30, 1);
                let m = Arc::new(Metrics::default());
                let key = CacheKey { job: 1, idx: 0, contributor: 1 };
                let c = Cache::new(key, JobCore::new(1), pool.clone(), parts, tokio_locks, false);
                let next = Arc::new(AtomicU64::new(0));
                let reports = 4 * keys / per;
                // Every key comes four times, in reports that begin at any place.
                let starts: Vec<u64> = (0..reports).map(|i| i * per % keys).collect();
                let starts = Arc::new(starts);
                let mut set = tokio::task::JoinSet::new();
                for w in 0..24 {
                    let (c, m, next, starts) = (c.clone(), m.clone(), next.clone(), starts.clone());
                    set.spawn(async move {
                        let mut f = Vec::new();
                        let mut r = Rng(mix(seed << 8 | w));
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= reports {
                                return;
                            }
                            write_keys(&mut f, starts[i as usize], per, 8 + (seed as usize) * 9);
                            let items = decode(&f, 1).unwrap().remove(0).items;
                            let mut work = MapWork::new(c.clone(), items);
                            work.hits(&f, &m).await;
                            if r.chance(10) {
                                tokio::task::yield_now().await;
                            }
                            assert!(matches!(work.misses(&f, &mut None, &m).await, Step::Done));
                        }
                    });
                }
                while let Some(r) = set.join_next().await {
                    r.unwrap();
                }
                let s = m.snapshot();
                let mut d = c.drain().unwrap();
                let mut have = BTreeMap::new();
                let mut last: Option<Vec<u8>> = None;
                while let Some((k, n)) = d.next() {
                    assert!(last.as_deref().is_none_or(|l| l < k), "order or twice");
                    last = Some(k.to_vec());
                    have.insert(k.to_vec(), n);
                }
                assert_eq!(have.len() as u64, keys);
                assert!(have.values().all(|n| *n == 4), "{parts} {tokio_locks} {seed}");
                if seed == 0 {
                    println!("tokio {tokio_locks}, {parts} parts, {keys} keys, {per} per report: {} splits, {:.1} bytes per key", s.splits, pool.peak() as f64 / keys as f64);
                }
                drop((d, c));
                assert_eq!(pool.used(), 0);
            }
        }
    }
}

/// Entries of both widths and any length, in reports of any size, while there is enough memory.
#[tokio::test]
async fn nothing_leaves_a_cache_that_can_grow() {
    for seed in 0..300u64 {
        let pool = Pool::new(1 << 30, 1);
        let m = Metrics::default();
        let key = CacheKey { job: 1, idx: 0, contributor: 1 };
        let c = Cache::new(key, JobCore::new(1), pool.clone(), 1024, false, false);
        let mut r = Rng(mix(seed));
        let (len, wide, keys) = (r.below(60), r.below(101), 1 << (10 + r.below(8)));
        let mut want = std::collections::BTreeSet::new();
        for _ in 0..12 {
            let mut f = FrameBuilder::default();
            let pairs: BTreeMap<Vec<u8>, i64> = (0..1 << r.below(15))
                .map(|_| {
                    let k = mix(r.below(keys)).to_be_bytes().repeat(9)[..8 + len as usize].to_vec();
                    (k, if r.chance(wide) { -1 } else { 1 })
                })
                .collect();
            want.extend(pairs.keys().cloned());
            f.map(0, pairs.iter().map(|(k, n)| (k.as_slice(), *n)));
            let f = f.finish();
            let mut work = MapWork::new(c.clone(), decode(&f, 1).unwrap().remove(0).items);
            work.hits(&f, &m).await;
            assert!(matches!(work.misses(&f, &mut None, &m).await, Step::Done), "seed {seed}");
        }
        assert_eq!(c.drain().unwrap().left(), want.len());
    }
}

/// Sums that begin with 4 bytes and need 8 while many threads add to them.
#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
async fn sums_outgrow_their_entries() {
    let kinds: [&[i64]; 4] = [
        &[1 << 20],
        &[1 << 20, 1, 0, (1 << 20) - 1, 3],
        &[(1 << 20) + 1, (1 << 31) - 1, 1 << 31, 5, (1 << 32) - 1, 1 << 40],
        &[-1, 1, -(1 << 20), 1 << 20, -(1 << 40), (1 << 40) + 7, -(1 << 31), 0],
    ];
    for (cap, keys) in [(1 << 30, 300u64), (1 << 30, 20_000), (32 << 10, 3000)] {
        for (kind, values) in kinds.into_iter().enumerate() {
            let pool = Pool::new(cap, 1);
            let m = Arc::new(Metrics::default());
            let key = CacheKey { job: 1, idx: 0, contributor: 1 };
            let c = Cache::new(key, JobCore::new(1), pool.clone(), 64, false, false);
            let channel = Arc::new(small_channel());
            let next = Arc::new(AtomicU64::new(0));
            let reports = if keys < 1000 { 8000 } else { 400 };
            let mut set = tokio::task::JoinSet::new();
            for _ in 0..24 {
                let (c, m, next, channel) = (c.clone(), m.clone(), next.clone(), channel.clone());
                set.spawn(async move {
                    let mut sums = BTreeMap::new();
                    let mut out: BTreeMap<Vec<u8>, i64> = BTreeMap::new();
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= reports {
                            return (sums, out);
                        }
                        let from = mix(i) % keys;
                        let pairs: Vec<(Vec<u8>, i64)> = (from..keys.min(from + 1000))
                            .map(|k| (format!("key{k}").into_bytes(), values[(mix(i ^ k << 32) % values.len() as u64) as usize]))
                            .collect();
                        for (k, n) in &pairs {
                            *sums.entry(k.clone()).or_insert(0) += n;
                        }
                        let mut f = FrameBuilder::default();
                        f.map(0, pairs.iter().map(|(k, n)| (k.as_slice(), *n)));
                        let f = f.finish();
                        let mut work = MapWork::new(c.clone(), decode(&f, 1).unwrap().remove(0).items);
                        work.hits(&f, &m).await;
                        let mut batch = None;
                        loop {
                            let step = work.misses(&f, &mut batch, &m).await;
                            if let Some(mut b) = batch.take() {
                                while let Some((k, n)) = b.next() {
                                    *out.entry(k.to_vec()).or_insert(0) += n;
                                }
                            }
                            if matches!(step, Step::Done) {
                                break;
                            }
                            batch = channel.reserve(&c).await;
                        }
                    }
                });
            }
            let (mut want, mut have) = (BTreeMap::new(), BTreeMap::new());
            while let Some(r) = set.join_next().await {
                let (sums, out) = r.unwrap();
                sums.into_iter().for_each(|(k, n)| *want.entry(k).or_insert(0i64) += n);
                out.into_iter().for_each(|(k, n)| *have.entry(k).or_insert(0i64) += n);
            }
            let mut d = c.drain().unwrap();
            while let Some((k, n)) = d.next() {
                *have.entry(k.to_vec()).or_insert(0) += n;
            }
            assert_eq!(have, want, "kind {kind}, {keys} keys");
            println!("kind {kind}, {keys} keys, {cap} bytes: {:?}", m.snapshot());
            drop((d, c));
            assert_eq!(pool.used(), 0);
        }
    }
}

fn small_channel() -> Channel {
    Channel::new(&Config::new(database("none"), 32 << 20))
}

/// Small steps bring sums to 2^31 and more in entries of 4 bytes, up to 2^20 above it. Those that
/// move to the parts of the next level then become wide there.
#[tokio::test]
async fn sums_just_above_31_bits_can_move() {
    for (keys, len) in [(2_000_u64, 8_usize), (2_600, 4), (900, 40), (120_000, 8)] {
        let pool = Pool::new(1 << 30, 1);
        let m = Metrics::default();
        let key = CacheKey { job: 1, idx: 0, contributor: 1 };
        let c = Cache::new(key, JobCore::new(1), pool.clone(), 1024, false, false);
        let mut want = BTreeMap::new();
        for (from, n) in [(0, i64::from(i32::MAX)), (0, 1), (keys, 1), (2 * keys, 1)] {
            let pairs: BTreeMap<Vec<u8>, i64> = (from..from + keys)
                .map(|i| (mix(i + 1).to_be_bytes().repeat(5)[..len].to_vec(), n))
                .collect();
            for (k, n) in &pairs {
                *want.entry(k.clone()).or_insert(0) += n;
            }
            let mut f = FrameBuilder::default();
            f.map(0, pairs.iter().map(|(k, n)| (k.as_slice(), *n)));
            let f = f.finish();
            let mut work = MapWork::new(c.clone(), decode(&f, 1).unwrap().remove(0).items);
            work.hits(&f, &m).await;
            assert!(matches!(work.misses(&f, &mut None, &m).await, Step::Done));
        }
        println!("{keys} keys of {len} bytes: {} splits", m.snapshot().splits);
        let mut d = c.drain().unwrap();
        let mut have = BTreeMap::new();
        while let Some((k, n)) = d.next() {
            have.insert(k.to_vec(), n);
        }
        assert!(have == want);
    }
}
