//! Needs MariaDB like `exact.rs`. Jobs of all sizes share little memory, and what they leave behind is
//! compared with sums that the tests add up on their own.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use spider_map_aggregator::config::Config;
use spider_map_aggregator::db;
use spider_map_aggregator::map::FrameBuilder;
use spider_map_aggregator::result::{MapResult, Outcome, PairOrder};
use spider_map_aggregator::store::{JobMaps, MapStore, Refusal};
use spider_map_aggregator::testkit::{Rng, database, mix, rows, write_keys};
use spider_map_aggregator::writer::Event;
use sqlx::{Executor, MySqlConnection};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::task::JoinSet;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;

type Sums = BTreeMap<Vec<u8>, i128>;

const SPIDER: &[&str] = &[
    "CREATE TABLE sessions (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY)",
    "CREATE TABLE storage_fence (id BIGINT UNSIGNED NOT NULL PRIMARY KEY, session_id BIGINT \
     UNSIGNED NOT NULL)",
    "CREATE TABLE jobs (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, state \
     ENUM('Ready','Running','CommitReady','CleanupReady','Succeeded','Failed','Cancelled',\
     'BlockingOnChildren') NOT NULL DEFAULT 'Ready', parent_id BIGINT UNSIGNED DEFAULT NULL, \
     root_id BIGINT UNSIGNED DEFAULT NULL, INDEX (state), INDEX (parent_id))",
];

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(default)
}

async fn start(c: &Config) -> (Arc<MapStore>, UnboundedReceiver<Event>, MySqlConnection) {
    db::recreate(&c.database).await.unwrap();
    let mut k = db::connect(&c.database, c.database.port, false).await.unwrap();
    for s in SPIDER.iter().chain(db::SCHEMA) {
        k.execute(*s).await.unwrap();
    }
    k.execute("INSERT INTO storage_fence VALUES (0, 1)").await.unwrap();
    let (s, e) = MapStore::start(c.clone(), 1, 0, CancellationToken::new()).await.unwrap();
    s.purge().await.unwrap();
    (s, e, k)
}

/// A job, all reports of its tasks, and what its maps are in the end.
struct Work {
    job: Arc<JobMaps>,
    results: Vec<MapResult>,
    reports: Vec<Vec<u8>>,
    sums: Vec<Sums>,
}

fn random_result(r: &mut Rng) -> MapResult {
    let by = [PairOrder::KeyAscending, PairOrder::ValueDescending][r.below(2) as usize];
    let n = [1, 2, 17, 1024][r.below(4) as usize];
    match r.below(5) {
        0 => MapResult::AllPairs,
        1 | 2 => MapResult::KeyCount,
        _ => MapResult::Top { n: n.try_into().unwrap(), by },
    }
}

/// `keys` different keys at most in each map, and up to `pairs` pairs in the map of a report.
async fn work(
    s: &Arc<MapStore>,
    k: &mut MySqlConnection,
    r: &mut Rng,
    results: Vec<MapResult>,
    tasks: u64,
    keys: u64,
    pairs: u64,
) -> Work {
    let id = k.execute("INSERT INTO jobs (state) VALUES ('Running')").await.unwrap().last_insert_id();
    let mut sums = vec![Sums::new(); results.len()];
    let mut reports = Vec::new();
    let long = r.chance(20);
    for _ in 0..tasks {
        let mut f = FrameBuilder::default();
        let mut left = s.config.max_report() as i64 - 1000;
        for (i, sums) in sums.iter_mut().enumerate() {
            if r.chance(10) {
                continue;
            }
            let mut map = BTreeMap::new();
            let n = if r.chance(80) { pairs } else { r.below(pairs + 1) };
            for _ in 0..n {
                let x = mix(id << 32 ^ r.below(keys));
                // Many keys are the beginning of another one, or differ only in zeros at the end.
                let mut key = x.to_be_bytes()[..4 + (x % 5) as usize].to_vec();
                key.resize(key.len() + (x >> 8 & 3) as usize, 0);
                if long {
                    key.splice(0..0, vec![b'l'; (x >> 12 & 0xff) as usize * 3]);
                }
                let n = match r.below(12) {
                    0 => 0,
                    1 => -(r.below(4) as i64),
                    2 => (r.next() >> 24) as i64 - (1 << 39),
                    3 => i64::from(u32::MAX >> 1) - r.below(3) as i64,
                    _ => 1,
                };
                left -= 1010;
                if left < 0 {
                    break;
                }
                left += 1000 - key.len() as i64;
                map.insert(key, n);
            }
            for (k, n) in &map {
                *sums.entry(k.clone()).or_default() += i128::from(*n);
            }
            f.map(i as u16, map.iter().map(|(k, n)| (&k[..], *n)));
        }
        reports.push(f.finish());
    }
    let maps = (0..results.len()).map(|i| (id, i as u16)).collect();
    let job = s.job_with_results(id, maps, results.clone(), tasks);
    Work { job, results, reports, sums }
}

async fn report(s: &Arc<MapStore>, j: &Arc<JobMaps>, f: &[u8]) {
    let p = loop {
        match s.prepare(j, f).await {
            Err(Refusal::Busy) => sleep(Duration::from_millis(2)).await,
            p => break p.unwrap(),
        }
    };
    p.raise().unwrap().apply().await;
}

/// What the sums leave behind for `result`, by sorting all of them.
fn expected(result: MapResult, sums: &Sums) -> Option<Outcome> {
    let mut all: Vec<_> = sums.iter().map(|(k, n)| (k.clone(), *n)).collect();
    match result {
        MapResult::AllPairs => None,
        MapResult::KeyCount => Some(Outcome::KeyCount(all.len() as u64)),
        MapResult::Top { n, by } => {
            let mut n = n.get() as usize;
            if by == PairOrder::ValueDescending {
                all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            } else {
                n += 1;
            }
            all.truncate(n);
            Some(Outcome::Top(all))
        }
    }
}

/// Every map is an outcome without rows, or has all of its rows. Returns how many are outcomes. Rows
/// of the jobs `cancelled` may still come.
async fn check(c: &Config, all: &[Work], cancelled: &[u64]) -> (usize, usize) {
    let mut stored: BTreeMap<(u64, u16), Sums> = BTreeMap::new();
    for ((job, idx, k, by), n) in rows(&c.database, "unique_counts").await.unwrap() {
        assert_eq!(job, by);
        if cancelled.contains(&job) {
            continue;
        }
        *stored.entry((job, idx)).or_default().entry(k).or_default() += i128::from(n);
    }
    let (mut outcomes, mut evicted) = (0, 0);
    for w in all {
        let id = w.job.core.id;
        for (i, (result, sums)) in w.results.iter().zip(&w.sums).enumerate() {
            let map = (id, i as u16);
            let rows = stored.remove(&map).unwrap_or_default();
            let what = format!("map {map:?}, {result:?}, {} keys", sums.len());
            if let Some((_, have)) = w.job.outcomes().iter().find(|o| o.0 == map) {
                assert!(rows.is_empty(), "{what}: an outcome and {} rows", rows.len());
                assert!(Some(have) == expected(*result, sums).as_ref(), "{what}: wrong outcome");
                outcomes += 1;
            } else {
                assert!(rows == *sums, "{what}: {} rows", rows.len());
                evicted += usize::from(*result != MapResult::AllPairs);
            }
        }
    }
    assert!(stored.is_empty(), "rows of other maps: {:?}", stored.keys());
    (outcomes, evicted)
}

async fn all_stored(e: &mut UnboundedReceiver<Event>, all: &[Work]) {
    let mut left: Vec<_> = all.iter().map(|w| w.job.core.id).collect();
    while !left.is_empty() {
        match tokio::time::timeout(Duration::from_secs(120), e.recv()).await {
            Ok(Some(Event::Stored(id))) => {
                let at = left.iter().position(|x| *x == id).expect("stored twice");
                left.swap_remove(at);
            }
            Ok(Some(Event::Refused(id, why))) => panic!("job {id}: {why}"),
            Ok(Some(Event::Fatal(why))) => panic!("{why}"),
            Ok(None) => panic!("the store is gone"),
            Err(_) => panic!("jobs {left:?} hang"),
        }
    }
}

async fn is_free(s: &MapStore) {
    let begin = Instant::now();
    while s.pool.used() != 0 || s.pool.open_caches() != 0 {
        assert!(begin.elapsed() < Duration::from_secs(10), "{} bytes are left", s.pool.used());
        sleep(Duration::from_millis(5)).await;
    }
    let (small, large, _) = s.free_report_memory();
    assert_eq!((small, large), (s.config.small_report_bytes, s.config.large_report_bytes));
}

/// One or two large jobs, or none, among many small ones.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn random_jobs_share_eight_mebibytes() {
    let seed = number("SEED", 0);
    for seed in seed..seed + number("SEEDS", 24) {
        let mut r = Rng(mix(seed));
        let mut c = Config::new(database("shared_random"), 8 << 20);
        assert!(c.limit() <= 8 << 20);
        c.slots = None;
        c.evicted_rows_per_second = 2_000_000;
        if r.chance(30) {
            c.cache_bytes = 256 << 10 << r.below(4);
        }
        let (s, mut e, mut k) = start(&c).await;
        let large = seed % 3;
        let mut all = Vec::new();
        for _ in 0..large {
            let results = vec![random_result(&mut r), MapResult::KeyCount];
            let keys = [20_000, 60_000, 400_000][r.below(3) as usize];
            all.push(work(&s, &mut k, &mut r, results, 40, keys, 4000).await);
        }
        for _ in 0..40 + r.below(60) {
            let results = (0..1 + r.below(4)).map(|_| random_result(&mut r)).collect();
            let (tasks, keys) = (1 + r.below(6), [1, 40, 1000][r.below(3) as usize]);
            let pairs = 1 + r.below(300);
            all.push(work(&s, &mut k, &mut r, results, tasks, keys, pairs).await);
        }
        let mut todo: Vec<_> = all
            .iter_mut()
            .flat_map(|w| std::mem::take(&mut w.reports).into_iter().map(|f| (w.job.clone(), f)))
            .collect();
        for i in (1..todo.len()).rev() {
            todo.swap(i, r.below(i as u64 + 1) as usize);
        }
        let todo = Arc::new(parking_lot::Mutex::new(todo));
        let mut set = JoinSet::new();
        for _ in 0..16 {
            let (s, todo) = (s.clone(), todo.clone());
            set.spawn(async move {
                loop {
                    let Some((j, f)) = todo.lock().pop() else { return };
                    report(&s, &j, &f).await;
                }
            });
        }
        set.join_all().await;
        all_stored(&mut e, &all).await;
        let (outcomes, evicted) = check(&c, &all, &[]).await;
        println!(
            "seed {seed}: {large} large of {} jobs, {outcomes} outcomes in memory, {evicted} stored, \
             peak {} of {}",
            all.len(),
            s.pool.peak(),
            s.pool.cap()
        );
        assert!(s.pool.peak() <= s.pool.cap());
        drop(all);
        is_free(&s).await;
        s.stop().await;
    }
}

/// The last reports of a job that has given nothing back yet come while others take its memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn memory_is_taken_back_in_the_last_moment() {
    let mut c = Config::new(database("shared_last"), 8 << 20);
    (c.slots, c.cache_bytes) = (None, 2 << 20);
    c.evicted_rows_per_second = 5_000_000;
    let (s, mut e, mut k) = start(&c).await;
    let mut r = Rng(mix(number("SEED", 0) ^ 0x1a57));
    let mut ways = BTreeMap::new();
    for round in 0..number("SEEDS", 30) {
        let results = vec![random_result(&mut r), MapResult::KeyCount];
        let idle = work(&s, &mut k, &mut r, results, 10, [20_000, 60_000, 400_000][round as usize % 3], 3000).await;
        for f in &idle.reports[..8] {
            report(&s, &idle.job, f).await;
        }
        let early = idle.job.core.wrote_early.load(std::sync::atomic::Ordering::SeqCst);
        if round < 3 {
            println!("{} of {} bytes", idle.job.cache_bytes(), s.pool.cap());
        }
        let others = work(&s, &mut k, &mut r, vec![MapResult::KeyCount; 2], 24, 300_000, 3000).await;
        let mut set = JoinSet::new();
        for part in others.reports.chunks(6) {
            let (s, j, part) = (s.clone(), others.job.clone(), part.to_vec());
            set.spawn(async move {
                for f in part {
                    report(&s, &j, &f).await;
                }
            });
        }
        let pause = Duration::from_micros(r.below(400_000));
        for f in &idle.reports[8..] {
            let (s, j, f) = (s.clone(), idle.job.clone(), f.clone());
            set.spawn(async move {
                sleep(pause).await;
                report(&s, &j, &f).await;
            });
        }
        set.join_all().await;
        let all = [idle, others];
        all_stored(&mut e, &all).await;
        check(&c, &all, &[]).await;
        let way = match (early, all[0].job.outcomes().len()) {
            (true, _) => "evicted before",
            (false, 0) => "evicted at the end",
            (false, 1) if all[0].results[0] != MapResult::AllPairs => "one map evicted",
            (false, _) => "not evicted",
        };
        *ways.entry(way).or_insert(0) += 1;
        drop(all);
        k.execute("DELETE FROM unique_counts").await.unwrap();
        assert!(s.pool.peak() <= s.pool.cap(), "round {round}");
    }
    println!("{ways:?}");
    assert!(ways.contains_key("evicted at the end") && ways.contains_key("not evicted"));
    is_free(&s).await;
    s.stop().await;
}

/// The last task of a job ends without pairs just when the job gives memory back. What left the
/// cache in this moment must not be missing.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn a_job_ends_while_it_gives_memory_back() {
    let mut c = Config::new(database("shared_end"), 8 << 20);
    (c.slots, c.cache_bytes) = (None, 2 << 20);
    c.evicted_rows_per_second = 5_000_000;
    let (s, mut e, mut k) = start(&c).await;
    let mut r = Rng(mix(number("SEED", 0) ^ 0xe4d));
    let mut ways = [0, 0];
    let mut cancelled = Vec::new();
    for round in 0..number("ROUNDS", 150) {
        let mut idle = work(&s, &mut k, &mut r, vec![MapResult::KeyCount], 5, 1 << 30, 9000).await;
        // A task without pairs beside those of `work`.
        let id = idle.job.core.id;
        idle.job = s.job_with_results(id, vec![(id, 0)], idle.results.clone(), 6);
        for f in &idle.reports {
            report(&s, &idle.job, f).await;
        }
        let is_early = idle.job.core.wrote_early.load(std::sync::atomic::Ordering::SeqCst);
        let other = work(&s, &mut k, &mut r, vec![MapResult::KeyCount; 2], 12, 1 << 30, 4000).await;
        let mut set = JoinSet::new();
        for f in other.reports.clone() {
            let (s, j) = (s.clone(), other.job.clone());
            set.spawn(async move {
                if let Ok(p) = s.prepare(&j, &f).await {
                    if let Ok(p) = p.raise() {
                        p.apply().await;
                    }
                }
            });
        }
        let (begin, wait) = (Instant::now(), Duration::from_millis(r.below(400)));
        while !idle.job.core.wrote_early.load(std::sync::atomic::Ordering::SeqCst)
            && begin.elapsed() < wait
        {
            std::hint::spin_loop();
        }
        report(&s, &idle.job, b"").await;
        let all = [idle];
        s.cancel(&other.job);
        cancelled.push(other.job.core.id);
        set.shutdown().await;
        loop {
            match tokio::time::timeout(Duration::from_secs(60), e.recv()).await {
                Ok(Some(Event::Stored(x))) if x == id => break,
                Ok(Some(Event::Stored(_))) => {}
                _ => panic!("round {round}: job {id} hangs"),
            }
        }
        if !is_early {
            if round < 3 {
                println!("{:?}", begin.elapsed());
            }
            ways[usize::from(all[0].job.outcomes().is_empty())] += 1;
        }
        check(&c, &all, &cancelled).await;
        let sql = format!("DELETE FROM unique_counts WHERE job_id = {id}");
        k.execute(sql.as_str()).await.unwrap();
        k.execute("DELETE FROM unique_counts WHERE job_id % 2 = 0 LIMIT 100000").await.unwrap();
    }
    println!("{} jobs in memory, {} evicted at the end", ways[0], ways[1]);
    assert!(ways[0] > 0 && ways[1] > 0);
    is_free(&s).await;
    s.stop().await;
}

/// Many execution managers bring large reports of a job whose keys are all new, more than may wait.
/// Another job with reports of the same size must go on. Compares it with a store in which all may
/// wait.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn a_job_with_large_reports_goes_on_beside_a_larger_one() {
    const REPORTS: u64 = 10;
    let limit = Duration::from_secs(number("MOST_SECONDS", 40));
    let mut done = Vec::new();
    for all_may_wait in [true, false] {
        let mut c = Config::new(database("shared_fair"), 8 << 20);
        c.slots = None;
        if all_may_wait {
            c.waiting_report_bytes = 1 << 34;
        }
        let (s, _e, mut k) = start(&c).await;
        let mut jobs = Vec::new();
        for _ in 0..2 {
            let r = k.execute("INSERT INTO jobs (state) VALUES ('Running')").await.unwrap();
            let id = r.last_insert_id();
            jobs.push(s.job(id, vec![(id, 0)], 1 << 40));
        }
        let mut set = JoinSet::new();
        for n in 0..number("MANAGERS", 100) {
            let (s, j) = (s.clone(), jobs[0].clone());
            set.spawn(async move {
                for i in 0.. {
                    let mut f = Vec::new();
                    write_keys(&mut f, (n << 32 | i) * 14_000, 14_000, 20);
                    retry(&s, &j, &f, n ^ i << 20).await;
                }
            });
        }
        sleep(Duration::from_secs(5)).await;
        let mut f = Vec::new();
        write_keys(&mut f, 1 << 50, 14_000, 20);
        let (begin, before) = (Instant::now(), s.metrics.snapshot().reports);
        let mut n = 0;
        while n < REPORTS {
            let left = limit.saturating_sub(begin.elapsed());
            if tokio::time::timeout(left, retry(&s, &jobs[1], &f, n << 40)).await.is_err() {
                break;
            }
            n += 1;
        }
        println!(
            "all may wait: {all_may_wait}: {n} reports in {:?}, and {} of the large job",
            begin.elapsed(),
            s.metrics.snapshot().reports - before - n
        );
        done.push(n);
        set.shutdown().await;
        jobs.iter().for_each(|j| s.cancel(j));
        s.stop().await;
    }
    assert_eq!(done, [REPORTS; 2]);
}

/// Repeats a report like an execution manager, whose pause doubles up to a second.
async fn retry(s: &Arc<MapStore>, j: &Arc<JobMaps>, f: &[u8], seed: u64) {
    let (mut r, mut pause) = (Rng(mix(seed)), 100);
    let p = loop {
        match s.prepare(j, f).await {
            Err(Refusal::Busy) => sleep(Duration::from_millis(pause + r.below(21))).await,
            p => break p.unwrap(),
        }
        pause = (2 * pause).min(1000);
    };
    p.raise().unwrap().apply().await;
}
