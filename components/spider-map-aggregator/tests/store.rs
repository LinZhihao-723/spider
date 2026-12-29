//! Needs MariaDB like `exact.rs`. The store alone, with tables like those of Spider's storage.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use spider_map_aggregator::config::{Broken, Config};
use spider_map_aggregator::db::{self, DbError};
use spider_map_aggregator::job::MapId;
use spider_map_aggregator::map::FrameBuilder;
use spider_map_aggregator::proxy::{Gate, gate};
use spider_map_aggregator::result::{MapResult, Outcome, PairOrder};
use spider_map_aggregator::store::{JobMaps, MapStore, RaiseError, Refusal};
use spider_map_aggregator::testkit::{Rng, database, mix, rows, write_keys};
use spider_map_aggregator::writer::Event;
use sqlx::{Connection, Executor, MySqlConnection, Row};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;

type Events = UnboundedReceiver<Event>;

const SOON: Duration = Duration::from_secs(20);

const SPIDER: &[&str] = &[
    "CREATE TABLE sessions (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY)",
    "CREATE TABLE storage_fence (id BIGINT UNSIGNED NOT NULL PRIMARY KEY, session_id BIGINT \
     UNSIGNED NOT NULL)",
    "CREATE TABLE jobs (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, state \
     ENUM('Ready','Running','CommitReady','CleanupReady','Succeeded','Failed','Cancelled',\
     'BlockingOnChildren') NOT NULL DEFAULT 'Ready', parent_id BIGINT UNSIGNED DEFAULT NULL, \
     root_id BIGINT UNSIGNED DEFAULT NULL, INDEX (state), INDEX (parent_id))",
];

async fn config(name: &str, limit: usize) -> (Config, MySqlConnection) {
    let c = Config::new(database(name), limit);
    db::recreate(&c.database).await.unwrap();
    let mut k = db::connect(&c.database, c.database.port, false).await.unwrap();
    for s in SPIDER.iter().chain(db::SCHEMA) {
        k.execute(*s).await.unwrap();
    }
    (c, k)
}

async fn new_session(k: &mut MySqlConnection, fence: u64) -> u64 {
    let s = k.execute("INSERT INTO sessions VALUES ()").await.unwrap().last_insert_id();
    let sql = format!(
        "INSERT INTO storage_fence VALUES ({fence}, {s}) ON DUPLICATE KEY UPDATE session_id = {s}"
    );
    k.execute(sql.as_str()).await.unwrap();
    s
}

async fn start(c: &Config, k: &mut MySqlConnection, fence: u64) -> (Arc<MapStore>, Events) {
    let session = new_session(k, fence).await;
    MapStore::start(c.clone(), session, fence, CancellationToken::new()).await.unwrap()
}

async fn insert_job(
    k: &mut MySqlConnection,
    state: &str,
    maps: u16,
    parent: Option<(u64, u64)>,
) -> u64 {
    let null = |x: Option<u64>| x.map_or("NULL".into(), |x| x.to_string());
    let (p, r) = (null(parent.map(|p| p.0)), null(parent.map(|p| p.1)));
    let sql = format!("INSERT INTO jobs (state, parent_id, root_id) VALUES ('{state}', {p}, {r})");
    let id = k.execute(sql.as_str()).await.unwrap().last_insert_id();
    for i in 0..maps {
        let sql = format!(
            "INSERT INTO aggregators (job_id, idx, operation, value_type, is_final) VALUES ({id}, \
             {i}, 'map_sum', 'int64', 0)"
        );
        k.execute(sql.as_str()).await.unwrap();
    }
    id
}

fn frame(maps: &[(u16, &[(&[u8], i64)])]) -> Vec<u8> {
    let mut f = FrameBuilder::default();
    for (i, pairs) in maps {
        f.map(*i, pairs.iter().copied());
    }
    f.finish()
}

fn unique(from: u64, n: u64) -> Vec<u8> {
    let mut f = Vec::new();
    write_keys(&mut f, from, n, 20);
    f
}

async fn report(s: &Arc<MapStore>, j: &Arc<JobMaps>, f: &[u8]) {
    let p = loop {
        match s.prepare(j, f).await {
            Err(Refusal::Busy) => sleep(Duration::from_millis(1)).await,
            p => break p.unwrap(),
        }
    };
    p.raise().unwrap().apply().await;
}

async fn stored(e: &mut Events) -> u64 {
    match timeout(SOON, e.recv()).await.expect("no event") {
        Some(Event::Stored(id)) => id,
        Some(Event::Refused(id, why)) => panic!("job {id}: {why}"),
        Some(Event::Fatal(why)) => panic!("{why}"),
        None => panic!("the store is gone"),
    }
}

async fn fatal(e: &mut Events) -> String {
    loop {
        match timeout(SOON, e.recv()).await.expect("no event") {
            Some(Event::Fatal(why)) => return why,
            Some(_) => {}
            None => panic!("the store is gone"),
        }
    }
}

/// Reports are applied and memory is free again.
async fn is_free(s: &MapStore) {
    let c = &s.config;
    let want = (c.small_report_bytes, c.large_report_bytes, c.large_report_bytes / 2, 0);
    let have = || {
        let m = s.free_report_memory();
        (m.0, m.1, m.2, s.pool.used())
    };
    for _ in 0..200 {
        if have() == want {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("{:?} instead of {want:?}", have());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn services_with_their_own_fences() {
    let (c, mut k) = config("store_fence", 32 << 20).await;
    let mut a = start(&c, &mut k, 7).await;
    let mut b = start(&c, &mut k, u64::MAX).await;
    a.0.purge().await.unwrap();
    b.0.purge().await.unwrap();
    for (s, e) in [&mut a, &mut b] {
        let id = insert_job(&mut k, "Running", 1, None).await;
        let j = s.job(id, vec![(id, 0)], 1);
        report(s, &j, &unique(0, 100)).await;
        assert_eq!(stored(e).await, id);
    }
    assert_eq!(rows(&c.database, "unique_counts").await.unwrap().len(), 200);
    let batches = "SELECT COUNT(DISTINCT session_id) FROM unique_count_batches";
    let sessions = async |k: &mut MySqlConnection| -> i64 { k.fetch_one(batches).await.unwrap().get(0) };
    assert_eq!(sessions(&mut k).await, 2);

    // A newer session with the first fence. The second service goes on.
    let new = start(&c, &mut k, 7).await;
    let id = insert_job(&mut k, "Running", 1, None).await;
    let j = a.0.job(id, vec![(id, 0)], 1);
    report(&a.0, &j, &unique(0, 100)).await;
    let why = fatal(&mut a.1).await;
    assert!(why.contains(&format!("session {} took over", new.0.session)), "{why}");
    assert_eq!(a.0.fatal(), Some(&why));
    assert_eq!(a.0.prepare(&j, b"").await.err(), Some(Refusal::Stopped));
    timeout(SOON, a.0.stop()).await.expect("doesn't stop");
    let j = b.0.job(id, vec![(id, 0)], 1);
    report(&b.0, &j, &unique(0, 50)).await;
    assert_eq!(stored(&mut b.1).await, id);
    let r = rows(&c.database, "unique_counts").await.unwrap();
    assert!(r.len() == 250 && r.values().all(|n| *n == 1), "{}", r.len());
    assert_eq!(sessions(&mut k).await, 3);
    assert!(b.0.fatal().is_none() && new.0.fatal().is_none());
    b.0.stop().await;
    new.0.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_missing_fence_stops_the_store() {
    let (c, mut k) = config("store_nofence", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 3).await;
    k.execute("DELETE FROM storage_fence").await.unwrap();
    let id = insert_job(&mut k, "Running", 1, None).await;
    let j = s.job(id, vec![(id, 0)], 1);
    report(&s, &j, &unique(0, 10)).await;
    assert!(fatal(&mut e).await.contains("no fence"));
    assert!(matches!(timeout(SOON, s.purge()).await.unwrap(), Err(DbError::Stopped)));
}

/// Which rows stay after a restart: those of jobs that aren't running any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn purge_deletes_what_running_jobs_wrote() {
    for broken in [None, Some(Broken::OldRowsKept), Some(Broken::DeletesWholeMap)] {
        let (mut c, mut k) = config("store_purge", 32 << 20).await;
        (c.delete_range, c.broken) = (3, broken);
        let k = &mut k;
        let running = insert_job(k, "Running", 2, None).await;
        insert_job(k, "Running", 1, None).await;
        let commit = insert_job(k, "CommitReady", 1, None).await;
        let over = insert_job(k, "Succeeded", 1, None).await;
        let root = insert_job(k, "BlockingOnChildren", 1, None).await;
        let child = insert_job(k, "BlockingOnChildren", 1, Some((root, root))).await;
        let sibling = insert_job(k, "Succeeded", 1, Some((root, root))).await;
        let leaf = insert_job(k, "Running", 1, Some((child, root))).await;
        let done = insert_job(k, "Succeeded", 0, Some((child, root))).await;
        let cleanup = insert_job(k, "CleanupReady", 1, None).await;
        let below = insert_job(k, "Succeeded", 1, Some((cleanup, cleanup))).await;
        let list: &[(MapId, u64)] = &[
            ((running, 0), running),
            ((running, 1), running),
            ((commit, 0), commit),
            ((over, 0), over),
            ((root, 0), root),
            ((root, 0), child),
            ((root, 0), sibling),
            ((root, 0), leaf),
            ((root, 0), done),
            ((child, 0), child),
            ((child, 0), leaf),
            ((sibling, 0), sibling),
            ((leaf, 0), leaf),
            ((cleanup, 0), cleanup),
            ((below, 0), below),
        ];
        let mut sql = String::from("INSERT INTO unique_counts VALUES ");
        for ((job, idx), by) in list {
            for i in 0..10 {
                sql += &format!("({job},{idx},'key{i}',{by},1),");
            }
        }
        k.execute(sql.trim_end_matches(',')).await.unwrap();
        let hooked = Arc::new(AtomicU64::new(0));
        let h = hooked.clone();
        c.hook = Some(Arc::new(move |step| {
            (step == "delete:before-commit" && h.fetch_add(1, SeqCst) < 5)
                .then(|| Box::pin(sleep(Duration::from_millis(30))) as _)
        }));
        let (s, _e) = start(&c, k, 5).await;
        s.purge().await.unwrap();
        let left = rows(&c.database, "unique_counts").await.unwrap();
        let has = |map: MapId, by: u64| {
            let of = left.keys().filter(|r| (r.0, r.1) == map && r.3 == by).count();
            assert!(of == 0 || of == 10 || map.0 == cleanup || map.0 == below, "{of} of 10");
            of > 0
        };
        let gone: Vec<_> =
            list.iter().filter(|(m, by)| [running, leaf].contains(by) && !has(*m, *by)).collect();
        let kept = list
            .iter()
            .filter(|(m, by)| ![running, leaf, cleanup, below].contains(by) && has(*m, *by))
            .count();
        match broken {
            None => assert_eq!((gone.len(), kept), (5, 8)),
            Some(Broken::OldRowsKept) => assert_eq!((gone.len(), kept), (0, 8)),
            _ => assert_eq!((gone.len(), kept), (5, 3)),
        }
        s.clean().await;
        let left = rows(&c.database, "unique_counts").await.unwrap();
        assert!(!left.keys().any(|r| r.0 == cleanup || r.0 == below));
        assert!(matches!(s.purge().await, Err(DbError::Corrupt(_))));
        s.stop().await;
    }
}

/// The store stops while a purge can't reach the database.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn stop_while_old_rows_are_deleted() {
    for mode in [Gate::Paused, Gate::Down] {
        let (mut c, mut k) = config("store_purge_stop", 32 << 20).await;
        let id = insert_job(&mut k, "Running", 1, None).await;
        let sql = format!("INSERT INTO unique_counts VALUES ({id}, 0, 'a', {id}, 1)");
        k.execute(sql.as_str()).await.unwrap();
        let (port, g) = gate(c.database.port).await;
        c.database.port = port;
        let g = Arc::new(g);
        let h = g.clone();
        c.hook = Some(Arc::new(move |step| {
            if step == "start:searched" {
                h.send(mode).unwrap();
            }
            None
        }));
        let (s, _e) = start(&c, &mut k, 0).await;
        let x = s.clone();
        let purge = tokio::spawn(async move { x.purge().await });
        sleep(Duration::from_millis(500)).await;
        assert!(!purge.is_finished());
        timeout(SOON, s.stop()).await.expect("doesn't stop");
        assert!(matches!(purge.await.unwrap(), Err(DbError::Stopped)));
        assert!(s.fatal().is_none());
        assert_eq!(timeout(SOON, s.clean()).await.expect("waits"), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_job_with_empty_maps_is_stored() {
    let (c, mut k) = config("store_empty", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    s.purge().await.unwrap();
    let no_pairs = frame(&[(1, &[])]);
    for frames in [vec![b"".to_vec(); 3], vec![no_pairs.clone(), b"".to_vec(), no_pairs, vec![0, 0]]] {
        let id = insert_job(&mut k, "Running", 2, None).await;
        let j = s.job(id, vec![(id, 0), (id, 1)], frames.len() as u64);
        for (i, f) in frames.iter().enumerate() {
            assert!(timeout(Duration::from_millis(20), e.recv()).await.is_err(), "after {i}");
            report(&s, &j, f).await;
        }
        assert_eq!(stored(&mut e).await, id);
        assert!(timeout(Duration::from_millis(100), e.recv()).await.is_err(), "a second event");
        let late = s.prepare(&j, b"").await.unwrap();
        assert_eq!(late.raise().err(), Some(RaiseError::Over));
    }
    assert!(rows(&c.database, "unique_counts").await.unwrap().is_empty());
    is_free(&s).await;
    s.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_cache_is_made_for_its_first_report() {
    let (c, mut k) = config("store_first", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    let id = insert_job(&mut k, "Running", 100, None).await;
    let j = s.job(id, (0..100).map(|i| (id, i)).collect(), 3);
    assert_eq!(s.pool.open_caches(), 0);
    report(&s, &j, &frame(&[(7, &[(b"a", 1)])])).await;
    assert_eq!(s.pool.open_caches(), 1);
    let f = frame(&[(99, &[(b"zero", 0)]), (7, &[(b"a", 2)])]);
    assert_eq!(s.prepare(&j, &f).await.unwrap().indices().collect::<Vec<_>>(), [99, 7]);
    assert_eq!(s.pool.open_caches(), 1);
    report(&s, &j, &f).await;
    assert_eq!(s.pool.open_caches(), 2);
    report(&s, &j, b"").await;
    assert_eq!(stored(&mut e).await, id);
    let r = rows(&c.database, "unique_counts").await.unwrap();
    let want = [((id, 7, b"a".to_vec(), id), 3), ((id, 99, b"zero".to_vec(), id), 0)];
    assert_eq!(r, want.into_iter().collect());
    drop(j);
    is_free(&s).await;
    assert_eq!(s.pool.open_caches(), 0);
    s.stop().await;
}

/// Only pairs that nobody else adds to, and that were never stored, become an outcome in memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn outcomes_or_all_pairs() {
    let (c, mut k) = config("store_outcomes", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    s.purge().await.unwrap();
    let parent = insert_job(&mut k, "BlockingOnChildren", 1, None).await;
    let top = |n: u64, by| MapResult::Top { n: n.try_into().unwrap(), by };
    let results = vec![
        MapResult::KeyCount,
        MapResult::KeyCount,
        top(2, PairOrder::ValueDescending),
        top(1, PairOrder::KeyAscending),
        MapResult::AllPairs,
        top(5, PairOrder::ValueDescending),
    ];
    let pairs: &[(&[u8], i64)] = &[(b"b", 1), (b"a", 1), (b"c", 0)];
    let f = frame(&[(0, pairs), (1, pairs), (2, pairs), (3, pairs), (4, pairs)]);
    for keeps_pairs in [false, true] {
        let id = insert_job(&mut k, "Running", 5, Some((parent, parent))).await;
        let maps = vec![(parent, 0), (id, 0), (id, 1), (id, 2), (id, 3), (id, 4)];
        let j = s.job_with_results(id, maps, results.clone(), 2);
        report(&s, &j, &f).await;
        if keeps_pairs {
            j.keep_pairs();
        }
        report(&s, &j, &f).await;
        assert_eq!(stored(&mut e).await, id);
        let rows = rows(&c.database, "unique_counts").await.unwrap();
        let count = |job, idx| rows.keys().filter(|r| (r.0, r.1, r.3) == (job, idx, id)).count();
        assert_eq!((count(parent, 0), count(id, 3), count(id, 4)), (3, 3, 0));
        let pair = |k: &[u8], n| (k.to_vec(), n);
        let want = [
            ((id, 0), Outcome::KeyCount(3)),
            ((id, 1), Outcome::Top(vec![pair(b"a", 2), pair(b"b", 2)])),
            ((id, 2), Outcome::Top(vec![pair(b"a", 2), pair(b"b", 2)])),
            ((id, 4), Outcome::Top(vec![])),
        ];
        if keeps_pairs {
            assert_eq!(j.outcomes(), []);
            assert!((0..3).all(|i| count(id, i) == 3));
        } else {
            assert_eq!(j.outcomes(), want);
            assert!((0..3).all(|i| count(id, i) == 0));
        }
    }
    is_free(&s).await;
    s.stop().await;
}

/// Reports `n` new keys as one of the tasks of the job. Returns how many batches this sent.
async fn new_keys(s: &Arc<MapStore>, j: &Arc<JobMaps>, from: u64, n: u64) -> u64 {
    let before = s.metrics.snapshot().batches;
    report(s, j, &unique(j.core.id << 40 | from, n)).await;
    s.metrics.snapshot().batches - before
}

/// One job gets the free memory. When another one needs some, the first one gives it back, although
/// none of its tasks reports any more, and no pair is lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_large_job_gives_memory_back() {
    const N: u64 = 20_000;
    let (mut c, mut k) = config("store_give_back", 64 << 20).await;
    c.evicted_rows_per_second = 2_000_000;
    let (s, mut e) = start(&c, &mut k, 0).await;
    s.purge().await.unwrap();
    let mut job = async |tasks| {
        let id = insert_job(&mut k, "Running", 1, None).await;
        s.job_with_results(id, vec![(id, 0)], vec![MapResult::KeyCount], tasks)
    };
    let (large, other) = (job(1000).await, job(61).await);
    let mut n = 0;
    while new_keys(&s, &large, n * N, N).await == 0 {
        n += 1;
    }
    let before = large.cache_bytes();
    println!("{n} reports, {before} of {} bytes", s.pool.cap());
    assert!(before > s.pool.cap() / 3);
    sleep(Duration::from_millis(1500)).await;
    let sent = s.metrics.snapshot().batches;
    sleep(Duration::from_millis(500)).await;
    assert_eq!(s.metrics.snapshot().batches, sent, "nobody else needs memory");
    let early = other.cache_bytes();
    for i in 0..60 {
        new_keys(&s, &other, i * N, N).await;
        sleep(Duration::from_millis(20)).await;
    }
    let after = (large.cache_bytes(), other.cache_bytes());
    println!("{early} bytes, then {after:?}");
    assert!(after.0 < before * 2 / 3 && after.1 > before / 4, "{before}, {after:?}");
    for (j, tasks) in [(&large, 1000 - n - 1), (&other, 1)] {
        for _ in 0..tasks {
            report(&s, j, b"").await;
        }
        assert_eq!(stored(&mut e).await, j.core.id);
        assert_eq!(j.outcomes(), [], "pairs are stored");
    }
    let r = rows(&c.database, "unique_counts").await.unwrap();
    assert_eq!(r.len() as u64, (n + 1 + 60) * N);
    assert!(r.values().all(|n| *n == 1));
    is_free(&s).await;
    s.stop().await;
}

/// Overflow in one of several maps, and a report that is taken back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn sums_count_for_all_maps_or_for_none() {
    const HALF: i64 = 1 << 62;
    let (c, mut k) = config("store_raise", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    let id = insert_job(&mut k, "Running", 2, None).await;
    let j = s.job(id, vec![(id, 0), (id, 1)], 2);
    let both = async |a: i64, b: i64| {
        let f = frame(&[(0, &[(b"k", a)]), (1, &[(b"k", b)])]);
        s.prepare(&j, &f).await.unwrap().raise()
    };
    let first = both(HALF, -HALF).await.unwrap();
    for _ in 0..3 {
        assert_eq!(both(HALF - 1, HALF).await.err(), Some(RaiseError::Overflow));
        assert_eq!(both(HALF, 1).await.err(), Some(RaiseError::Overflow));
        both(HALF - 1, HALF - 1).await.unwrap().undo();
        drop(both(HALF - 1, HALF - 1).await.unwrap());
    }
    first.apply().await;
    both(HALF - 1, 1 - HALF).await.unwrap().apply().await;
    assert_eq!(stored(&mut e).await, id);
    let r = rows(&c.database, "unique_counts").await.unwrap();
    assert_eq!(r.values().copied().collect::<Vec<_>>(), [i64::MAX, -i64::MAX]);
    is_free(&s).await;
    s.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn cancel_while_prepare_waits() {
    let (c, mut k) = config("store_cancel", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    let mut ids = Vec::new();
    for _ in 0..3 {
        ids.push(insert_job(&mut k, "Running", 1, None).await);
    }
    let jobs: Vec<_> = ids.iter().map(|id| s.job(*id, vec![(*id, 0)], 2)).collect();
    let f = Arc::new(unique(0, 30_000));
    // Together with a second report of this size, there isn't enough memory for new jobs.
    assert!(4 * f.len() > c.large_report_bytes / 2 && f.len() < c.max_report());
    let held = s.prepare(&jobs[0], &f).await.unwrap();
    let mut waiting = Vec::new();
    for j in &jobs {
        let (s, j, f) = (s.clone(), j.clone(), f.clone());
        waiting.push(tokio::spawn(async move { s.prepare(&j, &f).await.map(|_| ()) }));
    }
    sleep(Duration::from_millis(300)).await;
    assert!(waiting.iter().all(|w| !w.is_finished()));
    for (i, w) in waiting.drain(..2).enumerate() {
        let t = Instant::now();
        s.cancel(&jobs[i]);
        let r = timeout(SOON, w).await.expect("still waits").unwrap();
        assert_eq!(r, Err(Refusal::Cancelled));
        assert!(t.elapsed() < Duration::from_millis(100), "{:?}", t.elapsed());
    }
    s.notify_cleaner();
    // The memory of a report that was prepared before comes back too, and the third job goes on.
    assert_eq!(held.raise().err(), Some(RaiseError::Over));
    timeout(SOON, waiting.pop().unwrap()).await.expect("still waits").unwrap().unwrap();
    report(&s, &jobs[2], &f).await;
    report(&s, &jobs[2], b"").await;
    assert_eq!(stored(&mut e).await, ids[2]);
    assert_eq!(rows(&c.database, "unique_counts").await.unwrap().len(), 30_000);
    is_free(&s).await;
    s.stop().await;
}

/// A job that ends badly costs no search through the maps of all others.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn the_cleaner_looks_only_at_the_tree_that_ended() {
    let (c, mut k) = config("store_trees", 32 << 20).await;
    let (s, _e) = start(&c, &mut k, 0).await;
    s.purge().await.unwrap();
    assert_eq!(s.clean().await, 0);
    let mut trees = Vec::new();
    for _ in 0..2 {
        let root = insert_job(&mut k, "Failed", 1, None).await;
        let child = insert_job(&mut k, "Succeeded", 2, Some((root, root))).await;
        let grandchild = insert_job(&mut k, "Succeeded", 1, Some((child, root))).await;
        trees.push([(root, 0), (child, 0), (child, 1), (grandchild, 0)]);
    }
    for (job, idx) in trees.iter().flatten() {
        let sql = format!("INSERT INTO unique_counts VALUES ({job}, {idx}, 'k', {job}, 1)");
        k.execute(sql.as_str()).await.unwrap();
    }
    k.execute("UPDATE aggregators SET is_final = 1").await.unwrap();
    s.clean_tree_of(trees[0][3].0);
    let begin = Instant::now();
    loop {
        let r = rows(&c.database, "unique_counts").await.unwrap();
        assert!(trees[1].iter().all(|m| r.keys().any(|x| (x.0, x.1) == *m)));
        if r.len() == 4 {
            break;
        }
        assert!(begin.elapsed() < SOON);
        sleep(Duration::from_millis(5)).await;
    }
    let sql = "SELECT COUNT(*) FROM aggregators WHERE is_final";
    assert_eq!(k.fetch_one(sql).await.unwrap().get::<i64, _>(0), 4);
    sleep(Duration::from_millis(200)).await;
    assert_eq!(rows(&c.database, "unique_counts").await.unwrap().len(), 4);
    assert_eq!(s.clean().await, 4);
    assert!(rows(&c.database, "unique_counts").await.unwrap().is_empty());
    s.stop().await;
}

/// What large reports occupy while they wait for memory is limited too, for each job and in all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn only_some_large_reports_wait() {
    const N: usize = 12;
    let (c, mut k) = config("store_waiting", 32 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    let f = Arc::new(unique(0, 30_000));
    let most = c.waiting_report_bytes / f.len();
    let most_of_job = c.waiting_report_bytes / 4 / f.len();
    let num_jobs = most.div_ceil(most_of_job);
    assert!((2..N / 2).contains(&most_of_job) && most < num_jobs * most_of_job);
    for num_jobs in [1, num_jobs] {
        let mut jobs = Vec::new();
        for _ in 0..num_jobs {
            let id = insert_job(&mut k, "Running", 1, None).await;
            jobs.push(s.job(id, vec![(id, 0)], N as u64 + 1));
        }
        // Jobs with new keys have memory for one at a time.
        let held = s.prepare(&jobs[0], &f).await.unwrap();
        let mut all = Vec::new();
        for n in 0..N * num_jobs {
            let (s, j, f) = (s.clone(), jobs[n % num_jobs].clone(), f.clone());
            let of = n % num_jobs;
            all.push((of, tokio::spawn(async move {
                let p = s.prepare(&j, &f).await?;
                p.raise().unwrap().apply().await;
                Ok::<_, Refusal>(())
            })));
        }
        sleep(Duration::from_millis(300)).await;
        let (waiting, refused): (Vec<_>, Vec<_>) = all.into_iter().partition(|w| !w.1.is_finished());
        assert_eq!(waiting.len(), most.min(num_jobs * most_of_job));
        let mut applied = vec![0; jobs.len()];
        for (of, _) in &waiting {
            applied[*of] += 1;
        }
        assert!(applied.iter().all(|n| *n <= most_of_job), "{applied:?}");
        for (_, r) in refused {
            assert_eq!(r.await.unwrap().err(), Some(Refusal::Busy));
        }
        drop(held);
        for (_, w) in waiting {
            timeout(SOON, w).await.expect("still waits").unwrap().unwrap();
        }
        for (j, applied) in jobs.iter().zip(applied) {
            for _ in applied..=N {
                report(&s, j, &f).await;
            }
        }
        for _ in &jobs {
            stored(&mut e).await;
        }
        let r = rows(&c.database, "unique_counts").await.unwrap();
        assert_eq!(r.len(), 30_000 * jobs.len());
        assert!(r.values().all(|n| *n == N as i64 + 1));
        is_free(&s).await;
        k.execute("DELETE FROM unique_counts").await.unwrap();
    }
    s.stop().await;
}

/// The server runs out of prepared statements or transactions for a while.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_limit_of_the_server_fails_no_job() {
    let (c, mut k) = config("store_limits", 32 << 20).await;
    k.execute("CREATE TABLE limits (is_reached INT)").await.unwrap();
    let (s, mut e) = start(&c, &mut k, 0).await;
    for number in [1461, 1637] {
        let trigger = format!(
            "CREATE OR REPLACE TRIGGER t BEFORE INSERT ON unique_counts FOR EACH ROW BEGIN IF \
             EXISTS (SELECT 1 FROM limits) THEN SIGNAL SQLSTATE 'HY000' SET MYSQL_ERRNO = {number}, \
             MESSAGE_TEXT = 'too many'; END IF; END"
        );
        k.execute(trigger.as_str()).await.unwrap();
        k.execute("INSERT INTO limits VALUES (1)").await.unwrap();
        let id = insert_job(&mut k, "Running", 1, None).await;
        let j = s.job(id, vec![(id, 0)], 1);
        report(&s, &j, &unique(0, 1000)).await;
        let early = timeout(Duration::from_millis(500), e.recv()).await;
        assert!(early.is_err(), "{number}: {early:?}");
        k.execute("DELETE FROM limits").await.unwrap();
        assert_eq!(stored(&mut e).await, id);
    }
    assert_eq!(rows(&c.database, "unique_counts").await.unwrap().len(), 2000);
    s.stop().await;
}

/// Reports that wait for the writer and for memory, and a database that doesn't answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn stop_while_reports_wait() {
    for (by_owner, mode) in [(true, Gate::Paused), (true, Gate::Down), (false, Gate::Paused)] {
        let (mut c, mut k) = config("store_stop", 16 << 20).await;
        (c.cache_bytes, c.channel_bytes) = (256 << 10, 4 * (64 << 10));
        let (port, g) = gate(c.database.port).await;
        c.database.port = port;
        let session = new_session(&mut k, 0).await;
        let owner = CancellationToken::new();
        let (s, mut e) = MapStore::start(c.clone(), session, 0, owner.clone()).await.unwrap();
        s.purge().await.unwrap();
        let id = insert_job(&mut k, "Running", 1, None).await;
        let j = s.job(id, vec![(id, 0)], 20);
        g.send(mode).unwrap();
        let mut waiting = Vec::new();
        for i in 0..20 {
            let (s, j) = (s.clone(), j.clone());
            let n = if i < 15 { 1000 } else { 10_000 };
            waiting.push(tokio::spawn(async move {
                let p = s.prepare(&j, &unique(i * 20_000, n)).await?;
                p.raise().unwrap().apply().await;
                Ok::<_, Refusal>(())
            }));
        }
        sleep(Duration::from_millis(500)).await;
        let before = waiting.iter().filter(|w| !w.is_finished()).count();
        assert!(before > 5, "only {before} wait");
        if by_owner {
            owner.cancel();
        } else {
            s.fail(&DbError::Corrupt("test".into()));
        }
        let mut stopped = 0;
        for w in waiting {
            let r = timeout(Duration::from_secs(1), w).await.expect("still waits").unwrap();
            assert!(matches!(r, Ok(()) | Err(Refusal::Stopped)), "{r:?}");
            stopped += usize::from(r.is_err());
        }
        assert!(stopped > 0, "no report waited for memory");
        assert_eq!(s.prepare(&j, b"").await.err(), Some(Refusal::Stopped));
        timeout(SOON, s.stop()).await.expect("doesn't stop");
        // The job lacks pairs.
        match e.try_recv() {
            Err(_) => assert!(by_owner),
            Ok(Event::Fatal(why)) => assert!(!by_owner && why == "test"),
            Ok(_) => panic!("the job counts as stored"),
        }
        assert!(e.try_recv().is_err());
        assert_eq!(s.fatal().is_none(), by_owner);
        s.cancel(&j);
        is_free(&s).await;
    }
}

/// Nobody waits for the reports, and they are applied all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_report_goes_on_without_its_caller() {
    for tokio_locks in [false, true] {
        let (mut c, mut k) = config("store_alone", 16 << 20).await;
        (c.cache_bytes, c.channel_bytes, c.tokio_locks) = (256 << 10, 4 * (64 << 10), tokio_locks);
        let (port, g) = gate(c.database.port).await;
        c.database.port = port;
        let (s, mut e) = start(&c, &mut k, 0).await;
        let id = insert_job(&mut k, "Running", 1, None).await;
        let j = s.job(id, vec![(id, 0)], 20);
        g.send(Gate::Paused).unwrap();
        for i in 0..20 {
            let p = s.prepare(&j, &unique(i * 1000, 1000)).await.unwrap();
            drop(p.raise().unwrap().apply());
        }
        sleep(Duration::from_millis(100)).await;
        assert!(s.metrics.snapshot().waits > 0 && s.free_report_memory().0 < c.small_report_bytes);
        g.send(Gate::Open).unwrap();
        assert_eq!(stored(&mut e).await, id);
        let direct = database("store_alone");
        let r = rows(&direct, "unique_counts").await.unwrap();
        assert!(r.len() == 20_000 && r.values().all(|n| *n == 1), "{}", r.len());
        is_free(&s).await;
        s.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn ten_mebibytes_are_the_most() {
    let (c, mut k) = config("store_most", 512 << 20).await;
    let (s, mut e) = start(&c, &mut k, 0).await;
    let id = insert_job(&mut k, "Running", 1, None).await;
    let j = s.job(id, vec![(id, 0)], 1);
    // The last key fills the report up to the limit.
    let n = (10 << 20) / 110 - 1;
    let mut f = Vec::new();
    write_keys(&mut f, 0, n, 100);
    let left = (10 << 20) - f.len();
    f.extend_from_slice(&(left as u16 - 10).to_le_bytes());
    f.extend_from_slice(&5i64.to_le_bytes());
    f.resize(10 << 20, b'y');
    f[4..8].copy_from_slice(&(n as u32 + 1).to_le_bytes());
    let mut more = f.clone();
    more.push(0);
    assert!(matches!(s.prepare(&j, &more).await.err(), Some(Refusal::Rejected(_))));
    assert!(matches!(s.prepare(&j, &f[..100]).await.err(), Some(Refusal::Rejected(_))));
    let unknown = frame(&[(1, &[(b"k", 1)])]);
    assert!(matches!(s.prepare(&j, &unknown).await.err(), Some(Refusal::Rejected(_))));
    report(&s, &j, &f).await;
    assert_eq!(stored(&mut e).await, id);
    let r = rows(&c.database, "unique_counts").await.unwrap();
    assert_eq!((r.len() as u64, r.values().sum::<i64>() as u64), (n + 1, n + 5));
    is_free(&s).await;
    s.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_panic_reaches_the_owner() {
    for at in ["end:begin", "writer:taken", "report:hits", "report:waiting"] {
        let (mut c, mut k) = config("store_panic", 16 << 20).await;
        c.cache_bytes = 64 << 10;
        c.channel_bytes = 64 << 10;
        c.hook = Some(Arc::new(move |step| {
            assert!(step != at, "planted");
            None
        }));
        let (s, mut e) = start(&c, &mut k, 0).await;
        let id = insert_job(&mut k, "Running", 1, None).await;
        let j = s.job(id, vec![(id, 0)], 200);
        for i in 0..2 {
            let (s, j) = (s.clone(), j.clone());
            tokio::spawn(async move {
                for i in i * 100..(i + 1) * 100 {
                    let Ok(p) = s.prepare(&j, &unique(i * 1000, 1000)).await else { return };
                    let Ok(r) = p.raise() else { return };
                    r.apply().await;
                }
            });
        }
        assert!(fatal(&mut e).await.contains("panicked"), "{at}");
        timeout(SOON, s.stop()).await.expect("doesn't stop");
    }
}

const TASKS: u64 = 12;

/// The maps of a task that contributes to `visible` maps. A task that runs again gives the same.
fn task(job: u64, task: u64, visible: u16) -> Vec<(u16, BTreeMap<Vec<u8>, i64>)> {
    let mut r = Rng(mix(job << 32 | task));
    let mut out = Vec::new();
    for i in 0..visible {
        let mut m = BTreeMap::new();
        for _ in 0..[0, 30, 300, 1500][r.below(4) as usize] {
            let most = [50, 100_000][r.below(2) as usize];
            let k = format!("key{}", r.below(most));
            *m.entry(k.into_bytes()).or_insert(0) += r.below(9) as i64 - 2;
        }
        out.push((i, m));
    }
    out
}

struct Life {
    store: Arc<MapStore>,
    all: tokio::task::JoinSet<()>,
}

/// A service that runs all jobs that are left. The test plays Spider's committer.
async fn begin(c: &Config, k: &mut MySqlConnection) -> Life {
    let (s, mut events) = start(c, k, 9).await;
    s.purge().await.unwrap();
    let found = k
        .fetch_all("SELECT id, parent_id FROM jobs WHERE state = 'Running' ORDER BY id")
        .await
        .unwrap();
    let mut all = tokio::task::JoinSet::new();
    for r in &found {
        let (id, parent) = (r.get::<u64, _>(0), r.get::<Option<u64>, _>(1));
        let maps: Vec<MapId> = std::iter::once((id, 0)).chain(parent.map(|p| (p, 0))).collect();
        let j = s.job(id, maps, TASKS);
        for t in 0..TASKS {
            let (s, j) = (s.clone(), j.clone());
            all.spawn(async move {
                let mut r = Rng(mix(s.session << 32 | id << 8 | t));
                sleep(Duration::from_millis(r.below(40))).await;
                let mut f = FrameBuilder::default();
                for (i, m) in task(id, t, j.maps.len() as u16) {
                    f.map(i, m.iter().map(|(k, n)| (k.as_slice(), *n)));
                }
                let f = f.finish();
                loop {
                    match s.prepare(&j, &f).await {
                        Err(Refusal::Busy) => sleep(Duration::from_millis(1)).await,
                        Err(Refusal::Stopped) => return,
                        p => {
                            let p = p.unwrap();
                            // Another instance of the task comes too late.
                            if r.chance(20) {
                                p.raise().unwrap().undo();
                                continue;
                            }
                            return p.raise().unwrap().apply().await;
                        }
                    }
                }
            });
        }
    }
    let s = s.clone();
    let left = found.len();
    let store = s.clone();
    all.spawn(async move {
        let d = &s.config.database;
        let mut k = db::connect(d, d.port, false).await.unwrap();
        for _ in 0..left {
            let id = match events.recv().await {
                Some(Event::Stored(id)) => id,
                Some(Event::Refused(id, why)) => panic!("job {id}: {why}"),
                Some(Event::Fatal(why)) => {
                    assert!(why.contains("took over"), "{why}");
                    return;
                }
                None => return,
            };
            let mut t = k.begin().await.unwrap();
            if db::check_fence(&mut t, s.session, &s.config).await.is_err() {
                return;
            }
            for sql in [
                format!("UPDATE jobs SET state = 'Succeeded' WHERE id = {id}"),
                format!("UPDATE aggregators SET is_final = 1 WHERE job_id = {id}"),
            ] {
                t.execute(sql.as_str()).await.unwrap();
            }
            t.commit().await.unwrap();
        }
    });
    Life { store, all }
}

async fn restarts(name: &str, seed: u64, broken: Option<Broken>) -> Result<(), String> {
    let (mut c, mut k) = config(name, 8 << 20).await;
    let mut r = Rng(mix(seed));
    c.cache_bytes = 32 << 10 << r.below(5);
    c.channel_bytes = (64 << 10) * (1 + r.below(4) as usize);
    c.inline_bytes = 4 << 10 << r.below(4);
    c.writers = [1, 4][r.below(2) as usize];
    (c.rows_per_transaction, c.delete_range) = (300, 500);
    c.evicted_rows_per_second = 1_000_000;
    c.broken = broken;
    let mut want = BTreeMap::new();
    let mut jobs = Vec::new();
    for _ in 0..4 {
        let root = insert_job(&mut k, "BlockingOnChildren", 1, None).await;
        let sql = format!("INSERT INTO unique_counts VALUES ({root}, 0, 'key1', {root}, 4)");
        k.execute(sql.as_str()).await.unwrap();
        want.insert((root, 0, b"key1".to_vec(), root), 4);
        for _ in 0..3 {
            jobs.push((insert_job(&mut k, "Running", 1, Some((root, root))).await, Some(root)));
        }
        jobs.push((insert_job(&mut k, "Running", 1, None).await, None));
    }
    for (id, parent) in &jobs {
        for t in 0..TASKS {
            for (i, m) in task(*id, t, 1 + u16::from(parent.is_some())) {
                let map = if i == 0 { *id } else { parent.unwrap() };
                for (k, n) in m {
                    *want.entry((map, 0, k, *id)).or_insert(0) += n;
                }
            }
        }
    }
    let mut old = Vec::new();
    for _ in 0..1 + r.below(3) {
        old.push(begin(&c, &mut k).await);
        // The next service starts while this one still works.
        sleep(Duration::from_millis(10 + r.below(120))).await;
    }
    let mut last = begin(&c, &mut k).await;
    let done = async {
        while let Some(x) = last.all.join_next().await {
            x.unwrap();
        }
    };
    timeout(Duration::from_secs(60), done).await.expect("stuck");
    for mut o in old {
        o.store.stop().await;
        o.all.shutdown().await;
    }
    is_free(&last.store).await;
    last.store.stop().await;
    if let Some(why) = last.store.fatal() {
        return Err(why.clone());
    }
    let left: i64 = k
        .fetch_one("SELECT COUNT(*) FROM jobs WHERE state = 'Running'")
        .await
        .unwrap()
        .get(0);
    assert_eq!(left, 0);
    let have = rows(&c.database, "unique_counts").await.unwrap();
    spider_map_aggregator::testkit::compare(&want, &have)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn restarts_count_once() {
    for seed in 0..20 {
        restarts("store_restarts", seed, None).await.unwrap_or_else(|e| panic!("{seed}: {e}"));
    }
    for b in [
        Broken::OldRowsKept,
        Broken::TasksBeforeDelete,
        Broken::DeletesWholeMap,
        Broken::NoFence,
        Broken::OneRowPerKey,
        Broken::EndIgnoresReports,
    ] {
        let mut found = None;
        for seed in 0..25 {
            if let Err(e) = restarts("store_restarts", seed, Some(b)).await {
                found = Some((seed, e.chars().take(120).collect::<String>()));
                break;
            }
        }
        println!("{b:?}: {found:?}");
        assert!(found.is_some(), "{b:?} isn't noticed");
    }
}
