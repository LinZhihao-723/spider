//! Needs MariaDB like `exact.rs`. One test for each special case of the design.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use spider_map_aggregator::config::Config;
use spider_map_aggregator::job::{JobSpec, State};
use spider_map_aggregator::map::{AggregatorMap, FrameBuilder, columns, shorten};
use spider_map_aggregator::proxy::{Gate, gate};
use spider_map_aggregator::scheduler::Assignment;
use spider_map_aggregator::service::{Answer, GrantAnswer, Service};
use spider_map_aggregator::testkit::{Rng, check_free, database, mix, rows};
use spider_map_aggregator::db;
use sqlx::{Executor, Row};

fn frame<'a>(pairs: impl Iterator<Item = (&'a [u8], i64)>) -> Vec<u8> {
    let mut f = FrameBuilder::default();
    f.map(0, pairs);
    f.finish()
}
fn unique(from: u64, n: u64) -> Vec<u8> {
    let keys: Vec<[u8; 8]> = (from..from + n).map(|i| mix(i).to_be_bytes()).collect();
    frame(keys.iter().map(|k| (k.as_slice(), 1)))
}
fn spec(tasks: u32) -> JobSpec {
    JobSpec { tasks, maps: 1, payload: 0 }
}
async fn take(s: &Service, n: usize) -> Vec<Assignment> {
    let mut v = Vec::new();
    for _ in 0..n {
        v.push(s.scheduler.next().await);
    }
    v
}
async fn state(s: &Service, id: u64) -> String {
    s.db.fetch_one(format!("SELECT state FROM jobs WHERE id = {id}").as_str()).await.unwrap().get(0)
}
fn small(name: &str) -> Config {
    let mut c = Config::new(database(name), 16 << 20);
    c.cache_bytes = 256 << 10;
    c.channel_bytes = 4 * (64 << 10);
    c.connections = 4;
    c
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn cancel_while_the_database_is_down() {
    for mode in [Gate::Paused, Gate::Down] {
        let mut c = small("down");
        db::recreate(&c.database).await.unwrap();
        let direct = c.database.clone();
        let (port, g) = gate(c.database.port).await;
        c.database.port = port;
        let s = Service::start(c).await.unwrap();
        let ids = s.submit(&[spec(40), spec(3)]).await.unwrap();
        let (sparse, hot) = (ids[0], ids[1]);
        let all = take(&s, 43).await;
        let of = |id| all.iter().filter(|a| a.job.id == id).cloned().collect::<Vec<_>>();
        let (mut a, b) = (of(sparse), of(hot));
        let first = a.pop().unwrap();
        // One report stores something, so that there are rows to clean.
        assert_eq!(s.report(&first, &unique(1 << 40, 1500), &[]).await, Answer::Accepted);
        tokio::time::sleep(Duration::from_millis(500)).await;
        g.send(mode).unwrap();
        let mut waiting = Vec::new();
        for (i, a) in a.into_iter().enumerate() {
            let s = s.clone();
            waiting.push(tokio::spawn(async move {
                let f = unique(i as u64 * 10_000, 1500);
                if f.len() > s.config.inline_bytes {
                    s.grant(&a, f.len()).await;
                }
                s.report(&a, &f, &[]).await
            }));
        }
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(s.job(sparse).unwrap().is_slowed(), "nobody waits");
        // Known keys go on while the database is away.
        let f = unique(0, 100);
        for a in &b[..2] {
            let t = Instant::now();
            assert_eq!(s.report(a, &f, &[]).await, Answer::Accepted);
            assert!(t.elapsed() < Duration::from_millis(50), "{:?}", t.elapsed());
        }
        let used = s.pool.used();
        let t = Instant::now();
        let handle = s.stop_tree(sparse, None);
        let took = t.elapsed();
        assert!(took < Duration::from_millis(100), "{took:?}");
        for w in waiting {
            tokio::time::timeout(Duration::from_millis(500), w).await.expect("a report waits").unwrap();
        }
        println!("{mode:?}: cancel {took:?}, cache {used} -> {} bytes", s.pool.used());
        assert!(s.pool.used() <= 64 << 10);
        g.send(Gate::Open).unwrap();
        assert!(handle.await.unwrap());
        assert_eq!(s.report(&b[2], &f, &[]).await, Answer::Accepted);
        tokio::time::timeout(Duration::from_secs(60), s.idle()).await.expect("stuck");
        assert_eq!(state(&s, sparse).await, "Cancelled");
        assert_eq!(state(&s, hot).await, "Succeeded");
        s.clean().await;
        let r = rows(&direct, "unique_counts").await.unwrap();
        assert!(r.len() == 100 && r.iter().all(|(k, n)| k.0 == hot && *n == 3), "{}", r.len());
        check_free(&s).await.unwrap();
        s.shut_down().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_refused_row_fails_only_its_job() {
    let c = small("refused");
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    s.db.execute(sqlx::raw_sql(
        "CREATE TRIGGER no BEFORE INSERT ON unique_counts FOR EACH ROW IF NEW.k = 'bad' THEN \
         SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'no'; END IF",
    ))
    .await
    .unwrap();
    let ids = s.submit(&[spec(1); 20]).await.unwrap();
    let mut set = tokio::task::JoinSet::new();
    for a in take(&s, 20).await {
        let (s, bad) = (s.clone(), a.job.id == ids[7]);
        set.spawn(async move {
            let k: &[u8] = if bad { b"bad" } else { b"good" };
            s.report(&a, &frame([(k, 5), (b"other", 1)].into_iter()), &[]).await
        });
    }
    while let Some(r) = set.join_next().await {
        assert_eq!(r.unwrap(), Answer::Accepted);
    }
    tokio::time::timeout(Duration::from_secs(20), s.idle()).await.expect("stuck");
    s.clean().await;
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(state(&s, *id).await, if i == 7 { "Failed" } else { "Succeeded" });
    }
    let r = rows(&c.database, "final_unique_counts").await.unwrap();
    assert_eq!(r.len(), 38);
    assert_eq!(rows(&c.database, "unique_counts").await.unwrap().len(), 38);
    check_free(&s).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn sums_near_the_limit() {
    let c = small("sums");
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    for sign in [1, -1] {
        let id = s.submit(&[spec(2)]).await.unwrap()[0];
        let a = take(&s, 2).await;
        let f = frame([(b"k".as_slice(), sign * (1 << 62))].into_iter());
        let (x, y) = tokio::join!(s.report(&a[0], &f, &[]), s.report(&a[1], &f, &[]));
        let counted = [&x, &y].iter().filter(|r| **r == &Answer::Accepted).count();
        assert_eq!(counted, 1, "{x:?} {y:?}");
        assert!(matches!(x, Answer::Refused(_)) || matches!(y, Answer::Refused(_)));
        // The task runs again with something that fits.
        let left = if x == Answer::Accepted { &a[1] } else { &a[0] };
        let again = s.second_instance(left).unwrap();
        let f = frame([(b"k".as_slice(), sign * ((1 << 62) - 1))].into_iter());
        assert_eq!(s.report(&again, &f, &[]).await, Answer::Accepted);
        tokio::time::timeout(Duration::from_secs(20), s.idle()).await.expect("stuck");
        let r = rows(&c.database, "final_unique_counts").await.unwrap();
        assert_eq!(r[&(id, 0, b"k".to_vec(), id)], sign * i64::MAX);
    }
    let id = s.submit(&[spec(1)]).await.unwrap()[0];
    let a = take(&s, 1).await;
    let f = frame([(b"k".as_slice(), i64::MIN)].into_iter());
    assert!(matches!(s.report(&a[0], &f, &[]).await, Answer::Refused(_)));
    assert!(s.stop_tree(id, Some(id)).await.unwrap());
    assert_eq!(state(&s, id).await, "Failed");
    check_free(&s).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn keys_of_several_columns() {
    let c = small("columns");
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let b = |s: &'static str| Some(s.as_bytes());
    let list = [
        [None, b("x")],
        [None, b("y")],
        [b(""), b("x")],
        [b("a"), b("bc")],
        [b("a\0"), b("b")],
        [b("ab"), b("c")],
    ];
    let mut m = AggregatorMap::new();
    for v in &list {
        m.add(&columns(v), 1).unwrap();
    }
    assert_eq!(m.len(), list.len());
    s.submit(&[spec(1)]).await.unwrap();
    let a = take(&s, 1).await;
    assert_eq!(s.report(&a[0], &frame(m.iter()), &[]).await, Answer::Accepted);
    s.idle().await;
    let r = s.db.fetch_all("SELECT k FROM final_unique_counts ORDER BY k").await.unwrap();
    let have: Vec<Vec<u8>> = r.iter().map(|r| r.get(0)).collect();
    assert_eq!(have, list.iter().map(|v| columns(v)).collect::<Vec<_>>());
    let r = s
        .db
        .fetch_all(
            "SELECT SUBSTRING_INDEX(k, X'0001', 1) c, COUNT(*) FROM final_unique_counts GROUP BY c \
             ORDER BY c",
        )
        .await
        .unwrap();
    let groups: BTreeMap<Vec<u8>, i64> = r.iter().map(|r| (r.get(0), r.get(1))).collect();
    let want = [("\0\0".into(), 2), ("".into(), 1), ("a".into(), 1), ("a\0\u{ff}".into(), 1), ("ab".into(), 1)];
    let want: BTreeMap<Vec<u8>, i64> = want
        .into_iter()
        .map(|(k, n): (String, i64)| {
            (if k.len() == 4 { vec![b'a', 0, 0xff] } else { k.into_bytes() }, n)
        })
        .collect();
    assert_eq!(groups, want);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn old_rows_of_every_range_go() {
    let mut c = small("ranges");
    c.delete_range = 3;
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let id = s.create(&[spec(1)]).await.unwrap()[0];
    let other = id + 1000;
    s.db.execute(
        format!(
            "INSERT INTO unique_counts VALUES ({id},0,'',{id},1),({id},0,'a',{id},1),({id},0,'a',\
             {other},1),({id},0,'b',{id},1),({id},0,'c',{id},1),({id},0,X'FF00',{id},1),({id},0,\
             X'FFFF',{id},1)"
        )
        .as_str(),
    )
    .await
    .unwrap();
    s.shut_down().await;
    let s = Service::start(c.clone()).await.unwrap();
    let a = take(&s, 1).await;
    let left = rows(&c.database, "unique_counts").await.unwrap();
    assert_eq!(left.keys().cloned().collect::<Vec<_>>(), [(id, 0, b"a".to_vec(), other)]);
    assert_eq!(s.report(&a[0], &frame([(b"".as_slice(), 4)].into_iter()), &[]).await, Answer::Accepted);
    s.idle().await;
    let r = rows(&c.database, "final_unique_counts").await.unwrap();
    assert_eq!((r.len(), r[&(id, 0, vec![], id)]), (2, 4));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn grants() {
    let mut c = small("grants");
    c.large_report_bytes = 1 << 20;
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let id = s.submit(&[spec(8)]).await.unwrap()[0];
    let a = take(&s, 8).await;
    let small = unique(0, 10);
    // Two fit, three don't.
    let f = unique(0, 10_000);
    // Only one at a time, as long as storage doesn't know that the keys come back.
    let wait = Duration::from_millis(150);
    assert_eq!(s.grant(&a[0], f.len()).await, GrantAnswer::Granted);
    assert!(tokio::time::timeout(wait, s.grant(&a[1], f.len())).await.is_err());
    s.drop_grant(&a[0]);
    for a in &a[4..] {
        assert!(a.job.core.is_limited());
        assert_eq!(s.report(a, &small, &[]).await, Answer::Accepted);
    }
    assert!(!a[0].job.core.is_limited());
    assert!(4 * f.len() < c.large_report_bytes && 6 * f.len() > c.large_report_bytes);
    assert_eq!(s.grant(&a[0], 600_000).await, GrantAnswer::TooLarge);
    assert_eq!(s.report(&a[0], &f, &[]).await, Answer::NoGrant);
    assert_eq!(s.grant(&a[0], f.len()).await, GrantAnswer::Granted);
    // The answer was lost: the same grant comes back, and no second one is taken.
    let free = s.free_report_memory();
    assert_eq!(s.grant(&a[0], f.len()).await, GrantAnswer::Granted);
    assert_eq!(free, s.free_report_memory());
    assert_eq!(s.grant(&a[1], f.len()).await, GrantAnswer::Granted);
    // The third has to wait until the first one is dead.
    assert!(tokio::time::timeout(wait, s.grant(&a[2], f.len())).await.is_err());
    s.remove_instance(&a[0]);
    assert_eq!(s.grant(&a[2], f.len()).await, GrantAnswer::Granted);
    assert_eq!(s.report(&a[0], &f, &[]).await, Answer::Stale);
    // Another instance counts: the grant of the first one ends.
    let b = s.second_instance(&a[1]).unwrap();
    assert_eq!(s.report(&b, &small, &[]).await, Answer::Accepted);
    assert_eq!(s.report(&a[1], &f, &[]).await, Answer::Stale);
    assert_eq!(s.report(&b, &small, &[]).await, Answer::Duplicate);
    assert_eq!(s.report(&a[2], &f, &[]).await, Answer::Accepted);
    assert_eq!(s.report(&a[3], &small, &[]).await, Answer::Accepted);
    let again = s.scheduler.next().await;
    assert_eq!((again.task, again.instance), (a[0].task, 2));
    // A cancel frees a grant that isn't in use.
    assert_eq!(s.grant(&again, f.len()).await, GrantAnswer::Granted);
    assert!(s.stop_tree(id, None).await.unwrap());
    check_free(&s).await.unwrap();
}

/// While the cleaner removes the maps of a tree that was cancelled late, the view shows all of a
/// map or nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn the_view_never_shows_a_part() {
    let mut c = small("view");
    c.delete_range = 50;
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let root = s.submit(&[spec(1)]).await.unwrap()[0];
    let a = take(&s, 1).await;
    let kids = [JobSpec { tasks: 1, maps: 2, payload: 0 }, spec(1)];
    assert_eq!(s.report(&a[0], &unique(0, 10), &kids).await, Answer::Accepted);
    let mut b = take(&s, 2).await;
    b.sort_by_key(|a| a.job.id);
    assert_eq!(s.report(&b[0], &unique(0, 4000), &[]).await, Answer::NoGrant);
    s.grant(&b[0], unique(0, 4000).len()).await;
    assert_eq!(s.report(&b[0], &unique(0, 4000), &[]).await, Answer::Accepted);
    let child = b[0].job.clone();
    while child.state() != State::Succeeded {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let sql = format!("SELECT COUNT(*) FROM final_unique_counts WHERE job_id = {}", child.id);
    let count = async || -> i64 { s.db.fetch_one(sql.as_str()).await.unwrap().get(0) };
    assert_eq!(count().await, 4000);
    let stop = s.stop_tree(root, None);
    let mut seen = [0, 0];
    loop {
        let n = count().await;
        assert!(n == 4000 || n == 0, "{n} rows are visible");
        seen[usize::from(n == 0)] += 1;
        let left: i64 = s.db.fetch_one("SELECT COUNT(*) FROM unique_counts").await.unwrap().get(0);
        if left == 0 {
            break;
        }
    }
    println!("looked {seen:?} times");
    assert!(stop.await.unwrap());
}

/// Many threads, one tiny cache, keys of all lengths, against a plain map.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn tiny_cache_and_keys_of_all_lengths() {
    for (seed, parts) in [(1, 1), (2, 4), (3, 256)] {
        let mut c = small("tiny");
        c.cache_bytes = 64 << 10 << (2 * (seed - 1));
        c.caches_at_once = 1;
        c.parts = parts;
        c.evicted_rows_per_second = 1_000_000;
        c.slots = None;
        db::recreate(&c.database).await.unwrap();
        let s = Service::start(c.clone()).await.unwrap();
        let tasks = 200;
        s.submit(&[spec(tasks)]).await.unwrap();
        let mut want: BTreeMap<Vec<u8>, i64> = BTreeMap::new();
        let mut frames = Vec::new();
        for t in 0..u64::from(tasks) {
            let mut r = Rng(mix(seed << 32 | t));
            let mut m = AggregatorMap::new();
            for _ in 0..300 {
                let bits = r.below(16);
                let id = r.below(1 << bits);
                let len = match mix(id) % 10 {
                    0 => 990 + mix(id + 1) % 20,
                    1..4 => mix(id + 1) % 999,
                    _ => mix(id + 1) % 30,
                };
                let mut k: Vec<u8> = (0..len).map(|i| mix(id + (i << 32)) as u8).collect();
                if len > 1000 {
                    k.extend_from_slice(&[7; 500]);
                }
                let n = r.below(1000) as i64 - 300;
                m.add(&k, n).unwrap();
                *want.entry(shorten(&k)).or_insert(0) += n;
            }
            frames.push(frame(m.iter()));
        }
        let frames = Arc::new(frames);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..32 {
            let (s, frames) = (s.clone(), frames.clone());
            set.spawn(async move {
                while let Some(a) = s.scheduler.try_next() {
                    let f = &frames[a.task as usize];
                    s.grant(&a, f.len()).await;
                    while s.report(&a, f, &[]).await == Answer::Busy {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                }
            });
        }
        while let Some(r) = set.join_next().await {
            r.unwrap();
        }
        tokio::time::timeout(Duration::from_secs(60), s.idle()).await.expect("stuck");
        let r = rows(&c.database, "final_unique_counts").await.unwrap();
        let have: BTreeMap<Vec<u8>, i64> = r.into_iter().map(|(k, n)| (k.2, n)).collect();
        assert!(have == want, "{} rows, {} wanted", have.len(), want.len());
        assert!(want.keys().any(|k| k.len() == 1000) && want.contains_key(b"".as_slice()));
        println!("{parts} parts, {} keys: {:?}", want.len(), s.metrics);
        check_free(&s).await.unwrap();
    }
}

/// Jobs whose maps fit write nothing before they end, although a sparse job fills the memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn small_jobs_write_nothing_early() {
    let mut c = Config::new(database("early"), 64 << 20);
    c.caches_at_once = 300;
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let n = 200;
    let mut specs = vec![spec(10); n];
    specs.push(spec(100));
    let ids = s.create(&specs).await.unwrap();
    let mut set = tokio::task::JoinSet::new();
    for id in &ids {
        let j = s.job(*id).unwrap();
        s.scheduler.push(&j, 0..j.spec.tasks);
    }
    for _ in 0..64 {
        let (s, big) = (s.clone(), ids[n]);
        set.spawn(async move {
            loop {
                let a = s.scheduler.next().await;
                let f = if a.job.id == big { unique(u64::from(a.task) << 20, 10_000) } else { unique(a.job.id << 40, 500) };
                if f.len() > s.config.inline_bytes {
                    s.grant(&a, f.len()).await;
                }
                while s.report(&a, &f, &[]).await == Answer::Busy {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        });
    }
    tokio::time::timeout(Duration::from_secs(100), s.idle()).await.expect("stuck");
    set.abort_all();
    let m = s.metrics.snapshot();
    println!("{m:?}");
    assert_eq!(m.jobs_early, 1);
    let r = rows(&c.database, "final_unique_counts").await.unwrap();
    assert_eq!(r.len(), n * 500 + 1_000_000);
    assert!(r.iter().all(|(k, v)| *v == if k.0 == ids[n] { 1 } else { 10 }));
    check_free(&s).await.unwrap();
}
