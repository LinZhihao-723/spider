//! Needs MariaDB like `exact.rs`. Errors that a review found.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use spider_map_aggregator::cache::{Cache, CacheKey, MapWork, Step};
use spider_map_aggregator::channel::{Channel, Ended};
use spider_map_aggregator::config::{Broken, Config};
use spider_map_aggregator::db;
use spider_map_aggregator::job::{JobCore, JobSpec};
use spider_map_aggregator::map::{FrameBuilder, decode};
use spider_map_aggregator::metrics::Metrics;
use spider_map_aggregator::pool::Pool;
use spider_map_aggregator::proxy::{Gate, gate};
use spider_map_aggregator::scheduler::Assignment;
use spider_map_aggregator::service::{Answer, GrantAnswer, Service};
use spider_map_aggregator::testkit::{check_free, database, rows, write_keys};
use spider_map_aggregator::writer::{Event, Writer};
use sqlx::{Executor, Row};
use tokio::time::sleep;

fn spec(tasks: u32) -> JobSpec {
    JobSpec { tasks, maps: 1, payload: 0 }
}
fn frame<'a>(pairs: impl Iterator<Item = (&'a [u8], i64)>) -> Vec<u8> {
    let mut f = FrameBuilder::default();
    f.map(0, pairs);
    f.finish()
}
async fn send(s: &Arc<Service>, a: &Assignment, f: &[u8]) -> Answer {
    if f.len() > s.config.inline_bytes {
        assert_ne!(s.grant(a, f.len()).await, GrantAnswer::TooLarge);
    }
    loop {
        match s.report(a, f, &[]).await {
            Answer::Busy => sleep(Duration::from_millis(1)).await,
            x => return x,
        }
    }
}
async fn state(s: &Service, id: u64) -> String {
    s.db.fetch_one(format!("SELECT state FROM jobs WHERE id = {id}").as_str()).await.unwrap().get(0)
}

/// The job ends while the writer stores its last early batch, or right after that.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_job_succeeds_only_with_all_rows() {
    let mut c = Config::new(database("review_end"), 32 << 20);
    db::recreate(&c.database).await.unwrap();
    (c.cache_bytes, c.caches_at_once, c.parts, c.slots) = (8 << 10, 1, 1, None);
    c.evicted_rows_per_second = 100_000_000;
    let core: Arc<parking_lot::Mutex<Option<Arc<JobCore>>>> = Arc::default();
    let (stored, drained) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let errors: Arc<parking_lot::Mutex<Vec<String>>> = Arc::default();
    let together = Arc::new(AtomicBool::new(false));
    let (core1, stored1, drained1, errors1, together1) =
        (core.clone(), stored.clone(), drained.clone(), errors.clone(), together.clone());
    c.hook = Some(Arc::new(move |step| {
        let (stored, drained) = (stored1.clone(), drained1.clone());
        let (core, errors) = (core1.clone(), errors1.clone());
        let left = move || core.lock().as_ref().unwrap().unstored.load(SeqCst);
        let together = together1.load(SeqCst);
        match step {
            // The writer has the answer to its COMMIT, then the job's rest is ready. Both go on.
            "writer:committed" if together && !stored.load(SeqCst) => Some(Box::pin(async move {
                stored.store(true, SeqCst);
                while !drained.load(SeqCst) {
                    tokio::task::yield_now().await;
                }
            })),
            "writer:stored" => {
                stored.store(true, SeqCst);
                None
            }
            "end:drained" => Some(Box::pin(async move {
                while !stored.load(SeqCst) {
                    tokio::task::yield_now().await;
                }
                if left() == 0 {
                    errors.lock().push("counts as stored although the rest is waiting".into());
                }
                drained.store(true, SeqCst);
                if together {
                    sleep(Duration::from_millis(1)).await;
                }
            })),
            "writer:taken" if stored.load(SeqCst) => {
                Some(Box::pin(sleep(Duration::from_millis(3))))
            }
            "job:stored" => {
                if left() > 0 {
                    errors.lock().push("succeeds before the rest is stored".into());
                }
                None
            }
            _ => None,
        }
    }));
    let s = Service::start(c.clone()).await.unwrap();
    let mut f = Vec::new();
    write_keys(&mut f, 0, 1000, 8);
    let mut ids = Vec::new();
    for i in 0..300 {
        together.store(i < 200, SeqCst);
        stored.store(false, SeqCst);
        drained.store(false, SeqCst);
        let id = s.create(&[spec(1)]).await.unwrap()[0];
        let j = s.job(id).unwrap();
        *core.lock() = Some(j.core.clone());
        assert_eq!(send(&s, &s.start_task(&j, 0).unwrap(), &f).await, Answer::Accepted);
        tokio::time::timeout(Duration::from_secs(10), s.idle()).await.expect("stuck");
        assert!(errors.lock().is_empty(), "job {i}: {:?}", errors.lock());
        ids.push(id);
    }
    assert_eq!(s.metrics.snapshot().jobs_early, 300);
    assert_eq!(rows(&c.database, "final_unique_counts").await.unwrap().len(), 300_000);
    check_free(&s).await.unwrap();
}

/// With a high limit, the writer may make larger statements than the server takes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn statements_fit_into_a_packet() {
    let mut c = Config::new(database("review_packet"), 256 << 20);
    (c.writer_bytes, c.writers) = ((16 << 30) / 64, 1);
    db::recreate(&c.database).await.unwrap();
    let mut admin = db::connect(&c.database, c.database.port, false).await.unwrap();
    let old: u64 = admin.fetch_one("SELECT @@max_allowed_packet").await.unwrap().get(0);
    admin.execute("SET GLOBAL max_allowed_packet = 1048576").await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let packet: u64 = s.db.fetch_one("SELECT @@max_allowed_packet").await.unwrap().get(0);
    let id = s.create(&[spec(1)]).await.unwrap()[0];
    let keys: Vec<Vec<u8>> = (0..9500)
        .map(|i| {
            let mut k = format!("GET /a?id={i:08}\n").into_bytes();
            k.resize(990, b'x');
            k
        })
        .collect();
    assert_eq!(packet, 1 << 20);
    admin.execute(format!("SET GLOBAL max_allowed_packet = {old}").as_str()).await.unwrap();
    // The first 1,000 rows fit into one with their values, twice as many wouldn't, and as text not
    // even 600.
    assert!(packet > 1000 * 1040 && packet < 600 * 990 * 2);
    let f = frame(keys.iter().map(|k| (k.as_slice(), 1)));
    let a = s.start_task(&s.job(id).unwrap(), 0).unwrap();
    assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
    tokio::time::timeout(Duration::from_secs(30), s.idle()).await.expect("stuck");
    assert_eq!(state(&s, id).await, "Succeeded");
    assert_eq!(rows(&c.database, "final_unique_counts").await.unwrap().len(), 9500);
}

/// A transaction with all rows would need four times as long as a transaction may take.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_slow_database_gets_smaller_transactions() {
    let mut c = Config::new(database("review_slow"), 64 << 20);
    c.transaction_limit = Duration::from_secs(1);
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    s.db.execute(sqlx::raw_sql(
        "CREATE TRIGGER slow BEFORE INSERT ON unique_counts FOR EACH ROW BEGIN DO SLEEP(0.001); IF \
         NEW.k = 'bad' THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'no'; END IF; END",
    ))
    .await
    .unwrap();
    let ids = s.create(&[spec(1); 20]).await.unwrap();
    let mut set = tokio::task::JoinSet::new();
    for id in ids.clone() {
        let s = s.clone();
        let bad = id == ids[7];
        set.spawn(async move {
            let mut f = Vec::new();
            write_keys(&mut f, 0, 200, 20);
            if bad {
                f = frame([(b"bad".as_slice(), 1), (b"other", 1)].into_iter());
            }
            let a = s.start_task(&s.job(id).unwrap(), 0).unwrap();
            assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }
    tokio::time::timeout(Duration::from_secs(60), s.idle()).await.expect("stuck");
    s.clean().await;
    println!("{} repeats", s.metrics.snapshot().repeats);
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(state(&s, *id).await, if i == 7 { "Failed" } else { "Succeeded" });
    }
    let r = rows(&c.database, "unique_counts").await.unwrap();
    assert!(r.len() == 19 * 200 && r.values().all(|n| *n == 1), "{}", r.len());
    check_free(&s).await.unwrap();
}

/// Many large reports of sparse jobs while the database is away. A job with known keys that comes
/// later still gets memory for its reports.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn sparse_jobs_leave_memory_for_large_reports() {
    let mut c = Config::new(database("review_grants"), 64 << 20);
    (c.cache_bytes, c.large_report_bytes, c.slots) = (2 << 20, 16 << 20, None);
    db::recreate(&c.database).await.unwrap();
    let direct = c.database.clone();
    let (port, g) = gate(c.database.port).await;
    c.database.port = port;
    let s = Service::start(c).await.unwrap();
    assert_eq!(s.free_report_memory().2, 8 << 20);
    let ids = s.create(&[spec(16), spec(16), spec(16), spec(16), spec(40)]).await.unwrap();
    g.send(Gate::Paused).unwrap();
    let mut waiting = tokio::task::JoinSet::new();
    // All ask for memory before anything shows that the jobs are sparse.
    let asked = Arc::new(tokio::sync::Semaphore::new(0));
    for (n, id) in ids[..4].iter().enumerate() {
        for t in 0..16 {
            let a = s.start_task(&s.job(*id).unwrap(), t).unwrap();
            let (s, asked) = (s.clone(), asked.clone());
            waiting.spawn(async move {
                let mut f = Vec::new();
                write_keys(&mut f, (n as u64) << 40 | u64::from(t) << 20, 20_000, 8);
                assert_eq!(s.grant(&a, f.len()).await, GrantAnswer::Granted);
                let _ = asked.acquire().await.unwrap();
                assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
            });
        }
    }
    sleep(Duration::from_millis(500)).await;
    asked.add_permits(1);
    sleep(Duration::from_millis(700)).await;
    let mut f = Vec::new();
    write_keys(&mut f, 0, 2000, 8);
    assert!(f.len() > s.config.inline_bytes);
    let hot = s.job(ids[4]).unwrap();
    let start = Instant::now();
    let mut slowest = Duration::ZERO;
    for t in 0..39 {
        let a = s.start_task(&hot, t).unwrap();
        let t = Instant::now();
        let r = tokio::time::timeout(Duration::from_secs(2), send(&s, &a, &f)).await;
        assert_eq!(r.expect("no memory for a report with known keys"), Answer::Accepted);
        slowest = slowest.max(t.elapsed());
    }
    println!("39 reports in {:?}, slowest {slowest:?}, {:?}", start.elapsed(), s.free_report_memory());
    // The cache has room for the first reports of some jobs.
    let ended = std::iter::from_fn(|| waiting.try_join_next()).map(Result::unwrap).count();
    assert!(ended <= 4, "the sparse jobs don't wait");
    g.send(Gate::Open).unwrap();
    let a = s.start_task(&hot, 39).unwrap();
    assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
    while let Some(r) = waiting.join_next().await {
        r.unwrap();
    }
    tokio::time::timeout(Duration::from_secs(60), s.idle()).await.expect("stuck");
    let r = rows(&direct, "final_unique_counts").await.unwrap();
    assert_eq!(r.len(), 4 * 16 * 20_000 + 2000);
    assert!(r.iter().all(|(k, n)| *n == if k.0 == ids[4] { 40 } else { 1 }));
    check_free(&s).await.unwrap();
}

/// Ended jobs that wrote early take turns, so a small one between large ones is the first to end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn jobs_that_wrote_early_take_turns() {
    let c = Arc::new(Config::new(database("review_turns"), 512 << 20));
    db::recreate(&c.database).await.unwrap();
    let session = db::take_over(&c).await.unwrap();
    let pool = Pool::new(1 << 30, 1);
    let (m, channel) = (Arc::new(Metrics::default()), Arc::new(Channel::new(&c)));
    let sizes = [30_000u64, 30_000, 5000, 30_000, 30_000];
    for (i, n) in sizes.iter().enumerate() {
        let id = i as u64 + 1;
        let core = JobCore::new(id);
        core.wrote_early.store(true, SeqCst);
        let key = CacheKey { job: id, idx: 0, contributor: id };
        let cache = Cache::new(key, core.clone(), pool.clone(), 64, false, false);
        for from in (0..*n).step_by(1000) {
            let mut f = Vec::new();
            write_keys(&mut f, from, 1000, 20);
            let mut w = MapWork::new(cache.clone(), decode(&f, 1).unwrap().remove(0).items);
            w.hits(&f, &m).await;
            assert!(matches!(w.misses(&f, &mut None, &m).await, Step::Done));
        }
        channel.end(Ended { core, maps: cache.drain().into_iter().collect() });
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let stop = tokio_util::sync::CancellationToken::new();
    let writer = Writer::new(c, channel, m.clone(), tx, stop.clone(), Arc::default(), session, 0);
    tokio::spawn(writer.run());
    let mut ends = Vec::new();
    for _ in sizes {
        let Some(Event::Stored(id)) = rx.recv().await else { panic!() };
        ends.push((id, m.snapshot().back_rows));
    }
    stop.cancel();
    println!("{ends:?}");
    assert!(ends[0].0 == 3 && ends[0].1 <= 26_000, "{ends:?}");
    assert!(ends[1..].iter().all(|e| e.1 > 100_000), "{ends:?}");
}

/// Transactions that are given up, before or after they took effect, count once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn slow_commits_count_once() {
    let mut c = Config::new(database("review_commits"), 32 << 20);
    c.transaction_limit = Duration::from_millis(150);
    c.rows_per_transaction = 100;
    db::recreate(&c.database).await.unwrap();
    let n = Arc::new(AtomicU64::new(0));
    // Some transactions take too long before the COMMIT, some after it took effect.
    c.hook = Some(Arc::new(move |step| {
        let slow = match step {
            "writer:inserted" => n.fetch_add(1, SeqCst) % 12 == 0,
            "writer:committed" => n.load(SeqCst) % 12 == 6,
            _ => false,
        };
        slow.then(|| {
            Box::pin(sleep(Duration::from_millis(400)))
                as std::pin::Pin<Box<dyn Future<Output = ()> + Send>>
        })
    }));
    let s = Service::start(c.clone()).await.unwrap();
    let ids = s.create(&[spec(1); 12]).await.unwrap();
    let mut f = Vec::new();
    write_keys(&mut f, 0, 1000, 20);
    for id in &ids {
        let a = s.start_task(&s.job(*id).unwrap(), 0).unwrap();
        assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
    }
    tokio::time::timeout(Duration::from_secs(100), s.idle()).await.expect("stuck");
    let m = s.metrics.snapshot();
    println!("{} repeats, {} found stored already", m.repeats, m.already);
    assert!(m.repeats > 5 && m.already > 1);
    let r = rows(&c.database, "final_unique_counts").await.unwrap();
    assert!(r.len() == 12_000 && r.values().all(|n| *n == 1), "{}", r.len());
}

/// A slowed job whose tasks are short isn't stuck behind one whose tasks keep their slots.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn free_slots_go_to_the_job_with_the_fewest() {
    let mut c = Config::new(database("review_slots"), 32 << 20);
    c.slots = Some(4);
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c).await.unwrap();
    let ids = s.create(&[spec(40), spec(20)]).await.unwrap();
    let jobs = [s.job(ids[0]).unwrap(), s.job(ids[1]).unwrap()];
    let push = |j: &Arc<spider_map_aggregator::job::Job>| {
        j.core.slow_down();
        s.scheduler.push(j, 0..j.spec.tasks);
    };
    push(&jobs[0]);
    let mut slow = Vec::new();
    while let Some(a) = s.scheduler.try_next() {
        slow.push(a);
    }
    assert_eq!(slow.len(), 4);
    push(&jobs[1]);
    assert!(s.scheduler.try_next().is_none());
    let f = frame([(b"k".as_slice(), 1)].into_iter());
    assert_eq!(send(&s, &slow.pop().unwrap(), &f).await, Answer::Accepted);
    for i in 0..20 {
        let a = s.scheduler.try_next().unwrap();
        assert_eq!(a.job.id, ids[1], "after {i} tasks");
        assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
    }
    // The other job gets the slot when nobody else wants it.
    slow.iter().for_each(|a| s.remove_instance(a));
    while let Some(a) = s.scheduler.try_next() {
        assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
    }
    tokio::time::timeout(Duration::from_secs(20), s.idle()).await.expect("stuck");
    assert!(jobs.iter().all(|j| j.core.slots.load(SeqCst) == 0));
    check_free(&s).await.unwrap();
}

/// Tasks that wait for memory when their job becomes slowed get a slot or go back at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn waiting_tasks_of_a_slowed_job_go_back() {
    let mut c = Config::new(database("review_waiting"), 32 << 20);
    c.slots = Some(4);
    db::recreate(&c.database).await.unwrap();
    let s = Service::start(c.clone()).await.unwrap();
    let id = s.submit(&[spec(40)]).await.unwrap()[0];
    let job = s.job(id).unwrap();
    let mut f = Vec::new();
    write_keys(&mut f, 0, 5000, 20);
    assert!(f.len() > c.inline_bytes);
    let mut set = tokio::task::JoinSet::new();
    let mut first = None;
    for _ in 0..40 {
        let a = s.scheduler.next().await;
        if first.is_none() {
            assert_eq!(s.grant(&a, f.len()).await, GrantAnswer::Granted);
            first = Some(a);
            continue;
        }
        let (s, n) = (s.clone(), f.len());
        set.spawn(async move { s.grant(&a, n).await });
    }
    sleep(Duration::from_millis(100)).await;
    assert!(set.try_join_next().is_none());
    job.core.slow_down();
    for _ in 0..35 {
        let x = tokio::time::timeout(Duration::from_secs(5), set.join_next()).await;
        assert_eq!(x.expect("still waits").unwrap().unwrap(), GrantAnswer::PutBack);
    }
    assert_eq!(job.core.slots.load(SeqCst), 4);
    assert!(s.scheduler.try_next().is_none());
    assert!(s.stop_tree(id, None).await.unwrap());
    set.join_all().await;
    drop((first, job));
    check_free(&s).await.unwrap();
}

/// The rest of a large job goes through several writers at once, and some of them are slow.
async fn large_rest(name: &str, broken: Option<Broken>) -> Result<(), String> {
    let mut c = Config::new(database(name), 256 << 20);
    (c.writers, c.rows_per_transaction, c.broken) = (4, 1000, broken);
    db::recreate(&c.database).await.unwrap();
    let n = AtomicU64::new(0);
    c.hook = Some(Arc::new(move |step| {
        (step == "writer:inserted" && n.fetch_add(1, SeqCst) % 5 == 0).then(|| {
            Box::pin(sleep(Duration::from_millis(60)))
                as std::pin::Pin<Box<dyn Future<Output = ()> + Send>>
        })
    }));
    let s = Service::start(c.clone()).await.unwrap();
    for _ in 0..5 {
        let id = s.create(&[spec(4)]).await.unwrap()[0];
        let mut f = Vec::new();
        for t in 0..4 {
            write_keys(&mut f, u64::from(t) * 5000, 5000, 20);
            let a = s.start_task(&s.job(id).unwrap(), t).unwrap();
            assert_eq!(send(&s, &a, &f).await, Answer::Accepted);
        }
        tokio::time::timeout(Duration::from_secs(30), s.idle()).await.expect("stuck");
        let sql = format!("SELECT COUNT(*) FROM final_unique_counts WHERE job_id = {id}");
        let have: i64 = s.db.fetch_one(sql.as_str()).await.unwrap().get(0);
        if have != 20_000 {
            return Err(format!("succeeded with {have} of 20000 rows"));
        }
    }
    let used = s.db.fetch_one("SELECT COUNT(*) FROM unique_count_batches WHERE seq > 1");
    assert_eq!(used.await.unwrap().get::<i64, _>(0), 4, "not all writers had work");
    check_free(&s).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn several_writers_share_a_large_rest() {
    large_rest("review_parts", None).await.unwrap();
    for _ in 0..10 {
        if let Err(e) = large_rest("review_parts", Some(Broken::PartsNotCounted)).await {
            println!("without a count for each part: {e}");
            return;
        }
    }
    panic!("without a count for each part: not found");
}
