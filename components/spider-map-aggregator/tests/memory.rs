//! Needs MariaDB like `exact.rs`. All memory of the process counts against the limit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use spider_map_aggregator::alloc::{self, Counting};
use spider_map_aggregator::config::Config;
use spider_map_aggregator::db;
use spider_map_aggregator::job::JobSpec;
use spider_map_aggregator::service::{Answer, GrantAnswer, Service};
use spider_map_aggregator::testkit::{Rng, check_free, database, write_keys};
use sqlx::{Executor, Row};

#[global_allocator]
static A: Counting = Counting;

fn resident() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let l = s.lines().find(|l| l.starts_with("RssAnon")).unwrap();
    l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() << 10
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn the_limit_holds_for_all_memory() {
    alloc::enable();
    let most = Arc::new(AtomicU64::new(0));
    let m = most.clone();
    std::thread::spawn(move || {
        loop {
            m.fetch_max(resident(), Relaxed);
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    for (limit, len, sparse_tasks) in
        [(32, 20, 15), (64, 20, 15), (64, 200, 15), (64, 700, 15), (128, 8, 60)]
    {
        let mut c = Config::new(database("memory"), limit << 20);
        c.evicted_rows_per_second = 1_000_000;
        db::recreate(&c.database).await.unwrap();
        let s = Service::start(c).await.unwrap();
        // Small maps that need more memory than there is, four sparse jobs and a hot one.
        let (small, sparse) = (400, 4);
        let mut specs = vec![JobSpec { tasks: 20, maps: 1, payload: 0 }; small];
        specs.extend(vec![JobSpec { tasks: sparse_tasks, maps: 1, payload: 1 }; sparse]);
        specs.push(JobSpec { tasks: 200, maps: 1, payload: 2 });
        let largest = s.config.max_report();
        let keys = move |p: u64| -> u64 {
            let n = [1000, 20_000, 10_000][p as usize] / if len > 100 { 8 } else { 1 };
            n.min((largest / (len + 10) - 1) as u64)
        };
        let mut set = tokio::task::JoinSet::new();
        let ready = Arc::new(tokio::sync::Barrier::new(129));
        for i in 0..128 {
            let (s, ready) = (s.clone(), ready.clone());
            set.spawn(async move {
                let mut f = Vec::new();
                write_keys(&mut f, 0, (0..3).map(keys).max().unwrap(), len);
                let mut r = Rng(i);
                ready.wait().await;
                loop {
                    let a = s.scheduler.next().await;
                    let (p, t) = (a.job.spec.payload, u64::from(a.task));
                    let from = a.job.id << 40 | if p == 1 { t << 20 } else { 0 };
                    write_keys(&mut f, from, keys(p), len);
                    if r.chance(3) {
                        s.remove_instance(&a);
                        continue;
                    }
                    if f.len() > s.config.inline_bytes {
                        assert_ne!(s.grant(&a, f.len()).await, GrantAnswer::TooLarge);
                    }
                    while s.report(&a, &f, &[]).await == Answer::Busy {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                }
            });
        }
        let ids = s.create(&specs).await.unwrap();
        ready.wait().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let before = alloc::live();
        alloc::reset_peak();
        let resident_before = resident();
        most.store(0, Relaxed);
        for id in &ids {
            let j = s.job(*id).unwrap();
            s.scheduler.push(&j, 0..j.spec.tasks);
        }
        let mut last = s.metrics.snapshot().back_rows;
        while tokio::time::timeout(Duration::from_secs(20), s.idle()).await.is_err() {
            let now = s.metrics.snapshot();
            assert!(now.back_rows > last, "stuck: {now:?}");
            last = now.back_rows;
        }
        let peak = alloc::peak() - before;
        let more = most.load(Relaxed).saturating_sub(resident_before);
        set.abort_all();
        while set.join_next().await.is_some() {}
        let m = s.metrics.snapshot();
        println!(
            "limit {limit} MiB, keys of {len} bytes: peak {:.1} MiB, resident {:.1}, cache {:.1} of {:.1}; {} \
             early rows, {} at the end, {} shrinks",
            peak as f64 / f64::from(1 << 20),
            more as f64 / f64::from(1 << 20),
            s.pool.peak() as f64 / f64::from(1 << 20),
            s.pool.cap() as f64 / f64::from(1 << 20),
            m.back_rows, m.front_rows, m.shrinks
        );
        assert!(peak <= (limit << 20) as i64);
        assert!(more <= (limit << 20) as u64 * 105 / 100, "{more}");
        assert!(m.back_rows > 0);
        let r = s
            .db
            .fetch_one("SELECT COUNT(*), CAST(SUM(n) AS SIGNED) FROM final_unique_counts")
            .await
            .unwrap();
        let n = |p: u64, tasks: u64, jobs: u64| (keys(p) * jobs, keys(p) * jobs * tasks);
        let all = [n(0, 20, small as u64), n(1, 1, u64::from(sparse_tasks) * sparse as u64), n(2, 200, 1)];
        let want = all.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        assert_eq!((r.get::<i64, _>(0) as u64, r.get::<i64, _>(1) as u64), want);
        check_free(&s).await.unwrap();
        s.shut_down().await;
    }
}
