//! Needs MariaDB like `exact.rs`. Restarts of the storage service at chosen and random moments.

use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::Duration;

use spider_map_aggregator::config::{Broken, Database};
use spider_map_aggregator::testkit::{
    ALL, Rng, Stop, Trouble, check, database, life, mix, random_job, tight,
};
use spider_map_aggregator::{db, proxy};
use sqlx::{Executor, Row};

fn env(n: &str, d: u64) -> u64 {
    std::env::var(n).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

async fn process(name: &str, seed: u64, step: &str, times: u64) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    let s = tokio::process::Command::new(env!("CARGO_BIN_EXE_map-aggregator-crash"))
        .args([name, &seed.to_string(), "8", "12", step, &times.to_string()])
        .stdin(Stdio::null())
        .status()
        .await
        .unwrap();
    if s.signal() == Some(9) { None } else { s.code() }
}

const STEPS: &[&str] = &[
    "report:counted", "report:hits", "report:sent", "report:waiting", "report:applied",
    "writer:taken", "writer:begun", "writer:inserted", "writer:committed", "writer:stored",
    "end:begin", "end:drained", "job:stored", "job:before-commit", "job:committed",
    "cancel:memory", "cancel:before-commit", "cancel:committed", "delete:before-commit",
    "clean:hidden", "clean:range",
];
const RESTART: &[&str] =
    &["start:fenced", "start:searched", "delete:before-commit", "start:range", "writer:inserted"];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn killed_at_every_step() {
    let mut seed = env("SEED", 100);
    let mut reached = 0;
    let mut missed = Vec::new();
    for (i, step) in STEPS.iter().enumerate() {
        for times in [1, 5] {
            let d = database("steps");
            let mut first = Some(0);
            // Some steps need a cancel at the right time.
            for _ in 0..8 {
                seed += 1;
                db::recreate(&d).await.unwrap();
                first = process("steps", seed, step, times).await;
                assert!(matches!(first, None | Some(0)), "{step}: {first:?}");
                if first.is_none() {
                    break;
                }
            }
            if first.is_none() {
                reached += 1;
            } else {
                missed.push((step, times));
            }
            let again = RESTART[(i + times as usize / 5) % RESTART.len()];
            let second = process("steps", seed, again, 1).await;
            assert!(matches!(second, None | Some(0)), "{step}, {again}: {second:?}");
            assert_eq!(process("steps", seed, "none", 1).await, Some(0), "{step}, {again}");
            check(&d).await.unwrap_or_else(|e| panic!("{step} {times}, {again}, seed {seed}: {e}"));
        }
    }
    println!("killed in {reached} of {} cases, not reached: {missed:?}", STEPS.len() * 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn killed_at_random_steps() {
    let mut kills = 0;
    let from = env("SEED", 500);
    for seed in from..from + env("SEEDS", 20) {
        let d = database("random");
        db::recreate(&d).await.unwrap();
        let mut r = Rng(seed);
        let mut n = 0;
        while n < 6 {
            let most = [30, 300, 3000][r.below(3) as usize];
            match process("random", seed, "any", 1 + r.below(most)).await {
                None => n += 1,
                Some(0) => break,
                x => panic!("seed {seed}: {x:?}"),
            }
        }
        kills += n;
        assert_eq!(process("random", seed, "none", 1).await, Some(0), "seed {seed}");
        check(&d).await.unwrap_or_else(|e| panic!("seed {seed}, {n} kills: {e}"));
    }
    println!("{kills} kills");
}

async fn has_jobs(d: &Database) -> bool {
    let Ok(mut c) = db::connect(d, d.port, false).await else {
        return false;
    };
    c.fetch_optional("SELECT 1 FROM jobs LIMIT 1").await.is_ok_and(|r| r.is_some())
}

async fn count(d: &Database, table: &str) -> i64 {
    let Ok(mut c) = db::connect(d, d.port, false).await else {
        return 0;
    };
    let row = c.fetch_one(format!("SELECT COUNT(*) FROM {table}").as_str()).await;
    row.map_or(0, |row| row.get(0))
}

#[derive(Clone, Copy, PartialEq)]
enum Cut {
    /// After some time, which can be before the first service has stored anything.
    Anywhere,

    /// After the first service has stored something.
    WithRows,

    /// The first service still runs while the second one starts.
    Late,
}

/// Two services after each other in one process, the first cut off. The first one can still have a
/// transaction under way when the second one starts.
///
/// Returns the number of rows that the first one left.
async fn cut_off(name: &str, seed: u64, broken: Option<Broken>, cut: Cut) -> Result<i64, String> {
    let d = database(name);
    db::recreate(&d).await.unwrap();
    let mut r = Rng(seed);
    let jobs: Vec<_> = (0..10).map(|i| random_job(mix(seed * 77 + i), 2)).collect();
    let mut c = tight(d.clone(), &mut Rng(seed));
    c.broken = broken;
    let calm = Trouble { slow_us: 2000, ..Trouble::default() };
    let mut first = c.clone();
    if broken == Some(Broken::LooksForRowsBeforeFence) {
        first.broken = None;
    }
    let ms = 60 + r.below(250) + if broken.is_some() { 20 * seed } else { 0 };
    let mut old = None;
    let mut left = 0;
    if cut == Cut::Late {
        // The old writer stops for a while just before a COMMIT, while the new service starts.
        let n = AtomicU64::new(0);
        let at = 1 + r.below(12);
        first.hook = Some(Arc::new(move |s| {
            (s == "writer:inserted" && n.fetch_add(1, SeqCst) + 1 == at).then(|| {
                Box::pin(tokio::time::sleep(Duration::from_millis(900)))
                    as std::pin::Pin<Box<dyn Future<Output = ()> + Send>>
            })
        }));
        let jobs = jobs.clone();
        let running = tokio::spawn(life(first, jobs, calm, seed, Some(Stop::AfterMillis(4000))));
        // The old service has to be the first one, however long its start takes.
        while !running.is_finished() && !has_jobs(&d).await {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        old = Some(running);
        tokio::time::sleep(Duration::from_millis(ms)).await;
    } else {
        let stop = match cut {
            Cut::WithRows => Stop::AfterTransactions(1 + r.below(40)),
            _ => Stop::AfterMillis(ms),
        };
        life(first, jobs, calm, seed, Some(stop)).await?;
        left = count(&d, "unique_counts").await;
    }
    let r = life(c, Vec::new(), calm, seed + 1, None).await;
    if let Some(o) = old {
        let _ = o.await;
    }
    r?;
    check(&d).await.map(|_| left)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn cut_off_anywhere() {
    for cut in [Cut::Anywhere, Cut::WithRows] {
        let mut left = Vec::new();
        for seed in 0..env("SEEDS", 15) {
            let rows = cut_off("cut", seed, None, cut).await;
            left.push(rows.unwrap_or_else(|e| panic!("{seed}: {e}")));
        }
        println!("rows left by the first service: {left:?}");
        if cut == Cut::WithRows {
            assert!(left.iter().filter(|n| **n > 0).count() * 2 > left.len(), "{left:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn the_old_service_still_commits() {
    for seed in 0..env("SEEDS", 10) {
        cut_off("late", seed, None, Cut::Late).await.unwrap_or_else(|e| panic!("{seed}: {e}"));
    }
}

async fn broken_connections(name: &str, seed: u64, broken: Option<Broken>) -> Result<u64, String> {
    let d = database(name);
    db::recreate(&d).await.unwrap();
    let (port, faults) = proxy::start(d.port, 12).await;
    let mut c = tight(d.clone(), &mut Rng(seed));
    c.database.writer_port = Some(port);
    c.broken = broken;
    c.evicted_rows_per_transaction = 1000;
    let jobs: Vec<_> = (0..6).map(|i| random_job(mix(seed * 99 + i), 1)).collect();
    life(c, jobs, Trouble::default(), seed, None).await?;
    check(&d).await?;
    let f: Vec<u64> = faults.iter().map(|f| f.load(SeqCst)).collect();
    println!("faults {f:?}");
    Ok(f.iter().sum())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn connections_break() {
    let mut n = 0;
    for seed in 0..env("SEEDS", 5) {
        n += broken_connections("proxy", seed, None).await.unwrap_or_else(|e| panic!("{seed}: {e}"));
    }
    assert!(n > 20, "{n} faults");
}

/// A service that stops as soon as no job is left, while its writer is slow.
async fn slow_writer(seed: u64, broken: Option<Broken>) -> Result<(), String> {
    let d = database("bug");
    db::recreate(&d).await.unwrap();
    let mut c = tight(d.clone(), &mut Rng(seed));
    c.broken = broken;
    c.hook = Some(Arc::new(|s| {
        (s == "writer:taken").then(|| {
            Box::pin(tokio::time::sleep(Duration::from_millis(50)))
                as std::pin::Pin<Box<dyn Future<Output = ()> + Send>>
        })
    }));
    let jobs = (0..3).map(|i| random_job(mix(seed * 55 + i), 1)).collect();
    life(c, jobs, Trouble::default(), seed, None).await?;
    check(&d).await.map(|_| ())
}

/// Every broken rule must give a wrong result in at least one of some runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn the_tests_find_mistakes() {
    use Broken::*;
    let mut undetected = Vec::new();
    slow_writer(0, None).await.unwrap();
    for b in [
        OldRowsKept, TasksBeforeDelete, OneRowPerKey, DeletesWholeMap, NoFence,
        LooksForRowsBeforeFence, NoBatchNumber, EndIgnoresReports, EndIgnoresWriter,
        RepeatedReportCounts, CleanerIgnoresRoot,
    ] {
        let mut found = None;
        for seed in 0..env("TRIES", 25) {
            let r = match b {
                OldRowsKept | TasksBeforeDelete | OneRowPerKey | DeletesWholeMap => {
                    cut_off("bug", seed, Some(b), Cut::WithRows).await.map(|_| ())
                }
                NoFence | LooksForRowsBeforeFence => {
                    cut_off("bug", seed, Some(b), Cut::Late).await.map(|_| ())
                }
                EndIgnoresWriter => slow_writer(seed, Some(b)).await,
                NoBatchNumber => broken_connections("bug", seed, Some(b)).await.map(|_| ()),
                _ => {
                    let d = database("bug");
                    db::recreate(&d).await.unwrap();
                    let mut c = tight(d.clone(), &mut Rng(seed));
                    c.broken = Some(b);
                    let jobs = (0..8).map(|i| random_job(mix(seed * 55 + i), 2)).collect();
                    match life(c, jobs, ALL, seed, None).await {
                        Ok(()) => check(&d).await.map(|_| ()),
                        e => e,
                    }
                }
            };
            if let Err(e) = r {
                found = Some((seed, e));
                break;
            }
        }
        match found {
            Some((seed, e)) => println!("{b:?}: found with seed {seed}: {}", e.chars().take(150).collect::<String>()),
            None => {
                println!("{b:?}: NOT FOUND");
                undetected.push(b);
            }
        }
    }
    assert!(undetected.is_empty(), "{undetected:?}");
}

/// Kills the server itself, `MAP_AGGREGATOR_CONTAINER`, so it must run alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB in a container of its own"]
async fn server_is_killed() {
    let Ok(container) = std::env::var("MAP_AGGREGATOR_CONTAINER") else {
        println!("skipped: MAP_AGGREGATOR_CONTAINER isn't set");
        return;
    };
    let d = database("server");
    db::recreate(&d).await.unwrap();
    let mut c = tight(d.clone(), &mut Rng(3));
    c.evicted_rows_per_second = 20_000;
    let jobs: Vec<_> = (0..30).map(|i| random_job(mix(4000 + i), 2)).collect();
    let run = tokio::spawn(life(c, jobs, ALL, 3, None));
    let docker = async |a: &[&str]| {
        let s = tokio::process::Command::new("docker").args(a).stdout(Stdio::null()).status();
        assert!(s.await.unwrap().success());
    };
    let mut kills = 0;
    while !run.is_finished() && kills < 4 {
        tokio::time::sleep(Duration::from_millis(1700)).await;
        if run.is_finished() {
            break;
        }
        docker(&["kill", "-s", "KILL", &container]).await;
        docker(&["start", &container]).await;
        kills += 1;
        for _ in 0..200 {
            if db::connect(&d, d.port, false).await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    run.await.unwrap().unwrap();
    println!("server killed {kills} times: {:?}", check(&d).await.unwrap());
    assert!(kills > 1);
}
