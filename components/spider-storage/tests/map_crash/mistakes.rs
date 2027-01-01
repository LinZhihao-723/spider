//! Mistakes planted into the service, each of which breaks one of the rules that keep maps exactly
//! once. The tests must notice every one of them.

use crate::database::broken_writers;
use crate::old_service;
use crate::plan::Plan;
use crate::service::Life;
use crate::storage_kills::random_jobs;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::LEFT_ROWS;
use crate::world::Random;
use crate::world::Shape;
use crate::world::WRONG_KEYS;
use crate::world::WRONG_OUTCOME;
use crate::world::mix;

/// A job with a large map to which its children add too. The last child fails in some.
pub fn tree(seed: u64) -> JobSpec {
    let mut job = JobSpec::of(seed, 3, &[Shape::Returning, Shape::Same]);
    let num_children = 6;
    job.children = (0..num_children)
        .map(|n| {
            let mut child = JobSpec::of(seed ^ (n + 1) << 32, 6, &[Shape::Returning]);
            child.num_inherited = 3;
            child.inherited = vec![(1, Shape::New(2000)), (2, Shape::Same)];
            if n + 1 == num_children && seed % 3 == 0 {
                child.ending = Ending::Failure(5);
            }
            (n as usize / 2, child)
        })
        .collect();
    job
}

/// Runs jobs with many rows through some kills.
async fn kills(
    name: &str,
    port: u16,
    seed: u64,
    settings: &str,
    delays: &str,
    looks_late: bool,
    has_children: bool,
) -> Result<(), String> {
    let mut random = Random(mix(seed ^ 0xb06));
    let mut jobs = random_jobs(seed, 10);
    jobs.extend((0..4).map(|n| JobSpec::of(seed + n, 10, &[Shape::New(3000), Shape::Same])));
    if has_children {
        jobs = (0..6).map(|n| tree(seed * 100 + n)).collect();
    }
    let mut plan = Plan::new(name, port, seed, jobs).await;
    plan.setup.settings = format!("cache_bytes=65536;delete_range=50;{settings}");
    plan.looks_late = looks_late;
    let life = |life| Life {
        delays: delays.to_owned(),
        ..life
    };
    plan.lives = (0..5).map(|_| life(Life::killed_after(100 + random.below(500)))).collect();
    plan.last = life(Life::default());
    plan.run().await.map(|_| ())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn the_tests_notice_planted_mistakes() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let mut undetected = Vec::new();
    // Rule, mistake, and whether only the rows in the end are compared. The rules above 4 are about
    // jobs with children: a row for each contributor, only the running ones lose theirs at a
    // restart, and a tree that ends badly loses all.
    for (rule, mistake, looks_late) in [
        (1, "EndIgnoresWriter", false),
        (1, "EndIgnoresWriter", true),
        (1, "EndIgnoresReports", false),
        (1, "EndIgnoresReports", true),
        (2, "OldRowsKept", true),
        (2, "TasksBeforeDelete", true),
        (3, "NoFence", false),
        (4, "NoBatchNumber", false),
        (5, "OneRowPerKey", true),
        (5, "DeletesWholeMap", true),
        (6, "CleanerIgnoresRoot", true),
    ] {
        let what = format!("rule {rule}, {mistake}, only the end: {looks_late}");
        let broken = format!("broken={mistake}");
        let delays = match rule {
            1 => "writer:taken=40",
            2 => "start:range=10",
            _ => "",
        };
        let run = async |seed: u64, settings: &str| -> Result<(), String> {
            let name = format!("mistake_{mistake}_{looks_late}");
            match rule {
                3 => {
                    let plan = Plan::new(&name, port, seed, random_jobs(seed, 20)).await;
                    let paused = old_service::run(plan, Some("writer:inserted"), settings).await?;
                    if paused.step.is_none() {
                        println!("{what}: seed {seed} wasn't paused");
                    }
                    Ok(())
                }
                4 => broken_writers(&name, seed, port, settings).await.map(|_| ()),
                _ => kills(&name, port, seed, settings, delays, looks_late, rule > 4).await,
            }
        };
        let mut found = false;
        for seed in 0..crate::number("TRIES", 15) {
            let Err(error) = run(seed, &broken).await else {
                continue;
            };
            // Another failure would only be a side effect of the delays or the restarts.
            let expected: &[&str] = match rule {
                6 => &[LEFT_ROWS],
                _ => &[WRONG_KEYS, WRONG_OUTCOME],
            };
            if !expected.iter().any(|expected| error.contains(expected)) {
                println!("{what}: seed {seed}: not wrong: {}", error.lines().next().unwrap_or(""));
                continue;
            }
            found = true;
            println!("{what}: seed {seed}: {}", error.chars().take(300).collect::<String>());
            run(seed, "").await.unwrap_or_else(|error| panic!("without a mistake: {error}"));
            break;
        }
        if !found {
            println!("{what}: NOT NOTICED");
            undetected.push(what);
        }
    }
    assert!(undetected.is_empty(), "{undetected:?}");
}
