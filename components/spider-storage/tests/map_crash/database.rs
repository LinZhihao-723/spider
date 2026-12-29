//! A database that breaks connections, can't be reached, or is killed.

use std::process::Stdio;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use spider_map_aggregator::proxy;
use spider_map_aggregator::proxy::Gate;
use tokio::process::Command;
use tokio::task::JoinSet;

use crate::plan::Plan;
use crate::storage_kills::random_jobs;
use crate::storage_kills::tight;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::mix;

/// Runs jobs while one in 12 transactions and statements of the writers loses its connection,
/// before or after the server got it.
///
/// # Returns
///
/// The number of broken connections on success.
pub async fn broken_writers(plan: &str, seed: u64, port: u16, settings: &str) -> Result<u64, String> {
    let (writer_port, faults) = proxy::start(port, 12).await;
    let mut random = Random(mix(seed));
    let mut plan = Plan::new(plan, port, seed, random_jobs(seed, 25)).await;
    plan.setup.settings = format!("{};writer_port={writer_port};{settings}", tight(&mut random));
    plan.run().await?;
    Ok(faults.iter().map(|count| count.load(SeqCst)).sum())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn connections_of_the_writers_break() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let mut set = JoinSet::new();
    let seed = crate::number("SEED", 0);
    for seed in seed..seed + crate::number("SEEDS", 8) {
        set.spawn(async move {
            broken_writers(&format!("writers_{seed}"), seed, port, "")
                .await
                .unwrap_or_else(|error| panic!("seed {seed}: {error}"))
        });
    }
    let num_faults: u64 = set.join_all().await.iter().sum();
    println!("{num_faults} connections broken");
    assert!(num_faults > 40);
}

/// All connections of the service break or stall now and then. The service may end, and is started
/// again then.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn all_connections_break_or_stall() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let mut set = JoinSet::new();
    let seed = crate::number("SEED", 0);
    for seed in seed..seed + crate::number("SEEDS", 8) {
        set.spawn(async move {
            let mut random = Random(mix(seed ^ 0xda7a));
            let (db_port, gate) = proxy::gate(port).await;
            let mut plan =
                Plan::new(&format!("gate_{seed}"), port, seed, random_jobs(seed, 60)).await;
            plan.setup.settings = tight(&mut random);
            plan.setup.db_port = db_port;
            plan.may_fail = true;
            let trouble = tokio::spawn(async move {
                for _ in 0..8 {
                    tokio::time::sleep(Duration::from_millis(100 + random.below(700))).await;
                    let (state, ms) = match random.below(3) {
                        0 => (Gate::Paused, random.below(2000)),
                        _ => (Gate::Down, random.below(500)),
                    };
                    gate.send_replace(state);
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                    gate.send_replace(Gate::Open);
                }
                gate
            });
            let outcome = plan.run().await.unwrap_or_else(|error| panic!("seed {seed}: {error}"));
            trouble.abort();
            println!(
                "seed {seed}: the service ended {} times, {}",
                outcome.num_failures, outcome.summary
            );
            outcome.num_failures
        });
    }
    let num_failures: usize = set.join_all().await.iter().sum();
    println!("the service ended {num_failures} times");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a container with a MariaDB that is killed"]
async fn the_database_is_killed() {
    let (Some(_), Ok(container), port) = (
        crate::db_port(),
        std::env::var("SPIDER_CRASH_KILL_DB"),
        crate::number("SPIDER_CRASH_KILL_DB_PORT", 0) as u16,
    ) else {
        println!("skipped: SPIDER_CRASH_KILL_DB isn't set");
        return;
    };
    let seed = crate::number("SEED", 40);
    for seed in seed..seed + crate::number("SEEDS", 3) {
        let mut random = Random(mix(seed));
        let mut jobs = random_jobs(seed, 60);
        // Long enough for all kills.
        jobs.extend((0..6).map(|number| JobSpec {
            ending: if number == 0 { Ending::Failure(0) } else { Ending::Success },
            ..JobSpec::of(seed + number, 150, &[Shape::New(4000), Shape::Same])
        }));
        let mut plan = Plan::new(&format!("killed_{seed}"), port, seed, jobs).await;
        plan.setup.settings = tight(&mut random);
        plan.may_fail = true;
        let container = container.clone();
        let kills = tokio::spawn(async move {
            let docker = async |arguments: &[&str]| {
                let status = Command::new("docker")
                    .args(arguments)
                    .stdout(Stdio::null())
                    .kill_on_drop(true)
                    .status();
                assert!(status.await.unwrap().success());
            };
            let mut num_kills = 0;
            loop {
                tokio::time::sleep(Duration::from_millis(1200 + random.below(2000))).await;
                if num_kills < 5 {
                    docker(&["kill", "-s", "KILL", &container]).await;
                    docker(&["start", &container]).await;
                    num_kills += 1;
                    println!("kill {num_kills}");
                }
            }
        });
        let outcome = plan.run().await;
        kills.abort();
        let outcome = outcome.unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        println!(
            "seed {seed}: the service ended {} times, {}",
            outcome.num_failures, outcome.summary
        );
    }
}
