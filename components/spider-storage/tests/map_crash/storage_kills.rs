//! `SIGKILL` of the storage service at named steps and at random moments.

use std::collections::BTreeMap;

use crate::plan::Plan;
use crate::service::Life;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::mix;

const STEPS: &[&str] = &[
    "RegisterJobAfterInsert",
    "CreateInstanceBeforePoolSend",
    "TaskFailureBeforeSubmit",
    "TaskSuccessAfterTcbFlip",
    "TaskSuccessBeforeMapsApply",
    "report:counted",
    "report:hits",
    "report:sent",
    "report:waiting",
    "report:applied",
    "prepare:waiting",
    "writer:taken",
    "writer:begun",
    "writer:inserted",
    "writer:committed",
    "writer:stored",
    "end:begin",
    "end:computed",
    "end:drained",
    "TaskSuccessBeforeOutputsCommit",
    "JobEventAfterSubmit",
    "CommitterBeforeReceive",
    "CommitterBeforeMapOutcome",
    "outcome:computed",
    "transition:before-commit",
    "transition:committed",
    "CommitterRoundAfterDbWrite",
    "delete:before-commit",
    "clean:hidden",
    "clean:range",
];

/// Steps of a start that finds old rows.
const RESTART: &[&str] = &[
    "start:searched",
    "delete:before-commit",
    "start:range",
    "start:purged",
    "writer:inserted",
    "transition:committed",
];

/// Little memory, so that every way is used.
pub fn tight(random: &mut Random) -> String {
    format!(
        "cache_bytes={};channel_bytes={};rows_per_transaction={};evicted_rows_per_transaction={};\
         delete_range={}",
        32 << (10 + random.below(6)),
        (64 << 10) * (1 + random.below(6)),
        [300, 10_000][random.below(2) as usize],
        [100, 1000][random.below(2) as usize],
        [50, 10_000][random.below(2) as usize],
    )
}

pub fn random_jobs(seed: u64, num_jobs: u64) -> Vec<JobSpec> {
    (0..num_jobs).map(|number| JobSpec::random(mix(seed * 1000 + number))).collect()
}

/// Every step at its first and at a later hit. The next life ends at a step of the restart, and the
/// one after it at a random step.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn killed_at_every_step() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let mut kills: BTreeMap<String, usize> = BTreeMap::new();
    let mut missed = Vec::new();
    let mut cases = Vec::new();
    for step in STEPS {
        for num_hits in [1, 4, 12] {
            cases.push((cases.len() as u64, *step, num_hits));
        }
    }
    let seed = crate::number("SEED", 100);
    let mut set = tokio::task::JoinSet::new();
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(6));
    for (number, step, num_hits) in cases {
        let slots = slots.clone();
        set.spawn(async move {
            let _slot = slots.acquire_owned().await.unwrap();
            let mut random = Random(mix(seed ^ number << 20));
            let name = format!("step_{}_{num_hits}", step.replace([':', '-'], "_"));
            let mut jobs = random_jobs(seed + number, 16);
            if step.starts_with("clean") || step.starts_with("delete") || step.contains("Failure") {
                jobs.extend((0..14).map(|n| JobSpec {
                    ending: Ending::Failure(11),
                    ..JobSpec::of(seed + n, 12, &[Shape::New(3000)])
                }));
            }
            if step == "prepare:waiting" {
                // Large reports, for which there is memory for two at once.
                jobs.extend((0..6).map(|n| JobSpec::of(seed + n, 8, &[Shape::Frame(400_000)])));
            }
            let mut plan = Plan::new(&name, port, seed + number, jobs).await;
            plan.setup.settings = tight(&mut random);
            plan.lives = vec![
                Life::killed_at(step, num_hits),
                Life::killed_at(RESTART[(number as usize) % RESTART.len()], 1),
                Life::killed_at("any", 1 + random.below(3000)),
            ];
            (step, num_hits, plan.run().await)
        });
    }
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        let (step, num_hits, result) = result.unwrap();
        match result {
            Ok(outcome) => {
                if outcome.kills.first().map(String::as_str) != Some(step) {
                    missed.push(format!("{step}#{num_hits}"));
                }
                for step in outcome.kills {
                    *kills.entry(step).or_default() += 1;
                }
            }
            Err(error) => failures.push(format!("{step}#{num_hits}: {error}")),
        }
    }
    println!("{} kills: {kills:?}", kills.values().sum::<usize>());
    println!("not reached: {missed:?}");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Up to eight kills per run, at any step or from outside at any time, also during the start.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn killed_at_random_moments() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 500);
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(6));
    let mut set = tokio::task::JoinSet::new();
    for seed in seed..seed + crate::number("SEEDS", 40) {
        let slots = slots.clone();
        set.spawn(async move {
            let _slot = slots.acquire_owned().await.unwrap();
            let mut random = Random(mix(seed));
            let num_jobs = [10, 30, 100, 400][random.below(4) as usize];
            let mut plan =
                Plan::new(&format!("random_{seed}"), port, seed, random_jobs(seed, num_jobs)).await;
            if random.chance(70) {
                plan.setup.settings = tight(&mut random);
            }
            plan.lives = (0..3 + random.below(6))
                .map(|_| {
                    let most = [60, 300, 1500][random.below(3) as usize];
                    if random.chance(50) {
                        Life::killed_after(random.below(most))
                    } else {
                        Life::killed_at("any", 1 + random.below(10 * most))
                    }
                })
                .collect();
            (seed, plan.run().await)
        });
    }
    let mut num_kills = 0;
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        match result.unwrap() {
            (seed, Ok(outcome)) => {
                num_kills += outcome.kills.len();
                println!("seed {seed}: {} kills, {}", outcome.kills.len(), outcome.summary);
            }
            (seed, Err(error)) => failures.push(format!("seed {seed}: {error}")),
        }
    }
    println!("{num_kills} kills");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
