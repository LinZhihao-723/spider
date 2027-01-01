//! `SIGKILL` of the storage service while the tasks of jobs run that aren't stored yet.

use std::collections::BTreeMap;

use crate::mistakes::tree;
use crate::plan::Plan;
use crate::service::Life;
use crate::storage_kills::random_jobs;
use crate::storage_kills::tight;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::WRONG_KEYS;
use crate::world::mix;

const STEPS: &[&str] = &[
    "CommitterCreateRootBeforeStart",
    "CommitterCreateRootAfterEarlyPublication",
    "CommitterCreateRootAfterInsert",
    "CommitterRoundAfterEarlyPublication",
    "CommitterRoundBeforeDbWrite",
    "transition:before-commit",
    "transition:committed",
    "report:sent",
    "report:applied",
    "end:begin",
    "end:computed",
    "end:drained",
    "writer:inserted",
    "JobEventAfterSubmit",
    "CommitterBeforeReceive",
];

/// Jobs are stored this late after their tasks were published, so that many tasks end before.
fn late_writes(random: &mut Random) -> String {
    let delay = [5, 40, 150][random.below(3) as usize];
    format!("CommitterCreateRootBeforeStart={delay};CommitterRoundBeforeDbWrite={delay}")
}

fn jobs(seed: u64) -> Vec<JobSpec> {
    let mut jobs = random_jobs(seed, 12);
    jobs.extend((0..4).map(|n| JobSpec::of(seed + n, 10, &[Shape::New(3000), Shape::Same])));
    jobs.extend((0..4).map(|n| tree(seed * 100 + n)));
    jobs
}

async fn plan(name: &str, port: u16, seed: u64) -> (Plan, Random) {
    let mut random = Random(mix(seed ^ 0x9e0));
    let mut plan = Plan::new(name, port, seed, jobs(seed)).await;
    plan.setup.early_publication = true;
    plan.setup.settings = tight(&mut random);
    plan.last.delays = late_writes(&mut random);
    (plan, random)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn killed_while_jobs_are_not_stored() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 900);
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(6));
    let mut set = tokio::task::JoinSet::new();
    let cases = STEPS.iter().flat_map(|step| [1, 3, 10].map(|num_hits| (*step, num_hits)));
    for (number, (step, num_hits)) in cases.enumerate() {
        let slots = slots.clone();
        let seed = seed + number as u64;
        set.spawn(async move {
            let _slot = slots.acquire_owned().await.unwrap();
            let name = format!("provisional_{}_{num_hits}", step.replace([':', '-'], "_"));
            let (mut plan, mut random) = plan(&name, port, seed).await;
            plan.lives = vec![
                Life::killed_at(step, num_hits),
                Life::killed_at(STEPS[random.below(STEPS.len() as u64) as usize], num_hits),
                Life::killed_after(100 + random.below(600)),
            ];
            for life in &mut plan.lives {
                life.delays = late_writes(&mut random);
            }
            (step, num_hits, plan.run().await)
        });
    }
    let mut kills: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        match result.unwrap() {
            (_, _, Ok(outcome)) => {
                for step in outcome.kills {
                    *kills.entry(step).or_default() += 1;
                }
            }
            (step, num_hits, Err(error)) => failures.push(format!("{step}#{num_hits}: {error}")),
        }
    }
    println!("{} kills: {kills:?}", kills.values().sum::<usize>());
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    assert!(STEPS.iter().all(|step| kills.contains_key(*step)), "{kills:?}");
}

/// Without the rule that pairs wait until their job is stored, pairs of jobs that were never stored
/// stay in the maps of their ancestors, and the cleaner deletes pairs of jobs that still run.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn the_test_notices_pairs_that_are_stored_before_their_job() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let run = async |seed: u64, settings: &str| {
        let (mut plan, mut random) = plan("provisional_mistake", port, seed).await;
        plan.jobs = (0..6).map(|n| tree(seed * 100 + n)).collect();
        plan.setup.settings = format!("{};{settings}", plan.setup.settings);
        plan.lives = (0..4)
            .map(|_| Life {
                delays: "CommitterRoundBeforeDbWrite=150".to_owned(),
                ..Life::killed_at("writer:committed", 1 + random.below(20))
            })
            .collect();
        plan.run().await
    };
    for seed in 0..crate::number("TRIES", 15) {
        let Err(error) = run(seed, "broken=PairsNotHeld").await else {
            continue;
        };
        println!("seed {seed}: {}", error.chars().take(300).collect::<String>());
        if error.contains(WRONG_KEYS) || error.contains("added to job") {
            run(seed, "").await.unwrap_or_else(|error| panic!("without the mistake: {error}"));
            return;
        }
    }
    panic!("the mistake wasn't noticed");
}
