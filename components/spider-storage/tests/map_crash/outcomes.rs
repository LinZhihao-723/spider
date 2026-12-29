//! `SIGKILL` at the steps that compute and store what maps leave behind instead of their pairs.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::plan::Plan;
use crate::service::Life;
use crate::storage_kills::tight;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::mix;
use crate::world::random_outcome;
use crate::world::random_shape;

/// How the outcomes of all jobs come about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// In memory, since no pair is ever stored.
    Fits,

    /// From stored pairs, since some were evicted.
    Evicted,

    /// From stored pairs, since children add to the maps of their ancestors.
    Children,

    /// Both at once.
    EvictedChildren,
}

const IN_MEMORY: &[&str] = &[
    "end:begin",
    "end:computed",
    "end:drained",
    "TaskSuccessBeforeOutputsCommit",
    "transition:before-commit",
    "transition:committed",
    "CommitterRoundAfterDbWrite",
];

const FROM_ROWS: &[&str] = &[
    "writer:inserted",
    "writer:committed",
    "TaskSuccessBeforeOutputsCommit",
    "CommitterBeforeMapOutcome",
    "outcome:computed",
    "transition:before-commit",
    "transition:committed",
    "CommitterRoundAfterDbWrite",
    "clean:hidden",
    "delete:before-commit",
    "clean:range",
];

/// Three kills at the steps of a way, and one at any step.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn outcomes_survive_kills_at_every_step() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 1300);
    let slots = Arc::new(Semaphore::new(6));
    let mut set = JoinSet::new();
    let mut number = 0;
    for (way, steps) in [
        (Way::Fits, IN_MEMORY),
        (Way::Evicted, FROM_ROWS),
        (Way::Children, FROM_ROWS),
        (Way::EvictedChildren, FROM_ROWS),
    ] {
        for step in steps {
            for num_hits in [1, 3, 9] {
                number += 1;
                let (slots, seed) = (slots.clone(), seed + number);
                set.spawn(async move {
                    let _slot = slots.acquire_owned().await.unwrap();
                    let mut random = Random(mix(seed ^ 0x0c));
                    let name = format!("outcome_{way:?}_{number}").to_lowercase();
                    let jobs = jobs(way, seed, &mut random);
                    let mut plan = Plan::new(&name, port, seed, jobs).await;
                    if matches!(way, Way::Evicted | Way::EvictedChildren) {
                        plan.setup.settings = format!("{};cache_bytes=65536;", tight(&mut random));
                    }
                    plan.setup.settings += "delete_range=50";
                    let mut other = || steps[random.below(steps.len() as u64) as usize];
                    plan.lives = vec![
                        Life::killed_at(step, num_hits),
                        Life::killed_at(other(), 1),
                        Life::killed_at(other(), 2),
                        Life::killed_at("any", 1 + random.below(1500)),
                    ];
                    (way, step, num_hits, plan.run().await)
                });
            }
        }
    }
    let mut kills: BTreeMap<String, usize> = BTreeMap::new();
    let mut missed = Vec::new();
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        let (way, step, num_hits, result) = result.unwrap();
        let what = format!("{way:?}, {step}#{num_hits}");
        match result {
            Ok(outcome) => {
                if outcome.kills.first().map(String::as_str) != Some(*step) {
                    if num_hits == 1 {
                        failures.push(format!("{what}: not reached"));
                    }
                    missed.push(what);
                }
                for step in outcome.kills {
                    *kills.entry(format!("{way:?} {step}")).or_default() += 1;
                }
            }
            Err(error) => failures.push(format!("{what}: {error}")),
        }
    }
    println!("{} kills: {kills:?}", kills.values().sum::<usize>());
    println!("not reached: {missed:?}");
    let wrong_way = |way: &str, step: &str| kills.contains_key(&format!("{way} {step}"));
    assert!(!wrong_way("Fits", "CommitterBeforeMapOutcome") && !wrong_way("Fits", "writer:taken"));
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

fn jobs(way: Way, seed: u64, random: &mut Random) -> Vec<JobSpec> {
    (0..14)
        .map(|number| {
            let seed = mix(seed * 100 + number);
            let num_tasks = 2 + random.below(5) as usize;
            let mut job = match way {
                Way::Fits => {
                    JobSpec::of(seed, num_tasks, &[Shape::Same, Shape::Odd, Shape::Empty])
                }
                Way::Evicted => {
                    JobSpec::of(seed, 6, &[Shape::New(4000), Shape::Long, random_shape(random)])
                }
                Way::Children | Way::EvictedChildren => {
                    let shapes = [random_shape(random), Shape::Returning];
                    let mut job = JobSpec::of(seed, num_tasks, &shapes);
                    job.add_children(random, number == 0);
                    job
                }
            }
            .with_results(|| random_outcome(random));
            job.with_commit = random.chance(30);
            job.with_cleanup = random.chance(20);
            if number == 1 {
                job.ending = Ending::Cancel(std::time::Duration::from_millis(random.below(500)));
            }
            job
        })
        .collect()
}

/// What the maps leave behind has more bytes than the server takes in one packet, so the jobs fail,
/// with and without children, and the service goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn outcomes_that_the_database_refuses_fail_their_jobs() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let top = |n| MapResult::Top {
        n: NonZeroU64::new(n).unwrap(),
        by: PairOrder::ValueDescending,
    };
    let mut jobs = Vec::new();
    for number in 0..12 {
        let (n, ending) = [(1024, Ending::TooLarge), (300, Ending::Success)][number as usize % 2];
        let mut job = JobSpec::of(number, 20, &[Shape::Long]).with_results(|| top(n));
        job.ending = ending;
        job.with_commit = number % 3 == 0;
        for child_number in 0..number / 4 {
            let mut child = JobSpec::of(100 * number + child_number, 3, &[]);
            child.num_inherited = 2;
            child.inherited = vec![(1, Shape::Long)];
            child.with_commit = number >= 10;
            job.children.push((0, child));
        }
        jobs.push(job);
    }
    let mut plan = Plan::new("packets", port, 1, jobs).await;
    plan.trouble = crate::driver::Trouble::default();
    let admin = plan.setup.db.pool.clone();
    let mut admin = admin.acquire().await.unwrap().detach();
    let before: u64 = sqlx::query_scalar("SELECT @@GLOBAL.max_allowed_packet")
        .fetch_one(&mut admin)
        .await
        .unwrap();
    let mut set_limit = async |num_bytes: u64| {
        sqlx::raw_sql(&format!("SET GLOBAL max_allowed_packet = {num_bytes}"))
            .execute(&mut admin)
            .await
            .unwrap();
    };
    set_limit(600 << 10).await;
    let result = plan.run().await;
    set_limit(before).await;
    println!("{}", result.unwrap_or_else(|error| panic!("{error}")).summary);
}
