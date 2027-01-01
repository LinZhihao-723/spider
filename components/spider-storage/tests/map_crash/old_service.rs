//! A service that is paused, replaced by a new one, and then goes on.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::driver::Driver;
use crate::driver::Link;
use crate::plan::End;
use crate::plan::Plan;
use crate::plan::finish;
use crate::plan::live;
use crate::plan::stop;
use crate::plan::watch_world;
use crate::service::Life;
use crate::service::Server;
use crate::storage_kills::random_jobs;
use crate::storage_kills::tight;
use crate::world::Random;
use crate::world::World;
use crate::world::mix;

const STEPS: &[&str] = &[
    "writer:taken",
    "writer:begun",
    "writer:inserted",
    "writer:inserted",
    "writer:committed",
    "end:drained",
    "end:computed",
    "CommitterBeforeMapOutcome",
    "outcome:computed",
    "TaskSuccessBeforeMapsApply",
    "TaskSuccessBeforeOutputsCommit",
    "transition:before-commit",
    "report:waiting",
    "any",
];

#[derive(Debug, Default)]
pub struct Paused {
    /// Where the old service was paused, or `None` if the jobs ended before.
    pub step: Option<String>,
    pub summary: String,
}

/// `settings` are those of the old service only.
pub async fn run(mut plan: Plan, step: Option<&str>, settings: &str) -> Result<Paused, String> {
    let mut random = Random(mix(plan.seed ^ 0x01d));
    plan.setup.settings = tight(&mut random);
    let setup = plan.setup.clone();
    let world = Arc::new(World::new(plan.jobs.clone(), setup.db.pool.clone(), false));
    let step = step.unwrap_or_else(|| STEPS[random.below(STEPS.len() as u64) as usize]);
    let num_hits = 1 + random.below(if step == "any" { 1500 } else { 8 });
    let life = Life {
        faults: format!("stop={step}#{num_hits}"),
        settings: settings.to_owned(),
        ..Life::default()
    };
    let result = try_run(&plan, &world, &life, &mut random).await;
    match result {
        Ok(paused) => {
            setup.db.drop().await;
            let _ = std::fs::remove_dir_all(setup.dir);
            Ok(paused)
        }
        Err(error) => Err(format!(
            "{life:?}: {error}\n(database {}, files {})",
            setup.db.name,
            setup.dir.display()
        )),
    }
}

async fn try_run(
    plan: &Plan,
    world: &Arc<World>,
    life: &Life,
    random: &mut Random,
) -> Result<Paused, String> {
    let (links, receiver) = watch::channel(None);
    let driver = |links| Driver {
        world: world.clone(),
        links,
        trouble: plan.trouble,
        is_lenient: true,
        submits_at_once: plan.setup.early_publication,
        num_workers: plan.num_workers,
        seed: plan.seed,
    };
    let mut tasks = JoinSet::new();
    // The old service refuses what it was asked just before its pause.
    tasks.spawn(driver(receiver).run(true));
    tasks.spawn(watch_world(world.clone()));

    let mut old = Server::spawn(&plan.setup, life, 0);
    let old_link = Link::new(old.port);
    links.send_replace(Some(old_link.clone()));
    while !old.is_stopped() {
        if let Some(what) = world.violation() {
            return Err(what);
        }
        if world.is_over() {
            finish(world, &old_link).await?;
            tasks.shutdown().await;
            stop(old).await?;
            return Ok(Paused::default());
        }
        if let Some(status) = old.child.try_wait().unwrap() {
            return Err(format!("the old service ended: {status}\n{}", old.errors()));
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let step = old.fault();

    links.send_replace(None);
    let mut new = Server::spawn(&plan.setup, &Life::default(), 1);
    // The old service goes on while the new one starts, or after it.
    let pause = Duration::from_millis(random.below(150));
    if random.chance(50) {
        Server::accepts(new.port).await;
    }
    tokio::time::sleep(pause).await;
    old.signal("CONT");
    // Some still talk to the old service. What it accepts must not count.
    let (_old_links, receiver) = watch::channel(Some(old_link));
    let mut old_driver = JoinSet::from_iter([driver(receiver).run(false)]);

    let end = live(&mut new, world, &links, &Life::default(), true).await;
    let End::Over = end else {
        return Err(format!("{end:?}\n{}\nold:\n{}", new.errors(), old.errors()));
    };
    let status = tokio::time::timeout(Duration::from_secs(60), old.child.wait()).await;
    let Ok(status) = status else {
        return Err("the old service doesn't end".to_owned());
    };
    let status = status.unwrap();
    if status.success() || !old.is_fenced_off() {
        return Err(format!("the old service ended with {status}\n{}", old.errors()));
    }
    old_driver.shutdown().await;
    let summary = finish(world, &Link::new(new.port)).await?;
    tasks.shutdown().await;
    stop(new).await?;
    Ok(Paused { step, summary })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn an_old_service_adds_nothing_any_more() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 300);
    let slots = Arc::new(tokio::sync::Semaphore::new(6));
    let mut set = JoinSet::new();
    for seed in seed..seed + crate::number("SEEDS", 40) {
        let slots = slots.clone();
        set.spawn(async move {
            let _slot = slots.acquire_owned().await.unwrap();
            let plan = Plan::new(&format!("old_{seed}"), port, seed, random_jobs(seed, 20)).await;
            (seed, run(plan, None, "").await)
        });
    }
    let mut num_paused = 0;
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        match result.unwrap() {
            (seed, Ok(paused)) => {
                num_paused += usize::from(paused.step.is_some());
                println!("seed {seed}: paused at {:?}, {}", paused.step, paused.summary);
            }
            (seed, Err(error)) => failures.push(format!("seed {seed}: {error}")),
        }
    }
    println!("{num_paused} paused");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
