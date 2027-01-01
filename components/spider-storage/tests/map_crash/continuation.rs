//! `SIGKILL` of the storage service while jobs register continuations, and while those run and end.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::plan::Outcome;
use crate::plan::Plan;
use crate::service::Life;
use crate::storage_kills::tight;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::mix;
use crate::world::random_outcome;
use crate::world::random_shape;

/// The most jobs below a root, one below the other.
const MAX_LEVELS: u64 = 8;

/// The steps of a registration, and of what follows from it.
const STEPS: &[&str] = &[
    "TaskSuccessBeforeChildrenBuild",
    "TaskSuccessAfterTcbFlip",
    "TaskSuccessBeforeOutputsCommit",
    "JobEventAfterSubmit",
    "CommitterBeforeReceive",
    "CommitterRoundAfterEarlyPublication",
    "CommitterRoundBeforeDbWrite",
    "transition:before-commit",
    "transition:committed",
    "CommitterRoundAfterDbWrite",
    "CommitterBeforeContinuationPublish",
    "StageResultBeforeRead",
    "CommitterCreateRootBeforeStart",
    "CommitterCreateRootAfterInsert",
];

/// # Returns
///
/// A job with one map and a commit or a cleanup task in some cases, which adds to maps of its
/// ancestors.
fn job(random: &mut Random, num_inherited: u32, visible: &[u32]) -> JobSpec {
    let shape = random_shape(random);
    let mut job = JobSpec::of(random.next(), 1 + random.below(3) as usize, &[shape]);
    if random.chance(30) {
        job.results = vec![random_outcome(random)];
    }
    job.with_commit = random.chance(15);
    job.with_cleanup = random.chance(25);
    job.num_inherited = num_inherited;
    for aggregator in visible {
        if random.chance(50) {
            job.inherited.push((*aggregator, random_shape(random)));
        }
    }
    job
}

/// Gives `job` a continuation, often beside other children, or, more rarely, only other children,
/// and so on for at most `num_levels` levels.
fn continue_job(job: &mut JobSpec, random: &mut Random, ancestors_maps: &[u32], num_levels: u64) {
    if num_levels == 0 {
        return;
    }
    let num_inherited = job.num_inherited + 1 + job.shapes.len() as u32;
    let visible = [ancestors_maps, &[job.aggregator(0)]].concat();
    let has_continuation = random.chance(80);
    let num_children = if random.chance(40) { 1 } else { 2 + random.below(3) };
    let continuation = has_continuation.then(|| random.below(num_children) as usize);
    let mut tasks: Vec<_> =
        (0..num_children).map(|_| random.below(job.num_tasks as u64) as usize).collect();
    tasks.sort_unstable();
    for (place, task_index) in tasks.into_iter().enumerate() {
        let mut child = self::job(random, num_inherited, &visible);
        child.is_continuation = continuation == Some(place);
        child.reads_stage_result = child.is_continuation && random.chance(80);
        if child.is_continuation || random.chance(20) {
            continue_job(&mut child, random, &visible, num_levels - 1);
        }
        job.children.push((task_index, child));
    }
}

/// # Returns
///
/// A tree with continuations. Some are cancelled, and in some a job without children fails.
fn chain(seed: u64) -> JobSpec {
    let mut random = Random(mix(seed ^ 0xc047));
    let mut root = job(&mut random, 0, &[]);
    let num_levels = if random.chance(20) { MAX_LEVELS } else { 1 + random.below(3) };
    continue_job(&mut root, &mut random, &[], num_levels);
    match random.below(8) {
        0 => root.ending = Ending::Cancel(Duration::from_millis(random.below(300))),
        1 => {
            let mut last = &mut root;
            while !last.children.is_empty() {
                let child = random.below(last.children.len() as u64) as usize;
                last = &mut last.children[child].1;
            }
            last.ending = Ending::Failure(random.below(last.num_tasks as u64) as usize);
        }
        _ => {}
    }
    root
}

async fn run(name: &str, port: u16, seed: u64, early: bool, lives: Vec<Life>) -> Result<Outcome, String> {
    let mut random = Random(mix(seed ^ 0x5e7));
    let jobs = (0..16).map(|n| chain(seed * 100 + n)).collect();
    let mut plan = Plan::new(name, port, seed, jobs).await;
    plan.setup.early_publication = early;
    plan.setup.settings = tight(&mut random);
    plan.lives = lives;
    for life in plan.lives.iter_mut().chain([&mut plan.last]) {
        life.delays = format!("CommitterRoundBeforeDbWrite={}", [0, 5, 40][random.below(3) as usize]);
    }
    plan.run().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn killed_at_every_step_of_a_registration_with_a_continuation() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 1300);
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(6));
    let mut set = tokio::task::JoinSet::new();
    let cases = [false, true].into_iter().flat_map(|early| {
        STEPS.iter().flat_map(move |step| [1, 4, 15].map(|num_hits| (early, *step, num_hits)))
    });
    for (number, (early, step, num_hits)) in cases.enumerate() {
        let slots = slots.clone();
        let seed = seed + number as u64;
        set.spawn(async move {
            let _slot = slots.acquire_owned().await.unwrap();
            let mut random = Random(mix(seed));
            let lives = vec![
                Life::killed_at(step, num_hits),
                Life::killed_at(STEPS[random.below(STEPS.len() as u64) as usize], num_hits),
                Life::killed_after(50 + random.below(500)),
            ];
            let name =
                format!("continuation_{}_{num_hits}_{early}", step.replace([':', '-'], "_"));
            let case = format!("{step}#{num_hits}, early publication {early}, seed {seed}");
            (case, early, run(&name, port, seed, early, lives).await)
        });
    }
    let mut kills: [BTreeMap<String, usize>; 2] = Default::default();
    let mut num_stage_results = 0;
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        match result.unwrap() {
            (_, early, Ok(outcome)) => {
                num_stage_results += outcome.num_stage_results;
                for step in outcome.kills {
                    *kills[usize::from(early)].entry(step).or_default() += 1;
                }
            }
            (case, _, Err(error)) => failures.push(format!("{case}: {error}")),
        }
    }
    println!("early publication off and on: {kills:?}, {num_stage_results} stage results");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    assert!(num_stage_results > 0);
    for (kills, early) in kills.iter().zip([false, true]) {
        for step in STEPS {
            let is_reachable = early || !step.contains("EarlyPublication") && !step.contains("CreateRoot");
            assert!(!is_reachable || kills.contains_key(*step), "{step}, {early}: {kills:?}");
        }
    }
}
