//! Large maps, several at once, with little memory and kills.

use tokio::task::JoinSet;

use crate::plan::Plan;
use crate::service::Life;
use crate::world::Ending;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::mix;
use crate::world::random_outcome;

const MIB: usize = 1 << 20;

/// Steps at which a large report is on its way, with the highest number of the hit.
const STEPS: &[(&str, u64)] = &[
    ("prepare:waiting", 3),
    ("TaskSuccessBeforeMapsApply", 6),
    ("report:waiting", 30),
    ("report:sent", 30),
    ("writer:inserted", 60),
    ("writer:committed", 60),
    ("end:drained", 2),
    ("start:range", 10),
    ("transition:before-commit", 2),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn large_maps_with_kills() {
    let Some(port) = crate::db_port() else {
        return;
    };
    let seed = crate::number("SEED", 900);
    // The size of the reports, the number of jobs and of their tasks, and the memory in MiB. A
    // report can take a sixteenth of it.
    let cases = [
        ("30k", 30 << 10, 12, 100, 8),
        ("40k", 40 << 10, 10, 20, 8),
        ("most_of_8", MIB / 2, 6, 12, 8),
        ("3900k", 3_900_000, 4, 6, 64),
        ("10m", 10 * MIB, 3, 4, 160),
        ("10m_much_memory", 10 * MIB, 3, 4, 1024),
    ];
    let mut failures = Vec::new();
    for (name, size, num_jobs, num_tasks, memory_limit_mib) in cases {
        let mut set = JoinSet::new();
        for number in 0..crate::number("SEEDS", 3) {
            set.spawn(async move {
                let seed = seed + number;
                let mut random = Random(mix(seed ^ size as u64));
                let mut jobs: Vec<_> = (0..num_jobs)
                    .map(|job| {
                        let spec = JobSpec::of(seed * 10 + job, num_tasks, &[Shape::Frame(size)]);
                        if job % 2 == 0 {
                            spec
                        } else {
                            spec.with_results(|| random_outcome(&mut random))
                        }
                    })
                    .collect();
                jobs.push(JobSpec {
                    ending: Ending::Cancel(std::time::Duration::from_millis(random.below(3000))),
                    ..JobSpec::of(seed * 10 + 9, num_tasks, &[Shape::Frame(size)])
                });
                let mut plan = Plan::new(&format!("large_{name}_{number}"), port, seed, jobs).await;
                plan.setup.memory_limit_mib = memory_limit_mib;
                plan.num_workers = if size < 32 << 10 { 128 } else { 8 };
                // The first run has no kills.
                plan.lives = (0..if number == 0 { 0 } else { 5 })
                    .map(|life| {
                        if life % 2 == 0 {
                            let (step, most) = STEPS[random.below(STEPS.len() as u64) as usize];
                            Life::killed_at(step, 1 + random.below(most))
                        } else {
                            Life::killed_after(200 + random.below(4000))
                        }
                    })
                    .collect();
                (number, plan.run().await)
            });
        }
        while let Some(result) = set.join_next().await {
            match result.unwrap() {
                (number, Ok(outcome)) => {
                    println!("{name} {number}: {:?}, {}", outcome.kills, outcome.summary);
                }
                (number, Err(error)) => failures.push(format!("{name} {number}: {error}")),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// The largest report is accepted, and one byte more isn't: its job fails and leaves nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own"]
async fn one_byte_too_much() {
    let Some(port) = crate::db_port() else {
        return;
    };
    for (memory_limit_mib, size) in [(8, MIB / 2), (160, 10 * MIB), (512, 10 * MIB)] {
        let mut jobs = vec![JobSpec::of(1, 2, &[Shape::Frame(size)])];
        jobs.push(JobSpec {
            ending: Ending::Refusal,
            ..JobSpec::of(2, 2, &[Shape::Frame(size + 1)])
        });
        assert_eq!(jobs[0].frame(1).len(), size);
        assert_eq!(jobs[1].frame(1).len(), size + 1);
        let mut plan = Plan::new(&format!("limit_{memory_limit_mib}"), port, 1, jobs).await;
        plan.setup.memory_limit_mib = memory_limit_mib;
        plan.trouble = crate::driver::Trouble::default();
        let outcome = plan.run().await.unwrap();
        println!("{memory_limit_mib} MiB: {}", outcome.summary);
    }
}
