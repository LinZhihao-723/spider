//! Values and pairs that tasks of provisional jobs add to aggregators, on `MariaDB`.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::MapResult;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_storage::cache::job::Visibility;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::MapAggregatorConfig;
use spider_storage::state::StorageServerError;
use spider_storage::state::SubmittedJob;
use spider_storage::test_hooks::ArmedHook;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;

use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Pairs;
use crate::map_aggregator_test::Report;
use crate::map_aggregator_test::SUM;
use crate::runtime_infra::JobResult;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;

const KEY_COUNT: AggregatorDescriptor = AggregatorDescriptor::map_sum(MapResult::KeyCount);
const AGGREGATORS: &[AggregatorDescriptor] = &[MAP, SUM, KEY_COUNT];
const NUM_TASKS: usize = 16;
const NUM_CHILDREN: usize = 3;

/// Enough keys per task that the caches give some back to the writer before the job ends.
const NUM_KEYS: u64 = 10_000;

/// Only ends a test that hangs: under load, the reports of three children take minutes.
const MAX_REPORT_TIME: Duration = Duration::from_secs(300);

/// How long pairs get to reach the database although they must not.
const GRACE: Duration = Duration::from_millis(500);

async fn start() -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig {
            early_publication: true,
        },
        map_aggregator: MapAggregatorConfig {
            memory_limit_mib: 8,
        },
        ..TestRuntimeConfig::default()
    })
    .await
}

/// What the task `number` adds to the first three aggregators: [`NUM_KEYS`] keys, of which it
/// shares half with the next one, to both maps, and 1 to the sum.
fn report(number: u64) -> Report {
    let keys: Vec<_> = task_keys(number).map(u64::to_be_bytes).collect();
    let pairs: Vec<_> = keys.iter().map(|key| (&key[..], 1)).collect();
    let mut updates = AggregatorUpdates::default();
    updates.set(AggregatorId::new(1), AggregatorUpdateValue::Int64(1));
    Report {
        updates: updates.to_bytes(),
        ..Report::of(&[(0, &pairs), (2, &pairs)])
    }
}

fn task_keys(number: u64) -> std::ops::Range<u64> {
    number * NUM_KEYS / 2..number * NUM_KEYS / 2 + NUM_KEYS
}

fn truth(num_reports: u64) -> Pairs {
    let mut pairs = BTreeMap::new();
    for key in (0..num_reports).flat_map(task_keys) {
        *pairs.entry(key.to_be_bytes().to_vec()).or_insert(0) += 1;
    }
    pairs
}

fn submit(
    env: &TestEnv,
    token: SubmissionToken,
    first_attempt: bool,
) -> JoinHandle<Result<SubmittedJob, StorageServerError>> {
    tokio::spawn(env.submit_compressed_attempt(
        env.resource_group_id,
        MapJob::new(NUM_TASKS, AGGREGATORS).child().job,
        token,
        first_attempt,
    ))
}

/// Starts the reports of the tasks of `job_id`, whose first one has `first_number`. A report may
/// wait until the job is stored.
async fn spawn_reports(
    env: &TestEnv,
    job_id: JobId,
    num_tasks: usize,
    first_number: u64,
) -> JoinSet<JobResult> {
    let mut reports = JoinSet::new();
    for (task_index, number) in (0..num_tasks).zip(first_number..) {
        let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
        reports.spawn(env.report_maps_until_answered(
            job_id,
            task_index,
            instance_id,
            report(number),
        ));
    }
    reports
}

/// Waits until all reports are accepted.
async fn finish_reports(mut reports: JoinSet<JobResult>) -> anyhow::Result<()> {
    let num_reports = reports.len();
    let accepted = async {
        while let Some(report) = reports.join_next().await {
            report??;
        }
        anyhow::Ok(())
    };
    tokio::time::timeout(MAX_REPORT_TIME, accepted)
        .await
        .with_context(|| format!("{num_reports} reports should be answered"))?
}

async fn assert_result(env: &TestEnv, job_id: JobId, num_reports: u64) -> anyhow::Result<()> {
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    let truth = truth(num_reports);
    assert!(
        env.final_pairs(job_id, 0, 0).await == truth,
        "the pairs should be those of {num_reports} reports"
    );
    assert_eq!(
        env.service.get_job_aggregator_values(job_id).await?[1],
        (
            AggregatorId::new(1),
            AggregatorValue::Int64(i64::try_from(num_reports)?)
        )
    );
    assert_eq!(
        env.count(&format!(
            "SELECT `int_value` FROM `aggregators` WHERE `job_id` = {job_id} AND `idx` = 2;"
        ))
        .await,
        i64::try_from(truth.len())?
    );
    Ok(())
}

/// Pauses the next hit of `point`, and then ends the service there if `dies`.
fn pause(env: &TestEnv, point: HookPoint, dies: bool) -> (ArmedHook, Option<ArmedHook>) {
    let pause = env.pause(point, HookFilter::default());
    let death = dies.then(|| {
        env.hooks.arm(
            point,
            HookFilter::default(),
            HookAction::Panic,
            HookCount::Once,
        )
    });
    (pause, death)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submitted_job_adds_nothing_to_the_database_before_its_row() -> anyhow::Result<()> {
    for (dies, first_attempt) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut env = start().await;
        let (pause, _death) = pause(&env, HookPoint::CommitterCreateRootBeforeStart, dies);
        let token = SubmissionToken::generate();
        let submission = submit(&env, token, first_attempt);
        reached(&pause, 1).await;
        let job_id = pause
            .last_context()
            .and_then(|context| context.job_ids.first().copied())
            .expect("the hook should know the job");
        env.poll_ready_tasks(job_id, NUM_TASKS).await;
        let mut reports = spawn_reports(&env, job_id, NUM_TASKS, 0).await;

        // The cleaner looks for pairs without a job now.
        let other = env.start_map_job(&MapJob::new(1, &[MAP])).await;
        env.cancel(other).await?;
        tokio::time::sleep(GRACE).await;
        assert_eq!(env.num_rows().await, 0, "{dies}, {first_attempt}");
        assert!(!env.has_row(job_id).await);
        env.assert_provisional(job_id, "while its tasks run").await;

        pause.release();
        let result = join(submission).await;
        let expected_id = if dies {
            result.expect_err("the service should die before the job is stored");
            assert!(env.is_fatal());
            reports.abort_all();
            drop(pause);
            env = env.restart().await;
            assert_eq!(env.num_rows().await, 0);
            assert!(!env.has_row(job_id).await);
            assert!(env.submission_token_rows(token).await.is_empty());
            let submitted = join(submit(&env, token, false)).await?;
            assert!(submitted.job_id.get() > job_id.get());
            env.poll_ready_tasks(submitted.job_id, NUM_TASKS).await;
            reports = spawn_reports(&env, submitted.job_id, NUM_TASKS, 0).await;
            submitted.job_id
        } else {
            assert_eq!(result?.job_id, job_id);
            job_id
        };
        finish_reports(reports).await?;
        assert_result(&env, expected_id, NUM_TASKS as u64).await?;
        assert_eq!(env.submission_token_rows(token).await, [expected_id]);
        env.finish().await;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn children_add_nothing_to_the_maps_of_their_ancestors_before_their_rows()
-> anyhow::Result<()> {
    const NUM_REPORTS: u64 = 1 + (NUM_CHILDREN * NUM_TASKS) as u64;

    for dies in [false, true] {
        let mut env = start().await;
        let root_id = env.start_map_job(&MapJob::new(1, AGGREGATORS)).await;
        env.poll_ready_tasks(root_id, 1).await;
        let child = MapJob {
            num_ancestor_aggregators: 3,
            ..MapJob::new(NUM_TASKS, &[MAP])
        };
        let registration = Report {
            children: vec![child.child(); NUM_CHILDREN],
            ..report(0)
        };
        let run_children = async |env: &TestEnv, child_ids: &[JobId]| {
            let mut all = Vec::new();
            for (index, child_id) in child_ids.iter().enumerate() {
                env.poll_ready_tasks(*child_id, NUM_TASKS).await;
                let first_number = 1 + (index * NUM_TASKS) as u64;
                all.push(spawn_reports(env, *child_id, NUM_TASKS, first_number).await);
            }
            all
        };
        let num_rows_of_root = async |env: &TestEnv| {
            env.count(&format!(
                "SELECT COUNT(*) FROM `unique_counts` WHERE `contributor_id` = {root_id};"
            ))
            .await
        };

        let (pause, _death) = pause(&env, HookPoint::CommitterRoundBeforeDbWrite, dies);
        env.run_map_task(root_id, 0, &registration).await;
        reached(&pause, 1).await;
        let children = env.cached_children(root_id).await;
        assert_eq!(children.len(), NUM_CHILDREN);
        assert!(
            children
                .iter()
                .all(|(_, visibility)| *visibility == Visibility::Provisional)
        );
        let child_ids: Vec<_> = children.into_iter().map(|(child_id, _)| child_id).collect();
        let mut reports = run_children(&env, &child_ids).await;
        tokio::time::sleep(GRACE).await;
        assert_eq!(env.num_rows().await, num_rows_of_root(&env).await);
        for child_id in &child_ids {
            env.assert_provisional(*child_id, "while its tasks run")
                .await;
        }
        assert!(env.service.get_child_job_ids(root_id).await?.is_empty());

        pause.release();
        if dies {
            for reports in &mut reports {
                reports.abort_all();
            }
            tokio::time::timeout(Duration::from_secs(30), async {
                while !env.is_fatal() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .context("the service should die before the children are stored")?;
            drop(pause);
            env = env.restart().await;
            assert_eq!(env.num_rows().await, num_rows_of_root(&env).await);
            env.poll_ready_tasks(root_id, 1).await;
            env.run_map_task(root_id, 0, &registration).await;
            env.wait_for_job_state(root_id, JobState::BlockingOnChildren)
                .await;
            let new_child_ids = env.service.get_child_job_ids(root_id).await?;
            assert_eq!(new_child_ids.len(), NUM_CHILDREN);
            assert!(new_child_ids[0].get() > child_ids[NUM_CHILDREN - 1].get());
            reports = run_children(&env, &new_child_ids).await;
        }
        for reports in reports {
            finish_reports(reports).await?;
        }
        assert_result(&env, root_id, NUM_REPORTS).await?;
        env.finish().await;
    }
    Ok(())
}

/// The last task of a job ends before the job is stored. The job must go on only after that.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_job_ends_only_after_it_is_stored() -> anyhow::Result<()> {
    for aggregators in [&[][..], &[SUM], &[MAP], &[KEY_COUNT, MAP, SUM]] {
        let env = start().await;
        let (pause, _) = pause(&env, HookPoint::CommitterCreateRootBeforeStart, false);
        let committed = env.observe(
            HookPoint::CommitterCreateRootAfterInsert,
            HookFilter::default(),
        );
        let rounds = env.observe(
            HookPoint::CommitterRoundBeforeDbWrite,
            HookFilter::default(),
        );
        let submission = tokio::spawn(env.submit_compressed_attempt(
            env.resource_group_id,
            MapJob::new(1, aggregators).child().job,
            SubmissionToken::generate(),
            true,
        ));
        reached(&pause, 1).await;
        let job_id = pause
            .last_context()
            .and_then(|context| context.job_ids.first().copied())
            .expect("the hook should know the job");
        env.poll_ready_tasks(job_id, 1).await;
        let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
        let report = tokio::spawn(env.report_maps(job_id, 0, instance_id, Report::default()));
        tokio::time::sleep(GRACE).await;
        env.assert_provisional(job_id, "after its last task").await;
        assert_eq!((committed.hits(), rounds.hits()), (0, 0));
        assert!(!env.has_row(job_id).await);
        pause.release();
        assert_eq!(join(submission).await?.state, JobState::Running);
        join(report).await?;
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        assert_eq!(env.row_state(job_id).await, JobState::Succeeded);
        env.finish().await;
    }
    Ok(())
}
