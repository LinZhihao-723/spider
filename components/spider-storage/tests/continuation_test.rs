//! Jobs whose result is that of their continuation, on `MariaDB`.

use std::collections::HashMap;
use std::time::Duration;

use spider_core::job::JobState;
use spider_core::task::ExecutionPolicy;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::ReportRejection;
use spider_storage::cache::error::StaleStateError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::job_submission::ChildJobSubmission;
use spider_storage::limits::MAX_DEPTH;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::build_chain_task_graph;
use crate::runtime_infra::join;
use crate::runtime_infra::task_outputs;
use crate::runtime_infra::value;

const WITH_COMMIT: JobShape = JobShape {
    with_commit: true,
    ..JobShape::ONE_TASK
};

const WITH_CLEANUP: JobShape = JobShape {
    with_cleanup: true,
    ..JobShape::ONE_TASK
};

fn continuation(shape: &JobShape) -> ChildJobSubmission {
    ChildJobSubmission {
        is_continuation: true,
        ..shape.child()
    }
}

async fn start(early_publication: bool) -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig { early_publication },
        ..TestRuntimeConfig::default()
    })
    .await
}

impl TestEnv {
    /// Runs task 0 of `job_id` to success with the output `value` and a continuation of `shape`.
    ///
    /// # Returns
    ///
    /// The ID of the continuation.
    async fn continue_job(&self, job_id: JobId, value: &[u8], shape: &JobShape) -> JobId {
        let task_instance_id = self.create_instance(job_id, TaskId::Index(0)).await;
        let state = self
            .task_success(job_id, 0, task_instance_id, value, vec![continuation(shape)])
            .await
            .expect("the report should succeed");
        assert_eq!(state, JobState::BlockingOnChildren);
        let continuation_id = self.assert_continued(job_id).await;
        self.drain_ready_tasks(&[(continuation_id, shape)]).await;
        continuation_id
    }

    /// Asserts that `job_id` has one child, which its row names as its continuation.
    ///
    /// # Returns
    ///
    /// The ID of the continuation.
    async fn assert_continued(&self, job_id: JobId) -> JobId {
        let child_ids = self.children_of(job_id).await;
        let [child_id] = child_ids[..] else {
            panic!("the job {job_id} should have one child, has {child_ids:?}");
        };
        assert_eq!(self.continuation_of(job_id).await, Some(child_id));
        child_id
    }

    async fn continuation_of(&self, job_id: JobId) -> Option<JobId> {
        sqlx::query_scalar("SELECT `continuation_id` FROM `jobs` WHERE `id` = ?;")
            .bind(job_id)
            .fetch_one(&self.pool)
            .await
            .expect("the continuation query should succeed")
    }

    /// Asserts that both calls that read the result of `root_id` give `value` as its only output.
    async fn assert_result(&self, root_id: JobId, value: &[u8], what: &str) {
        let expected = task_outputs([value]);
        let outputs = self.service.get_job_outputs(root_id).await;
        assert_eq!(outputs.expect("the root should have a result"), expected, "{what}");
        let progress = self.service.wait_job(root_id, Duration::from_secs(10)).await;
        let progress = progress.expect("the wait should succeed");
        assert_eq!(progress.state, JobState::Succeeded, "{what}");
        assert_eq!(progress.outputs, Some(expected), "{what}");
    }

    async fn assert_no_result(&self, root_id: JobId, state: JobState) {
        let result = self.service.get_job_outputs(root_id).await;
        assert!(
            matches!(
                result,
                Err(StorageServerError::Cache(CacheError::StaleState(
                    StaleStateError::JobNotSucceeded(actual)
                ))) if actual == state
            ),
            "the outputs of a root in {state} gave {result:?}"
        );
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_result_of_a_root_is_that_of_the_last_job_of_the_deepest_chain() -> anyhow::Result<()> {
    for early_publication in [false, true] {
        let env = start(early_publication).await;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let service = env.service.clone();
        let waiting =
            tokio::spawn(async move { service.wait_job(root_id, Duration::from_secs(30)).await });

        let mut job_ids = vec![root_id];
        for depth in 0..MAX_DEPTH {
            let job_id = job_ids[job_ids.len() - 1];
            let output = value(1, usize::try_from(depth)?);
            job_ids.push(env.continue_job(job_id, &output, &JobShape::ONE_TASK).await);
            env.assert_no_result(root_id, JobState::BlockingOnChildren).await;
            env.audit().await;
        }
        assert!(!waiting.is_finished(), "the wait should last until the end");
        let last_job_id = job_ids[job_ids.len() - 1];
        let result = value(2, 0);
        assert_eq!(env.run_task(last_job_id, 0, &result).await, JobState::Succeeded);

        let progress = join(waiting).await?;
        assert_eq!(progress.state, JobState::Succeeded);
        assert_eq!(progress.outputs, Some(task_outputs([&result])));
        env.assert_result(root_id, &result, "from the cache").await;
        assert_eq!(
            env.row_outputs(root_id).await,
            Some(task_outputs([value(1, 0)])),
            "the root should keep its own outputs"
        );
        env.audit().await;

        let env = env.restart().await;
        env.assert_result(root_id, &result, "from the database").await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_commit_task_gets_its_jobs_own_outputs_and_not_those_of_the_continuation()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&WITH_COMMIT).await;
    let continuation_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
    assert_eq!(
        env.run_task(continuation_id, 0, &value(2, 0)).await,
        JobState::Succeeded
    );
    env.assert_job_state(root_id, JobState::CommitReady).await;
    env.assert_no_result(root_id, JobState::CommitReady).await;

    let env = env.restart().await;
    let (commit_instance_id, outputs) = env.commit_instance(root_id).await;
    assert_eq!(outputs, task_outputs([value(1, 0)]));
    assert_eq!(
        env.commit_success(root_id, commit_instance_id).await?,
        JobState::Succeeded
    );
    env.assert_result(root_id, &value(2, 0), "after the commit").await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_continuation_can_register_children_and_its_own_outputs_are_the_result()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let continuation_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
    let child_ids = env
        .register_children(
            continuation_id,
            &value(2, 0),
            &[JobShape::ONE_TASK, JobShape::ONE_TASK],
        )
        .await;
    assert_eq!(env.continuation_of(continuation_id).await, None);
    for child_id in child_ids {
        env.assert_no_result(root_id, JobState::BlockingOnChildren).await;
        assert_eq!(env.run_task(child_id, 0, &value(3, 0)).await, JobState::Succeeded);
    }
    env.assert_result(root_id, &value(2, 0), "after the children").await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_second_continuation_or_one_beside_other_children_fails_the_report() -> anyhow::Result<()>
{
    let child = || JobShape::ONE_TASK.child();
    let continuation = || continuation(&JobShape::ONE_TASK);
    let second = ReportRejection::SecondContinuation.to_string();
    let with_siblings = ReportRejection::ContinuationWithSiblings.to_string();
    // The children of each of the job's reports. The last report is over the limit.
    let cases = [
        (vec![vec![continuation(), continuation()]], &second),
        (vec![vec![continuation()], vec![continuation()]], &second),
        (vec![vec![child(), continuation()]], &with_siblings),
        (vec![vec![child()], vec![continuation()]], &with_siblings),
        (vec![vec![continuation()], vec![child()]], &with_siblings),
    ];

    let env = TestEnv::start().await;
    for (number, (reports, expected_error)) in cases.into_iter().enumerate() {
        let (graph, inputs) = build_chain_task_graph(
            reports.len(),
            ExecutionPolicy {
                max_num_retry: 0,
                ..ExecutionPolicy::default()
            },
        );
        let job_id = env.start_job(&graph, &inputs).await;
        let num_reports = reports.len();
        for (task_index, children) in reports.into_iter().enumerate() {
            let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
            let state = env
                .task_success(job_id, task_index, instance_id, &value(1, task_index), children)
                .await?;
            let expected_state = if task_index + 1 == num_reports {
                JobState::Failed
            } else {
                JobState::Running
            };
            assert_eq!(state, expected_state, "case {number}, report {task_index}");
        }
        assert_eq!(&env.service.get_job_error(job_id).await?, expected_error, "case {number}");
        assert_eq!(env.child_rows(job_id).await, Vec::new(), "case {number}");
    }
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cancel_and_a_failure_take_the_running_continuation_with_them() -> anyhow::Result<()> {
    for early_publication in [false, true] {
        let env = start(early_publication).await;
        let root_id = env.start_root(&WITH_CLEANUP).await;
        let middle_id = env.continue_job(root_id, &value(1, 0), &WITH_CLEANUP).await;
        let last_id = env.continue_job(middle_id, &value(1, 1), &JobShape::ONE_TASK).await;
        let late_instance_id = env.create_instance(last_id, TaskId::Index(0)).await;
        assert_eq!(env.cancel(root_id).await?, JobState::CleanupReady);
        env.assert_states(
            &HashMap::from([
                (root_id, JobState::CleanupReady),
                (middle_id, JobState::CleanupReady),
                (last_id, JobState::Cancelled),
            ]),
            "after the cancel",
        )
        .await;
        let late = env
            .task_success(
                last_id,
                0,
                late_instance_id,
                &value(2, 0),
                vec![continuation(&JobShape::ONE_TASK)],
            )
            .await;
        assert!(late.is_err(), "a report after the cancel gave {late:?}");
        assert_eq!(env.child_rows(last_id).await, Vec::new());
        let env = env.restart().await;
        env.run_cleanups(&[root_id, middle_id]).await;
        let progress = env.service.wait_job(root_id, Duration::from_secs(10)).await?;
        assert_eq!((progress.state, progress.outputs), (JobState::Cancelled, None));

        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let middle_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
        let failing = JobShape {
            execution_policy: Some(ExecutionPolicy {
                max_num_retry: 0,
                ..ExecutionPolicy::default()
            }),
            ..JobShape::ONE_TASK
        };
        let last_id = env.continue_job(middle_id, &value(1, 1), &failing).await;
        let instance_id = env.create_instance(last_id, TaskId::Index(0)).await;
        assert_eq!(
            env.task_failure(last_id, TaskId::Index(0), instance_id, "broken").await?,
            JobState::Failed
        );
        let progress = env.service.wait_job(root_id, Duration::from_secs(10)).await?;
        assert_eq!((progress.state, progress.outputs), (JobState::Failed, None));
        assert_eq!(
            progress.error.as_deref(),
            Some(format!("descendant job {last_id} failed: broken").as_str())
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_at_any_point_of_a_registration_keeps_one_continuation_or_reruns_the_parent()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        for (point, is_stored) in [
            (HookPoint::TaskSuccessAfterTcbFlip, false),
            (HookPoint::TaskSuccessBeforeOutputsCommit, false),
            (HookPoint::CommitterBeforeReceive, false),
            (HookPoint::CommitterRoundAfterEarlyPublication, false),
            (HookPoint::CommitterRoundBeforeDbWrite, false),
            (HookPoint::CommitterRoundAfterDbWrite, true),
        ] {
            if point == HookPoint::CommitterRoundAfterEarlyPublication && !early_publication {
                continue;
            }
            let what = format!("{point:?}, early publication {early_publication}");
            let env = start(early_publication).await;
            let root_id = env.start_root(&JobShape::ONE_TASK).await;
            let parent_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
            let instance_id = env.create_instance(parent_id, TaskId::Index(0)).await;
            let crash = env.hooks.arm(
                point,
                HookFilter::default(),
                HookAction::Panic,
                HookCount::Once,
            );
            let report = env
                .task_success(
                    parent_id,
                    0,
                    instance_id,
                    &value(1, 1),
                    vec![continuation(&JobShape::ONE_TASK)],
                )
                .await;
            assert!(report.is_err(), "{what}: the report gave {report:?}");
            assert_eq!(crash.hits(), 1, "{what}");

            let env = env.restart().await;
            assert_eq!(env.assert_continued(root_id).await, parent_id, "{what}");
            let last_id = if is_stored {
                let last_id = env.assert_continued(parent_id).await;
                env.drain_ready_tasks(&[(last_id, &JobShape::ONE_TASK)]).await;
                last_id
            } else {
                assert_eq!(env.child_rows(parent_id).await, Vec::new(), "{what}");
                assert_eq!(env.continuation_of(parent_id).await, None, "{what}");
                env.drain_ready_tasks(&[(parent_id, &JobShape::ONE_TASK)]).await;
                env.continue_job(parent_id, &value(1, 1), &JobShape::ONE_TASK).await
            };
            env.assert_lanes_empty().await;
            env.audit().await;
            assert_eq!(
                env.run_task(last_id, 0, &value(2, 0)).await,
                JobState::Succeeded,
                "{what}"
            );
            env.assert_result(root_id, &value(2, 0), &what).await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn startup_fails_a_tree_whose_continuation_is_not_a_child_of_its_job() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let continuation_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
    let other_root_id = env.start_root(&JobShape::ONE_TASK).await;
    let env = env.stop().await;
    sqlx::query("UPDATE `jobs` SET `continuation_id` = ? WHERE `id` = ?;")
        .bind(other_root_id)
        .bind(root_id)
        .execute(&env.pool)
        .await?;
    let env = env.start(TestHooks::default()).await;
    for job_id in [root_id, continuation_id] {
        assert_eq!(env.row_state(job_id).await, JobState::Failed);
    }
    assert_eq!(
        env.service.get_job_error(root_id).await?,
        format!(
            "tree invariant violation: I1: the continuation {other_root_id} of the job {root_id} \
             is not one of its children"
        )
    );
    assert_eq!(env.row_state(other_root_id).await, JobState::Running);
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_continuation_is_deleted_only_with_its_expired_root() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let continuation_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
    assert_eq!(
        env.run_task(continuation_id, 0, &value(2, 0)).await,
        JobState::Succeeded
    );
    let env = env.stop().await;
    let connector = MariaDbStorageConnector::connect(&env.config.db).await?;
    for (job_id, expected) in [
        (continuation_id, Vec::new()),
        (root_id, vec![root_id, continuation_id]),
    ] {
        sqlx::query("UPDATE `jobs` SET `ended_at` = NOW() - INTERVAL 1 HOUR WHERE `id` = ?;")
            .bind(job_id)
            .execute(&env.pool)
            .await?;
        let mut deleted = connector.delete_expired_terminated_jobs(600).await?;
        deleted.sort_unstable_by_key(JobId::get);
        assert_eq!(deleted, expected, "after {job_id} has expired");
    }
    drop(connector);
    env.start(TestHooks::default()).await.finish().await;
    Ok(())
}
