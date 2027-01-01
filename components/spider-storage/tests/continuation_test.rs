//! Jobs whose result is that of their continuation, on `MariaDB`.

use std::collections::HashMap;
use std::time::Duration;

use serde::Deserialize;
use spider_core::job::JobState;
use spider_core::task::ExecutionPolicy;
use spider_core::task::TaskClass;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::STAGE_RESULT_OVERHEAD;
use spider_core::types::io::TaskInputsSerializer;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::InternalError;
use spider_storage::cache::error::ReportRejection;
use spider_storage::cache::error::StaleStateError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::job_submission::ChildJobSubmission;
use spider_storage::limits::MAX_CHILDREN_PER_JOB;
use spider_storage::limits::MAX_DEPTH;
use spider_storage::limits::MAX_STAGE_RESULT_SIZE;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::bounded_rpc;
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

const READER: JobShape = JobShape {
    reads_stage_result: true,
    ..JobShape::ONE_TASK
};

const NO_RETRY: ExecutionPolicy = ExecutionPolicy {
    max_num_retry: 0,
    max_num_instances: 1,
    timeout_policy: TimeoutPolicy {
        soft_timeout_ms: 150_000,
        hard_timeout_ms: 300_000,
    },
    class: TaskClass::Regular,
};

/// The inputs of a task of [`READER`]: its value, and the outputs of each sibling of its job.
#[derive(Debug, Deserialize)]
struct StageInputs {
    #[allow(dead_code)]
    value: [u8; 4],
    stage_result: Vec<Vec<Vec<u8>>>,
}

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

    /// Runs task 0 of `job_id` to success with the output `value` and with `children`, one of which
    /// is a continuation that has to wait.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The IDs of the siblings of the continuation.
    /// * The ID of the continuation.
    async fn open_stage(
        &self,
        job_id: JobId,
        value: &[u8],
        children: Vec<ChildJobSubmission>,
    ) -> (Vec<JobId>, JobId) {
        let index = children
            .iter()
            .position(|child| child.is_continuation)
            .expect("a child should be the continuation");
        let task_instance_id = self.create_instance(job_id, TaskId::Index(0)).await;
        let state = self
            .task_success(job_id, 0, task_instance_id, value, children)
            .await
            .expect("the report should succeed");
        assert_eq!(state, JobState::BlockingOnChildren);
        let mut sibling_ids = self.children_of(job_id).await;
        let continuation_id = sibling_ids.remove(index);
        assert_eq!(self.continuation_of(job_id).await, Some(continuation_id));
        self.assert_job_state(continuation_id, JobState::Ready).await;
        assert_eq!(self.row_state(continuation_id).await, JobState::Ready);
        let ready_tasks = JobShape::ONE_TASK.ready_tasks_of(&sibling_ids);
        self.drain_lane(Lane::Task, &ready_tasks).await;
        self.assert_lanes_empty().await;
        (sibling_ids, continuation_id)
    }

    /// Asserts that a new instance of task 0 of the started continuation `job_id`, a [`READER`],
    /// reads the results `expected` of its siblings.
    ///
    /// # Returns
    ///
    /// The ID of the instance.
    async fn read_stage(&self, job_id: JobId, expected: &[Vec<Vec<u8>>]) -> TaskInstanceId {
        let context = self
            .service
            .create_task_instance(
                self.service.session_id(),
                job_id,
                TaskId::Index(0),
                self.execution_manager_id,
            )
            .await
            .expect("the instance creation should succeed");
        let inputs: StageInputs = TaskInputsSerializer::deserialize(&context.serialized_task_io)
            .expect("the inputs should be those of a reader");
        assert!(
            inputs.stage_result == expected,
            "the job {job_id} reads {} results instead of {}",
            inputs.stage_result.len(),
            expected.len()
        );
        context.task_instance_id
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
async fn a_second_continuation_or_a_stage_result_outside_of_one_fails_the_report()
-> anyhow::Result<()> {
    let child = || JobShape::ONE_TASK.child();
    let continuation = || continuation(&JobShape::ONE_TASK);
    let second = ReportRejection::SecondContinuation.to_string();
    let outside = ReportRejection::StageResultOutsideContinuation { index: 1 }.to_string();
    // The children of each of the job's reports. The last report is refused.
    let cases = [
        (vec![vec![continuation(), continuation()]], &second),
        (vec![vec![continuation()], vec![child(), continuation()]], &second),
        (vec![vec![continuation(), READER.child()]], &outside),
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

/// # Returns
///
/// The children of a job in the order in which it submits them: two ordinary ones, and `waiting`,
/// its continuation, between them.
fn stage(waiting: &JobShape) -> Vec<ChildJobSubmission> {
    vec![
        JobShape::ONE_TASK.child(),
        continuation(waiting),
        JobShape::ONE_TASK.child(),
    ]
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_continuation_starts_after_its_siblings_and_reads_their_results_in_order()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        for restarts in [false, true] {
            let env = start(early_publication).await;
            let root_id = env.start_root(&WITH_COMMIT).await;
            let mut children = stage(&READER);
            children.push(WITH_COMMIT.child());
            children.push(WITH_COMMIT.child());
            let (sibling_ids, continuation_id) =
                env.open_stage(root_id, &value(1, 0), children).await;
            env.audit().await;
            let &[first_id, second_id, committing_id, chained_id] = &sibling_ids[..] else {
                panic!("there should be four siblings");
            };

            // The result of `chained_id` is that of a continuation which waits too, and it still has
            // to commit when the service restarts.
            assert_eq!(env.run_task(second_id, 0, &value(2, 1)).await, JobState::Succeeded);
            let (inner_ids, inner_id) =
                env.open_stage(chained_id, &value(3, 0), stage(&READER)).await;
            for (index, inner_sibling_id) in inner_ids.iter().enumerate() {
                env.run_task(*inner_sibling_id, 0, &value(4, index)).await;
            }
            env.drain_ready_tasks(&[(inner_id, &READER)]).await;
            let instance_id = env
                .read_stage(inner_id, &[vec![value(4, 0)], vec![value(4, 1)]])
                .await;
            env.task_success(inner_id, 0, instance_id, &value(5, 0), Vec::new()).await?;
            env.assert_job_state(chained_id, JobState::CommitReady).await;
            assert_eq!(
                env.run_task(committing_id, 0, &value(2, 2)).await,
                JobState::CommitReady
            );
            env.audit().await;

            let env = if restarts {
                let env = env.restart().await;
                env.drain_ready_tasks(&[(first_id, &JobShape::ONE_TASK)]).await;
                env.assert_job_state(continuation_id, JobState::Ready).await;
                env
            } else {
                env
            };
            let commit_ids = [committing_id, chained_id];
            env.drain_lane(Lane::Commit, &commit_ids.map(|commit_id| (commit_id, TaskId::Commit)))
                .await;
            for commit_id in commit_ids {
                let instance_id = env.create_instance(commit_id, TaskId::Commit).await;
                env.commit_success(commit_id, instance_id).await?;
                env.assert_job_state(continuation_id, JobState::Ready).await;
            }
            env.assert_lanes_empty().await;
            assert_eq!(env.run_task(first_id, 0, &value(2, 0)).await, JobState::Succeeded);
            env.assert_job_state(continuation_id, JobState::Running).await;
            env.drain_ready_tasks(&[(continuation_id, &READER)]).await;
            env.audit().await;

            let env = if restarts {
                let env = env.restart().await;
                env.drain_ready_tasks(&[(continuation_id, &READER)]).await;
                env.assert_lanes_empty().await;
                env
            } else {
                env
            };
            let reads = env.observe(HookPoint::StageResultBeforeRead, HookFilter::default());
            let expected = [
                vec![value(2, 0)],
                vec![value(2, 1)],
                vec![value(2, 2)],
                vec![value(5, 0)],
            ];
            let failed_instance_id = env.read_stage(continuation_id, &expected).await;
            env.service
                .fail_task_instance(
                    env.service.session_id(),
                    continuation_id,
                    failed_instance_id,
                    TaskId::Index(0),
                    "broken".to_owned(),
                )
                .await
                .map(|state| assert_eq!(state, JobState::Failed))?;
            env.assert_job_state(root_id, JobState::Failed).await;
            assert_eq!(reads.hits(), 1);
            env.audit().await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_result_of_a_waiting_continuation_is_its_jobs_and_the_stage_is_read_once()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&WITH_COMMIT).await;
    let many_readers = JobShape {
        num_tasks: 20,
        ..READER
    };
    let (sibling_ids, continuation_id) =
        env.open_stage(root_id, &value(1, 0), stage(&many_readers)).await;
    for (index, sibling_id) in sibling_ids.iter().enumerate() {
        env.assert_no_result(root_id, JobState::BlockingOnChildren).await;
        env.run_task(*sibling_id, 0, &value(2, index)).await;
    }
    env.drain_ready_tasks(&[(continuation_id, &many_readers)]).await;
    let reads = env.observe(HookPoint::StageResultBeforeRead, HookFilter::default());
    let instances = (0..20).map(|task_index| {
        let service = env.service.clone();
        let execution_manager_id = env.execution_manager_id;
        tokio::spawn(async move {
            service
                .create_task_instance(
                    service.session_id(),
                    continuation_id,
                    TaskId::Index(task_index),
                    execution_manager_id,
                )
                .await
        })
    });
    for (task_index, instance) in instances.collect::<Vec<_>>().into_iter().enumerate() {
        let context = join(instance).await?;
        let inputs: StageInputs = TaskInputsSerializer::deserialize(&context.serialized_task_io)?;
        assert_eq!(inputs.stage_result, [vec![value(2, 0)], vec![value(2, 1)]]);
        env.task_success(
            continuation_id,
            task_index,
            context.task_instance_id,
            &value(3, task_index),
            Vec::new(),
        )
        .await?;
    }
    assert_eq!(reads.hits(), 1);
    let (instance_id, outputs) = env.commit_instance(root_id).await;
    assert_eq!(outputs, task_outputs([value(1, 0)]));
    env.commit_success(root_id, instance_id).await?;
    let expected = task_outputs((0..20).map(|task_index| value(3, task_index)));
    assert_eq!(env.service.get_job_outputs(root_id).await?, expected);
    let env = env.restart().await;
    assert_eq!(env.service.get_job_outputs(root_id).await?, expected);
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_at_any_point_of_the_start_of_a_continuation_repeats_only_what_is_not_stored()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        for (point, is_stored) in [
            (HookPoint::TaskSuccessAfterTcbFlip, false),
            (HookPoint::TaskSuccessBeforeOutputsCommit, false),
            (HookPoint::CommitterBeforeReceive, false),
            (HookPoint::CommitterRoundBeforeDbWrite, false),
            (HookPoint::CommitterRoundAfterDbWrite, true),
            (HookPoint::CommitterBeforeContinuationPublish, true),
            (HookPoint::StageResultBeforeRead, true),
            (HookPoint::CreateInstanceBeforePoolSend, true),
        ] {
            let what = format!("{point:?}, early publication {early_publication}");
            let env = start(early_publication).await;
            let root_id = env.start_root(&JobShape::ONE_TASK).await;
            let (sibling_ids, continuation_id) =
                env.open_stage(root_id, &value(1, 0), stage(&READER)).await;
            env.run_task(sibling_ids[0], 0, &value(2, 0)).await;
            let instance_id = env.create_instance(sibling_ids[1], TaskId::Index(0)).await;
            let crash = env.hooks.arm(
                point,
                HookFilter::default(),
                HookAction::Panic,
                HookCount::Once,
            );
            let report = env
                .task_success(sibling_ids[1], 0, instance_id, &value(2, 1), Vec::new())
                .await;
            if report.is_ok() {
                let _ = bounded_rpc(env.service.create_task_instance(
                    env.service.session_id(),
                    continuation_id,
                    TaskId::Index(0),
                    env.execution_manager_id,
                ))
                .await;
            }
            assert_eq!(crash.hits(), 1, "{what}");

            let env = env.restart().await;
            if is_stored {
                assert_eq!(env.row_state(sibling_ids[1]).await, JobState::Succeeded, "{what}");
            } else {
                env.assert_job_state(continuation_id, JobState::Ready).await;
                env.drain_ready_tasks(&[(sibling_ids[1], &JobShape::ONE_TASK)]).await;
                env.assert_lanes_empty().await;
                env.audit().await;
                env.run_task(sibling_ids[1], 0, &value(6, 1)).await;
            }
            env.assert_job_state(continuation_id, JobState::Running).await;
            env.drain_ready_tasks(&[(continuation_id, &READER)]).await;
            env.assert_lanes_empty().await;
            env.audit().await;
            let second = value(if is_stored { 2 } else { 6 }, 1);
            let instance_id = env
                .read_stage(continuation_id, &[vec![value(2, 0)], vec![second]])
                .await;
            env.task_success(continuation_id, 0, instance_id, &value(3, 0), Vec::new()).await?;
            env.assert_result(root_id, &value(3, 0), &what).await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cancel_or_a_failure_beside_the_last_siblings_success_ends_the_waiting_continuation()
-> anyhow::Result<()> {
    let waiting = JobShape {
        with_cleanup: true,
        ..READER
    };
    let fragile = JobShape {
        execution_policy: Some(NO_RETRY),
        ..JobShape::ONE_TASK
    };
    for is_cancel in [true, false] {
        for is_in_one_round in [true, false] {
            let what = format!("cancel: {is_cancel}, in one round: {is_in_one_round}");
            let env = TestEnv::start().await;
            let root_id = env.start_root(&JobShape::ONE_TASK).await;
            // The failing job is another child of the root, whose continuation is two levels below.
            let instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
            env.task_success(
                root_id,
                0,
                instance_id,
                &value(1, 0),
                vec![JobShape::ONE_TASK.child(), fragile.child()],
            )
            .await?;
            let &[parent_id, fragile_id] = &env.children_of(root_id).await[..] else {
                panic!("the root should have two children");
            };
            env.drain_ready_tasks(&[(parent_id, &JobShape::ONE_TASK), (fragile_id, &fragile)])
                .await;
            let (sibling_ids, continuation_id) =
                env.open_stage(parent_id, &value(1, 1), stage(&waiting)).await;
            env.run_task(sibling_ids[0], 0, &value(2, 0)).await;
            let last_instance_id = env.create_instance(sibling_ids[1], TaskId::Index(0)).await;
            let fragile_instance_id = env.create_instance(fragile_id, TaskId::Index(0)).await;

            let end = async {
                if is_cancel {
                    env.cancel(root_id).await
                } else {
                    env.task_failure(fragile_id, TaskId::Index(0), fragile_instance_id, "broken")
                        .await
                }
            };
            let success =
                env.task_success(sibling_ids[1], 0, last_instance_id, &value(2, 1), Vec::new());
            let (end, success) = if is_in_one_round {
                let pause = env.pause(HookPoint::CommitterBeforeReceive, HookFilter::default());
                let submitted = env.observe(HookPoint::JobEventAfterSubmit, HookFilter::default());
                let success = tokio::spawn(success);
                crate::runtime_infra::reached(&submitted, 1).await;
                let release = async {
                    crate::runtime_infra::reached(&submitted, 2).await;
                    pause.release();
                };
                let (end, ()) = tokio::join!(end, release);
                (end, join(success).await)
            } else {
                let end = end.await;
                (end, success.await)
            };
            assert_eq!(
                end?,
                if is_cancel { JobState::Cancelled } else { JobState::Failed },
                "{what}"
            );
            assert!(
                matches!(
                    success,
                    Err(StorageServerError::Cache(CacheError::StaleState(_)))
                ),
                "{what}: the success gave {success:?}"
            );
            let (ended, aborted) = if is_cancel {
                (JobState::Cancelled, JobState::Cancelled)
            } else {
                (JobState::Failed, JobState::Cancelled)
            };
            env.assert_states(
                &HashMap::from([
                    (root_id, ended),
                    (fragile_id, ended),
                    (parent_id, aborted),
                    (sibling_ids[0], JobState::Succeeded),
                    (sibling_ids[1], aborted),
                    (continuation_id, JobState::Cancelled),
                ]),
                &what,
            )
            .await;
            // No cleanup task runs for a job that never started.
            env.assert_lanes_empty().await;
            env.audit().await;
            let env = env.restart().await;
            env.assert_lanes_empty().await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_stage_result_over_its_limit_fails_the_job_and_one_at_the_limit_is_read()
-> anyhow::Result<()> {
    // A value of a byte string is encoded as an array with one or two bytes per byte.
    let encoded_size = |value: &[u8]| task_outputs([value])[0].len() as u64;
    let large = vec![0_u8; 1_300_000];
    let num_siblings = 3_u64;
    let rest = MAX_STAGE_RESULT_SIZE
        - num_siblings * STAGE_RESULT_OVERHEAD
        - 2 * encoded_size(&large)
        - encoded_size(&large)
        + large.len() as u64;
    let message = format!(
        "the results of the job's children exceed the limit of {MAX_STAGE_RESULT_SIZE} bytes for \
         the stage result that its continuation reads"
    );
    for restarts in [false, true] {
        for (excess, reads_stage_result) in [(-100_i64, true), (1, true), (1, false)] {
            let what = format!("{excess} bytes over, read: {reads_stage_result}");
            let env = TestEnv::start().await;
            let root_id = env.start_root(&JobShape::ONE_TASK).await;
            let parent_id = env.continue_job(root_id, &value(1, 0), &JobShape::ONE_TASK).await;
            let shape = JobShape {
                reads_stage_result,
                ..JobShape::ONE_TASK
            };
            let mut children = stage(&shape);
            children.push(WITH_COMMIT.child());
            let (sibling_ids, continuation_id) =
                env.open_stage(parent_id, &value(1, 1), children).await;
            assert_eq!(env.run_task(sibling_ids[1], 0, &large).await, JobState::Succeeded);
            // The size of this sibling's result is that of its continuation's, which has ended when
            // the service restarts, while the sibling still has to commit.
            let inner_id =
                env.continue_job(sibling_ids[2], &value(1, 2), &JobShape::ONE_TASK).await;
            assert_eq!(env.run_task(inner_id, 0, &large).await, JobState::Succeeded);
            let env = if restarts {
                let env = env.restart().await;
                env.drain_ready_tasks(&[(sibling_ids[0], &JobShape::ONE_TASK)]).await;
                env
            } else {
                env
            };
            let (commit_instance_id, _) = env.commit_instance(sibling_ids[2]).await;
            env.commit_success(sibling_ids[2], commit_instance_id).await?;
            env.assert_job_state(continuation_id, JobState::Ready).await;
            let last = vec![0_u8; usize::try_from(rest.checked_add_signed(excess).unwrap())?];
            assert_eq!(
                env.run_task(sibling_ids[0], 0, &last).await,
                JobState::Succeeded,
                "{what}"
            );
            if excess > 0 && reads_stage_result {
                env.assert_states(
                    &HashMap::from([
                        (root_id, JobState::Failed),
                        (parent_id, JobState::Failed),
                        (sibling_ids[0], JobState::Succeeded),
                        (continuation_id, JobState::Cancelled),
                    ]),
                    &what,
                )
                .await;
                assert_eq!(
                    env.service.get_job_error(root_id).await?,
                    format!("descendant job {parent_id} failed: {message}")
                );
                env.assert_lanes_empty().await;
            } else {
                env.assert_job_state(continuation_id, JobState::Running).await;
                env.drain_ready_tasks(&[(continuation_id, &shape)]).await;
                let instance_id = if reads_stage_result {
                    env.read_stage(
                        continuation_id,
                        &[vec![last], vec![large.clone()], vec![large.clone()]],
                    )
                    .await
                } else {
                    env.create_instance(continuation_id, TaskId::Index(0)).await
                };
                env.task_success(continuation_id, 0, instance_id, &value(3, 0), Vec::new())
                    .await?;
                env.assert_result(root_id, &value(3, 0), &what).await;
            }
            env.audit().await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_continuation_reads_the_results_of_1023_siblings_that_fill_the_limit()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let num_siblings = MAX_CHILDREN_PER_JOB - 1;
    let mut children = vec![JobShape::ONE_TASK.child(); num_siblings];
    children.push(continuation(&READER));
    let (sibling_ids, continuation_id) = env.open_stage(root_id, &value(1, 0), children).await;
    // The header of a value of this size has three bytes. The rest is for the task's other input.
    let size = usize::try_from(MAX_STAGE_RESULT_SIZE - 1_024)? / num_siblings
        - usize::try_from(STAGE_RESULT_OVERHEAD)?
        - 3;
    let mut results = Vec::new();
    for (index, sibling_id) in sibling_ids.iter().enumerate() {
        let mut result = vec![1_u8; size];
        result[index] = 0;
        env.run_task(*sibling_id, 0, &result).await;
        results.push(vec![result]);
    }
    env.drain_ready_tasks(&[(continuation_id, &READER)]).await;
    env.read_stage(continuation_id, &results).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_success_that_aborts_jobs_which_its_round_changes_is_planned_in_the_next_round()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let mut children = stage(&READER);
    children.push(JobShape::ONE_TASK.child());
    let (sibling_ids, continuation_id) = env.open_stage(root_id, &value(1, 0), children).await;
    let large = vec![0_u8; 3_000_000];
    env.run_task(sibling_ids[0], 0, &large).await;
    let registering_id = env.create_instance(sibling_ids[1], TaskId::Index(0)).await;
    let large_id = env.create_instance(sibling_ids[2], TaskId::Index(0)).await;

    let pause = env.pause(HookPoint::CommitterBeforeReceive, HookFilter::default());
    let submitted = env.observe(HookPoint::JobEventAfterSubmit, HookFilter::default());
    let registration = tokio::spawn(env.task_success(
        sibling_ids[1],
        0,
        registering_id,
        &value(2, 0),
        vec![JobShape::ONE_TASK.child()],
    ));
    crate::runtime_infra::reached(&submitted, 1).await;
    let success = tokio::spawn(env.task_success(sibling_ids[2], 0, large_id, &large, Vec::new()));
    crate::runtime_infra::reached(&submitted, 2).await;
    pause.release();
    assert_eq!(join(registration).await?, JobState::BlockingOnChildren);
    assert_eq!(join(success).await?, JobState::Succeeded);
    let grandchild_ids = env.children_of(sibling_ids[1]).await;
    env.assert_states(
        &HashMap::from([
            (root_id, JobState::Failed),
            (sibling_ids[1], JobState::Cancelled),
            (grandchild_ids[0], JobState::Cancelled),
            (sibling_ids[2], JobState::Succeeded),
            (continuation_id, JobState::Cancelled),
        ]),
        "after the round",
    )
    .await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn startup_fails_a_tree_whose_waiting_continuation_has_no_active_sibling()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let (sibling_ids, continuation_id) =
        env.open_stage(root_id, &value(1, 0), stage(&READER)).await;
    for sibling_id in &sibling_ids {
        env.run_task(*sibling_id, 0, &value(2, 0)).await;
    }
    let env = env.stop().await;
    sqlx::query("UPDATE `jobs` SET `state` = 'Ready' WHERE `id` = ?;")
        .bind(continuation_id)
        .execute(&env.pool)
        .await?;
    let env = env.start(TestHooks::default()).await;
    assert_eq!(env.row_state(root_id).await, JobState::Failed);
    assert_eq!(env.row_state(continuation_id).await, JobState::Cancelled);
    assert_eq!(
        env.service.get_job_error(root_id).await?,
        format!(
            "tree invariant violation: I2: the continuation of the job {root_id} waits without an \
             active sibling"
        )
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_root_cannot_read_a_stage_result_and_a_child_cannot_be_started() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let result = bounded_rpc(env.submit_compressed_attempt(
        env.resource_group_id,
        READER.child().job,
        SubmissionToken::generate(),
        true,
    ))
    .await;
    assert!(
        matches!(result, Err(StorageServerError::BadRequest(_))),
        "the submission gave {result:?}"
    );
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let (_, continuation_id) = env.open_stage(root_id, &value(1, 0), stage(&READER)).await;
    let result = env.service.start_job(continuation_id).await;
    assert!(
        matches!(result, Err(StorageServerError::BadRequest(_))),
        "the start gave {result:?}"
    );
    let result = env
        .service
        .create_task_instance(
            env.service.session_id(),
            continuation_id,
            TaskId::Index(0),
            env.execution_manager_id,
        )
        .await;
    assert!(
        matches!(
            result,
            Err(StorageServerError::Cache(CacheError::Internal(InternalError::JobNotStarted)))
        ),
        "an instance of a waiting job gave {result:?}"
    );
    env.assert_job_state(continuation_id, JobState::Ready).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_at_any_point_of_the_registration_of_a_stage_stores_all_of_it_or_nothing()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        for (point, is_stored) in [
            (HookPoint::TaskSuccessAfterTcbFlip, false),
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
            let instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
            let crash =
                env.hooks.arm(point, HookFilter::default(), HookAction::Panic, HookCount::Once);
            let report =
                env.task_success(root_id, 0, instance_id, &value(1, 0), stage(&READER)).await;
            assert!(report.is_err(), "{what}: the report gave {report:?}");
            assert_eq!(crash.hits(), 1, "{what}");

            let env = env.restart().await;
            let (sibling_ids, continuation_id) = if is_stored {
                let mut sibling_ids = env.children_of(root_id).await;
                let continuation_id = sibling_ids.remove(1);
                env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks_of(&sibling_ids)).await;
                (sibling_ids, continuation_id)
            } else {
                assert_eq!(env.child_rows(root_id).await, Vec::new(), "{what}");
                env.drain_ready_tasks(&[(root_id, &JobShape::ONE_TASK)]).await;
                env.open_stage(root_id, &value(1, 0), stage(&READER)).await
            };
            assert_eq!(env.continuation_of(root_id).await, Some(continuation_id), "{what}");
            env.assert_job_state(continuation_id, JobState::Ready).await;
            env.assert_lanes_empty().await;
            env.audit().await;
            for (index, sibling_id) in sibling_ids.iter().enumerate() {
                env.run_task(*sibling_id, 0, &value(2, index)).await;
            }
            let instance_id = env
                .read_stage(continuation_id, &[vec![value(2, 0)], vec![value(2, 1)]])
                .await;
            env.task_success(continuation_id, 0, instance_id, &value(3, 0), Vec::new()).await?;
            env.assert_result(root_id, &value(3, 0), &what).await;
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn siblings_that_end_before_they_are_stored_do_not_start_the_continuation_earlier()
-> anyhow::Result<()> {
    let env = start(true).await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let pause = env.pause(HookPoint::CommitterRoundBeforeDbWrite, HookFilter::default());
    let registration = tokio::spawn(env.task_success(
        root_id,
        0,
        instance_id,
        &value(1, 0),
        stage(&READER),
    ));
    crate::runtime_infra::reached(&pause, 1).await;
    let children = env.cached_children(root_id).await;
    let &[(first_id, _), (continuation_id, _), (second_id, _)] = &children[..] else {
        panic!("the root should have three cached children, has {children:?}");
    };
    env.assert_provisional(continuation_id, "before the write").await;
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks_of(&[first_id, second_id])).await;
    env.assert_lanes_empty().await;

    let submitted = env.observe(HookPoint::JobEventAfterSubmit, HookFilter::default());
    let mut reports = Vec::new();
    for (index, sibling_id) in [first_id, second_id].into_iter().enumerate() {
        let instance_id = env.create_instance(sibling_id, TaskId::Index(0)).await;
        reports.push(tokio::spawn(env.task_success(
            sibling_id,
            0,
            instance_id,
            &value(2, index),
            Vec::new(),
        )));
    }
    crate::runtime_infra::reached(&submitted, 2).await;
    env.assert_provisional(continuation_id, "after its siblings' tasks").await;
    env.assert_lanes_empty().await;
    pause.release();
    assert_eq!(join(registration).await?, JobState::BlockingOnChildren);
    for report in reports {
        assert_eq!(join(report).await?, JobState::Succeeded);
    }
    env.drain_ready_tasks(&[(continuation_id, &READER)]).await;
    env.read_stage(continuation_id, &[vec![value(2, 0)], vec![value(2, 1)]]).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}
