//! How a child-set round that publishes its children before its database write recovers from a
//! crash or a newer storage process, on `MariaDB`.

use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::Id;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_storage::DatabaseConfig;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::InternalError;
use spider_storage::cache::job::Visibility;
use spider_storage::db::DbError;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::state::create_runtime_with_hooks;
use spider_storage::state::runtime::RuntimeConfig;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;

use crate::mariadb_infra::root_credentials;
use crate::runtime_infra::JobResult;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::value;

/// The number of children that each test's root registers.
const NUM_CHILDREN: usize = 3;

/// How long a newer storage process may take to start while it fences off an older one.
const RIVAL_START_TIMEOUT: Duration = Duration::from_secs(10);

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_after_early_publication_leaves_no_child_rows_and_reruns_the_parent()
-> anyhow::Result<()> {
    let env = start_with_early_publication().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let crash = env.hooks.arm(
        HookPoint::CommitterRoundAfterEarlyPublication,
        HookFilter::job(root_id),
        HookAction::Panic,
        HookCount::Once,
    );

    let registration = register_children(&env, root_id, task_instance_id).await;
    assert_poisoned(&registration, "the registration");
    assert_eq!(crash.hits(), 1);
    assert!(env.is_fatal());
    let provisional_child_ids = provisional_children(&env, root_id).await;
    let old_session_id = env.service.session_id();

    let env = env.restart().await;
    assert_eq!(
        env.children_of(root_id).await,
        Vec::new(),
        "a child published before a crash before its round's write should have no row"
    );
    env.assert_job_state(root_id, JobState::Running).await;
    for child_id in &provisional_child_ids {
        let stale_session_instance = env
            .service
            .create_task_instance(
                old_session_id,
                *child_id,
                TaskId::Index(0),
                env.execution_manager_id,
            )
            .await;
        assert!(
            matches!(
                stale_session_instance,
                Err(StorageServerError::StaleSession(_))
            ),
            "an instance of the provisional child {child_id} in the old session gave \
             {stale_session_instance:?}"
        );
        env.assert_not_cached(*child_id, "after the restart").await;
    }
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(root_id))
        .await;
    env.assert_lanes_empty().await;

    let child_ids = env
        .register_children(
            root_id,
            &value(0x10, 0),
            &[JobShape::ONE_TASK; NUM_CHILDREN],
        )
        .await;
    let max_provisional_child_id = provisional_child_ids
        .iter()
        .map(Id::get)
        .max()
        .context("the crashed round should have published children")?;
    assert!(
        child_ids
            .iter()
            .all(|child_id| child_id.get() > max_provisional_child_id),
        "the re-created children {child_ids:?} should have IDs above the provisional children \
         {provisional_child_ids:?}"
    );
    run_children_to_success(&env, root_id, &child_ids).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_after_an_early_published_round_commits_recovers_its_children_and_their_tasks()
-> anyhow::Result<()> {
    let env = start_with_early_publication().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let crash = env.hooks.arm(
        HookPoint::CommitterRoundAfterDbWrite,
        HookFilter::job(root_id),
        HookAction::Panic,
        HookCount::Once,
    );

    let registration = register_children(&env, root_id, task_instance_id).await;
    assert_poisoned(&registration, "the registration");
    assert_eq!(crash.hits(), 1);
    let provisional_child_ids = provisional_children(&env, root_id).await;
    assert_eq!(env.children_of(root_id).await, provisional_child_ids);

    let env = env.restart().await;
    env.assert_job_state(root_id, JobState::BlockingOnChildren)
        .await;
    for child_id in &provisional_child_ids {
        env.assert_job_state(*child_id, JobState::Running).await;
    }
    let ready_tasks: Vec<(JobId, TaskId)> = provisional_child_ids
        .iter()
        .flat_map(|child_id| JobShape::ONE_TASK.ready_tasks(*child_id))
        .collect();
    env.drain_lane(Lane::Task, &ready_tasks).await;
    env.assert_lanes_empty().await;
    run_children_to_success(&env, root_id, &provisional_child_ids).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_newer_process_kills_the_write_of_a_round_paused_after_early_publication()
-> anyhow::Result<()> {
    let env = start_with_early_publication().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let publication_pause = env.pause(
        HookPoint::CommitterRoundAfterEarlyPublication,
        HookFilter::job(root_id),
    );
    let registration = tokio::spawn(env.task_success(
        root_id,
        0,
        task_instance_id,
        &value(0x10, 0),
        vec![JobShape::ONE_TASK.child(); NUM_CHILDREN],
    ));
    reached(&publication_pause, 1).await;
    let provisional_child_ids = provisional_children(&env, root_id).await;

    let rival_config = RuntimeConfig {
        db: DatabaseConfig {
            credentials: root_credentials(),
            ..env.config.db.clone()
        },
        ..env.config.clone()
    };
    let rival = tokio::time::timeout(
        RIVAL_START_TIMEOUT,
        create_runtime_with_hooks(&rival_config, TestHooks::default()),
    )
    .await
    .context("the newer process should fence off the older one in time")?
    .context("the newer process should start")?;
    publication_pause.release();

    let registration = join(registration).await;
    assert!(
        matches!(
            registration,
            Err(
                StorageServerError::Cache(CacheError::Internal(InternalError::TreePoisoned))
                    | StorageServerError::Stopping(_)
            )
        ),
        "the registration whose write was killed should fail with a poisoned tree, or with the \
         shutdown that the poisoned tree caused if the handler sees the shutdown first, got \
         {registration:?}"
    );
    assert!(env.is_fatal());
    assert_eq!(
        env.children_of(root_id).await,
        Vec::new(),
        "a child of the killed write should have no row"
    );
    assert_eq!(env.row_state(root_id).await, JobState::Running);
    let rival_service = rival.get_service_state();
    assert_eq!(
        rival_service
            .get_job_state(root_id)
            .await
            .context("the newer process should have recovered the root")?,
        JobState::Running
    );
    for child_id in &provisional_child_ids {
        let child_state = rival_service.get_job_state(*child_id).await;
        assert!(
            matches!(
                child_state,
                Err(StorageServerError::Db(DbError::JobNotFound(not_found_id)))
                    if not_found_id == *child_id
            ),
            "the newer process should not know the provisional child {child_id}, got \
             {child_state:?}"
        );
    }
    drop(rival_service);
    rival
        .stop()
        .await
        .context("the newer process should stop cleanly")?;
    env.finish().await;
    Ok(())
}

/// Starts a [`TestEnv`] whose runtime publishes new jobs early.
///
/// # Returns
///
/// The started environment.
async fn start_with_early_publication() -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig {
            early_publication: true,
        },
        ..TestRuntimeConfig::default()
    })
    .await
}

/// Reports the success of the instance `task_instance_id` of `parent_id`'s task 0, with
/// [`NUM_CHILDREN`] one-task children.
///
/// # Returns
///
/// The report's result.
async fn register_children(
    env: &TestEnv,
    parent_id: JobId,
    task_instance_id: TaskInstanceId,
) -> JobResult {
    env.task_success(
        parent_id,
        0,
        task_instance_id,
        &value(0x10, 0),
        vec![JobShape::ONE_TASK.child(); NUM_CHILDREN],
    )
    .await
}

/// # Returns
///
/// The IDs of the cached children of `parent_id`, by ascending ID.
///
/// # Panics
///
/// Panics if `parent_id` does not have [`NUM_CHILDREN`] cached children, all provisional.
async fn provisional_children(env: &TestEnv, parent_id: JobId) -> Vec<JobId> {
    let cached_children = env.cached_children(parent_id).await;
    assert_eq!(cached_children.len(), NUM_CHILDREN);
    assert!(
        cached_children
            .iter()
            .all(|(_, visibility)| *visibility == Visibility::Provisional),
        "the children of a round that did not finish should be provisional, got \
         {cached_children:?}"
    );
    cached_children
        .into_iter()
        .map(|(child_id, _)| child_id)
        .collect()
}

/// Runs task 0 of each of `child_ids`, the children of the one-task root `root_id`, to success, and
/// waits for the root to succeed.
///
/// # Panics
///
/// Panics if a child or the root does not succeed.
async fn run_children_to_success(env: &TestEnv, root_id: JobId, child_ids: &[JobId]) {
    for (index, child_id) in child_ids.iter().enumerate() {
        assert_eq!(
            env.run_task(*child_id, 0, &value(0x20, index)).await,
            JobState::Succeeded
        );
    }
    env.assert_job_state(root_id, JobState::Succeeded).await;
}

/// Asserts that `result` is [`InternalError::TreePoisoned`].
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_poisoned(result: &JobResult, what: &str) {
    assert!(
        matches!(
            result,
            Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::TreePoisoned
            )))
        ),
        "{what}: the report should fail with a poisoned tree, got {result:?}"
    );
}
