//! How a child-set round that publishes its children before its database write recovers from a
//! crash, a newer storage process or a failure to open its transaction, on `MariaDB`.

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::Id;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::InternalError;
use spider_storage::cache::job::Visibility;
use spider_storage::db::DbError;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;

use crate::db_proxy::CommandKind;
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

/// The start of the query that opens a round's transaction: its `BEGIN` and its fence read, in one
/// batch.
const ROUND_OPEN_PREFIX: &str = "BEGIN; SELECT `session_id` FROM `storage_fence`";

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_after_early_publication_leaves_no_child_rows_and_reruns_the_parent()
-> anyhow::Result<()> {
    for (crash_point, holds_db_responses) in [
        (HookPoint::CommitterRoundAfterEarlyPublication, false),
        (HookPoint::CommitterRoundAfterEarlyPublication, true),
        (HookPoint::CommitterRoundBeforeDbWrite, false),
    ] {
        let env = start_with_early_publication(holds_db_responses).await;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let crash = env.hooks.arm(
            crash_point,
            HookFilter::job(root_id),
            HookAction::Panic,
            HookCount::Once,
        );

        let registration = if holds_db_responses {
            let proxy = env
                .db_proxy
                .as_ref()
                .context("the env should have a proxy")?;
            let receive_pause =
                env.pause(HookPoint::CommitterBeforeReceive, HookFilter::job(root_id));
            let registration = tokio::spawn(env.task_success(
                root_id,
                0,
                task_instance_id,
                &value(0x10, 0),
                vec![JobShape::ONE_TASK.child(); NUM_CHILDREN],
            ));
            reached(&receive_pause, 1).await;
            proxy.hold_responses();
            receive_pause.release();
            let registration = join(registration).await;
            proxy.release_responses();
            registration
        } else {
            register_children(&env, root_id, task_instance_id).await
        };
        assert_poisoned_or_stopping(&registration, "the registration");
        assert_eq!(crash.hits(), 1);
        assert!(env.is_fatal());
        let provisional_child_ids = provisional_children(&env, root_id).await;
        let old_session_id = env.service.session_id();

        let env = env.restart().await;
        assert_eq!(
            env.children_of(root_id).await,
            Vec::new(),
            "a child published before a crash at {crash_point:?} (database responses held: \
             {holds_db_responses}) should have no row"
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
        rerun_parent(&env, root_id, &provisional_child_ids).await;
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_after_an_early_published_round_commits_recovers_its_children_and_their_tasks()
-> anyhow::Result<()> {
    let env = start_with_early_publication(false).await;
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
async fn a_newer_process_kills_the_open_transaction_of_a_round_published_early()
-> anyhow::Result<()> {
    let env = start_with_early_publication(false).await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let write_pause = env.pause(
        HookPoint::CommitterRoundBeforeDbWrite,
        HookFilter::job(root_id),
    );
    let registration = tokio::spawn(env.task_success(
        root_id,
        0,
        task_instance_id,
        &value(0x10, 0),
        vec![JobShape::ONE_TASK.child(); NUM_CHILDREN],
    ));
    reached(&write_pause, 1).await;
    let provisional_child_ids = provisional_children(&env, root_id).await;

    let rival = env.start_newer_process().await;
    write_pause.release();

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

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_fenced_off_round_publishes_its_children_writes_nothing_and_shuts_down()
-> anyhow::Result<()> {
    let env = start_with_early_publication(true).await;
    let proxy = env
        .db_proxy
        .as_ref()
        .context("the env should have a proxy")?;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    let rival = env.start_newer_process().await;

    let registration = register_children(&env, root_id, task_instance_id).await;
    assert_poisoned_or_stopping(&registration, "the fenced-off registration");
    assert!(env.is_fatal());
    let provisional_child_ids = provisional_children(&env, root_id).await;
    env.drain_lane(Lane::Task, &ready_tasks(&provisional_child_ids))
        .await;
    let round_commands = proxy.commands_since_query(ROUND_OPEN_PREFIX);
    assert!(
        round_commands.first().is_some_and(|open| open.is_answered),
        "the fenced-off round should have opened its transaction, got {round_commands:?}"
    );
    assert!(
        round_commands[1..]
            .iter()
            .all(|command| command.kind == CommandKind::Quit),
        "the fenced-off round should send nothing after its fence read but the connection's \
         close, got {round_commands:?}"
    );
    assert_eq!(env.children_of(root_id).await, Vec::new());
    assert_eq!(env.row_state(root_id).await, JobState::Running);
    rival
        .stop()
        .await
        .context("the newer process should stop cleanly")?;

    let env = env.restart().await;
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(root_id))
        .await;
    rerun_parent(&env, root_id, &provisional_child_ids).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_broken_connection_at_the_open_after_early_publication_shuts_the_service_down()
-> anyhow::Result<()> {
    let env = start_with_early_publication(true).await;
    let proxy = env
        .db_proxy
        .as_ref()
        .context("the env should have a proxy")?;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
    proxy.cut_connection_at_query(ROUND_OPEN_PREFIX);
    let write_hook = env.observe(
        HookPoint::CommitterRoundBeforeDbWrite,
        HookFilter::job(root_id),
    );

    let registration = register_children(&env, root_id, task_instance_id).await;
    assert_poisoned_or_stopping(&registration, "the registration whose open failed");
    assert!(env.is_fatal());
    assert_eq!(write_hook.hits(), 0);
    let provisional_child_ids = provisional_children(&env, root_id).await;
    env.drain_lane(Lane::Task, &ready_tasks(&provisional_child_ids))
        .await;
    assert_eq!(env.children_of(root_id).await, Vec::new());
    assert_eq!(env.row_state(root_id).await, JobState::Running);

    let env = env.restart().await;
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(root_id))
        .await;
    rerun_parent(&env, root_id, &provisional_child_ids).await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

/// Starts a [`TestEnv`] whose runtime publishes new jobs early, and reaches the database through a
/// proxy if `routes_db_through_proxy`.
///
/// # Returns
///
/// The started environment.
async fn start_with_early_publication(routes_db_through_proxy: bool) -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig {
            early_publication: true,
        },
        routes_db_through_proxy,
        ..TestRuntimeConfig::default()
    })
    .await
}

/// Registers [`NUM_CHILDREN`] children of `root_id` again, after a restart that found the root
/// running without children, and runs them and the root to success.
///
/// # Panics
///
/// Panics if `provisional_child_ids` is empty, if a re-created child's ID isn't above every one of
/// `provisional_child_ids`, or if a child or the root does not succeed.
async fn rerun_parent(env: &TestEnv, root_id: JobId, provisional_child_ids: &[JobId]) {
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
        .expect("the round should have published children");
    assert!(
        child_ids
            .iter()
            .all(|child_id| child_id.get() > max_provisional_child_id),
        "the re-created children {child_ids:?} should have IDs above the provisional children \
         {provisional_child_ids:?}"
    );
    run_children_to_success(env, root_id, &child_ids).await;
}

/// # Returns
///
/// The ready task of each of `child_ids`, one-task jobs, in order.
fn ready_tasks(child_ids: &[JobId]) -> Vec<(JobId, TaskId)> {
    child_ids
        .iter()
        .flat_map(|child_id| JobShape::ONE_TASK.ready_tasks(*child_id))
        .collect()
}

/// Asserts that `result` is [`InternalError::TreePoisoned`], or the shutdown that the poisoned tree
/// caused if the handler saw the shutdown first.
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_poisoned_or_stopping(result: &JobResult, what: &str) {
    assert!(
        matches!(
            result,
            Err(
                StorageServerError::Cache(CacheError::Internal(InternalError::TreePoisoned))
                    | StorageServerError::Stopping(_)
            )
        ),
        "{what}: the report should fail with a poisoned tree or the shutdown, got {result:?}"
    );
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
