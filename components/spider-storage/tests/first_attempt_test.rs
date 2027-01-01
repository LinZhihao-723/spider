//! How a first attempt of a job submission, which doesn't look its token up and whose job is
//! inserted in one fenced autocommit statement while the job is published, creates its job on
//! `MariaDB`.

use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::InternalError;
use spider_storage::db::DbError;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::state::SubmittedJob;
use spider_storage::test_hooks::ArmedHook;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;

use crate::db_proxy::CommandKind;
use crate::db_proxy::CutPoint;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::ROUND_OPEN_PREFIX;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::value;

/// How long a test lets a submission run that it expects to stay unanswered.
const UNANSWERED_WAIT: Duration = Duration::from_millis(200);

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn concurrent_submissions_of_a_token_create_one_job_with_its_first_attempt()
-> anyhow::Result<()> {
    let env = start(false).await;
    let token = SubmissionToken::generate();
    let after_insert = env.pause(
        HookPoint::CommitterCreateRootAfterInsert,
        HookFilter::default(),
    );

    let first = tokio::spawn(env.submit_attempt(env.resource_group_id, token, true));
    reached(&after_insert, 1).await;
    let another_first_attempt =
        tokio::spawn(env.submit_attempt(env.resource_group_id, token, true));
    let repeat = tokio::spawn(env.submit(env.resource_group_id, token));
    tokio::time::sleep(UNANSWERED_WAIT).await;
    assert!(
        !another_first_attempt.is_finished() && !repeat.is_finished(),
        "a concurrent submission of the token should wait for the first attempt's creation"
    );
    after_insert.release();

    let created = join(first).await?;
    assert_eq!(created.state, JobState::Running);
    assert_eq!(join(another_first_attempt).await?, created);
    assert_eq!(join(repeat).await?, created);
    assert_eq!(env.submit(env.resource_group_id, token).await?, created);
    assert_eq!(env.num_job_rows().await, 1);
    assert_eq!(env.submission_token_rows(token).await, [created.job_id]);
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_first_attempt_of_a_committed_token_creates_another_job_that_no_repeat_is_answered_with()
-> anyhow::Result<()> {
    let env = start(false).await;
    let token = SubmissionToken::generate();
    let first = env
        .submit_attempt(env.resource_group_id, token, true)
        .await?;

    let second = env
        .submit_attempt(env.resource_group_id, token, true)
        .await?;
    assert_eq!(second.state, JobState::Running);
    assert_ne!(second.job_id, first.job_id);
    assert!(env.has_row(second.job_id).await);
    assert!(!env.is_fatal(), "a duplicate token should not be fatal");
    assert_eq!(
        env.submission_token_rows(token).await,
        [first.job_id, second.job_id]
    );
    assert_eq!(env.submit(env.resource_group_id, token).await?, first);

    let env = env.restart().await;
    let third = env
        .submit_attempt(env.resource_group_id, token, true)
        .await?;
    assert_eq!(third.state, JobState::Running);
    assert!(![first.job_id, second.job_id].contains(&third.job_id));
    assert_eq!(env.num_job_rows().await, 3);
    assert_eq!(
        env.submission_token_rows(token).await,
        [first.job_id, second.job_id, third.job_id]
    );
    assert_eq!(
        env.submit(env.resource_group_id, token).await?.job_id,
        first.job_id,
        "a repeat of the token should be answered with its first job after a restart"
    );
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_first_attempt_whose_resource_group_row_is_gone_publishes_its_job_and_shuts_down()
-> anyhow::Result<()> {
    let env = start(false).await;
    let resource_group_id = env
        .service
        .add_resource_group(ExternalResourceGroupCredentials::new(
            format!("first-attempt-test-{}", rand::random::<u64>()),
            b"test-password".to_vec(),
        ))
        .await?;
    sqlx::query("DELETE FROM `resource_groups` WHERE `id` = ?;")
        .bind(resource_group_id)
        .execute(&env.pool)
        .await?;
    let token = SubmissionToken::generate();
    let publication = observe_publication(&env);

    let result = env.submit_attempt(resource_group_id, token, true).await;
    assert_poisoned(&result);
    assert!(env.is_fatal());
    let job_id = hooked_job(&publication);
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
        .await;
    assert_eq!(env.num_job_rows().await, 0);
    assert_eq!(env.submission_token_rows(token).await, Vec::new());

    let env = env.restart().await;
    let repeat = env.submit(resource_group_id, token).await;
    assert!(
        matches!(
            repeat,
            Err(StorageServerError::Db(DbError::ResourceGroupNotFound(id)))
                if id == resource_group_id
        ),
        "a repeat after the restart should find no resource group, got {repeat:?}"
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_fenced_off_first_attempt_publishes_its_job_writes_nothing_and_shuts_down()
-> anyhow::Result<()> {
    let env = start(true).await;
    let proxy = env
        .db_proxy
        .as_ref()
        .context("the env should have a proxy")?;
    let newer = env.start_newer_process().await;
    let token = SubmissionToken::generate();
    let publication = observe_publication(&env);
    let start = proxy.next_command_sequence();

    let result = env.submit_attempt(env.resource_group_id, token, true).await;
    assert_poisoned(&result);
    assert!(env.is_fatal());
    let job_id = hooked_job(&publication);
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
        .await;
    let creation_commands: Vec<_> = proxy
        .connections()
        .into_iter()
        .flat_map(|connection| connection.commands)
        .filter(|command| {
            command.sequence >= start
                && command.is_round_trip()
                && command.kind != CommandKind::StmtPrepare
        })
        .collect();
    assert!(
        matches!(
            creation_commands.as_slice(),
            [insert, probe]
                if insert.kind == CommandKind::StmtExecute
                    && probe.kind == CommandKind::StmtExecute
                    && probe.is_answered()
        ),
        "the fenced-off creation should send its insert and the fence's probe only, got \
         {creation_commands:?}"
    );
    assert_eq!(env.num_job_rows().await, 0);
    assert_eq!(env.submission_token_rows(token).await, Vec::new());

    let submission = JobShape::ONE_TASK.child().job;
    let created = newer
        .get_service_state()
        .submit_job(
            env.resource_group_id,
            submission.compressed_serialized_task_graph,
            submission.compressed_serialized_job_inputs,
            token,
            false,
        )
        .await?;
    assert_eq!(created.state, JobState::Running);
    assert!(
        created.job_id.get() > job_id.get(),
        "the newer process should create the job above the fenced-off process's IDs"
    );
    assert_eq!(env.submission_token_rows(token).await, [created.job_id]);
    newer
        .stop()
        .await
        .context("the newer process should stop cleanly")?;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_broken_connection_at_a_creations_first_command_is_fatal_only_after_its_publication()
-> anyhow::Result<()> {
    for first_attempt in [true, false] {
        let env = start(true).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let token = SubmissionToken::generate();
        let publication = observe_publication(&env);
        let reservation_hook = env.observe(
            HookPoint::JobIdAllocatorBeforeReserve,
            HookFilter::default(),
        );
        if first_attempt {
            proxy.cut_connection_at_command(CommandKind::StmtExecute, CutPoint::BeforeForwarding);
        } else {
            proxy.cut_connection_at_query(ROUND_OPEN_PREFIX);
        }

        let result = env
            .submit_attempt(env.resource_group_id, token, first_attempt)
            .await;
        let what = format!("first attempt {first_attempt}");
        assert_eq!(
            reservation_hook.hits(),
            0,
            "{what}: no reservation should share the cut command"
        );
        let env = if first_attempt {
            assert_poisoned(&result);
            assert!(env.is_fatal(), "{what}");
            let job_id = hooked_job(&publication);
            env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
                .await;
            assert_eq!(env.num_job_rows().await, 0, "{what}");
            env.restart().await
        } else {
            assert!(
                matches!(result, Err(StorageServerError::Db(DbError::Sql(_)))),
                "{what}: the submission gave {result:?}"
            );
            assert!(!env.is_fatal(), "{what}");
            assert_eq!(publication.hits(), 0, "{what}");
            env.assert_lanes_empty().await;
            env
        };

        let created = env.submit(env.resource_group_id, token).await?;
        assert_eq!(created.state, JobState::Running, "{what}");
        assert_eq!(env.num_job_rows().await, 1, "{what}");
        assert_eq!(
            env.submission_token_rows(token).await,
            [created.job_id],
            "{what}"
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_first_attempt_whose_insert_answer_is_lost_is_recovered_once_and_answers_its_repeat()
-> anyhow::Result<()> {
    let env = start(true).await;
    let proxy = env
        .db_proxy
        .as_ref()
        .context("the env should have a proxy")?;
    let token = SubmissionToken::generate();
    let publication = observe_publication(&env);
    proxy.cut_connection_at_command(CommandKind::StmtExecute, CutPoint::AfterTheServersAnswer);

    let result = env.submit_attempt(env.resource_group_id, token, true).await;
    assert_poisoned(&result);
    assert!(env.is_fatal());
    let job_id = hooked_job(&publication);
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
        .await;
    assert_eq!(env.row_state(job_id).await, JobState::Running);
    assert_eq!(env.submission_token_rows(token).await, [job_id]);

    let env = env.restart().await;
    env.assert_job_state(job_id, JobState::Running).await;
    assert_eq!(
        env.submit(env.resource_group_id, token).await?,
        SubmittedJob {
            job_id,
            state: JobState::Running
        }
    );
    assert_eq!(env.num_job_rows().await, 1);
    assert_eq!(env.submission_token_rows(token).await, [job_id]);
    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
        .await;
    assert_eq!(
        env.run_task(job_id, 0, &value(0x10, 0)).await,
        JobState::Succeeded
    );
    env.audit().await;
    env.finish().await;
    Ok(())
}

/// Starts an environment with early publication, whose runtime reaches the database through a proxy
/// if `routes_db_through_proxy`.
///
/// # Returns
///
/// The started environment.
async fn start(routes_db_through_proxy: bool) -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig {
            early_publication: true,
        },
        routes_db_through_proxy,
        ..TestRuntimeConfig::default()
    })
    .await
}

/// Observes every hit of [`HookPoint::CommitterCreateRootAfterEarlyPublication`] in `env`.
///
/// # Returns
///
/// The armed hook.
fn observe_publication(env: &TestEnv) -> ArmedHook {
    env.observe(
        HookPoint::CommitterCreateRootAfterEarlyPublication,
        HookFilter::default(),
    )
}

/// # Returns
///
/// The job that `hook`'s last hit is about.
///
/// # Panics
///
/// Panics if `hook` has no hit about a job.
fn hooked_job(hook: &ArmedHook) -> JobId {
    hook.last_context()
        .and_then(|context| context.job_ids.first().copied())
        .expect("the hook should have a hit about the submitted job")
}

/// Asserts that `result`, a submission's result, is the failure of its job's creation round.
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_poisoned(result: &Result<SubmittedJob, StorageServerError>) {
    assert!(
        matches!(
            result,
            Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::TreePoisoned
            )))
        ),
        "a submission whose creation round failed gave {result:?}"
    );
}
