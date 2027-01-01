//! How a job submission creates its job, once per submission token, across pauses, crashes and
//! restarts, on `MariaDB`.

use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::InternalError;
use spider_storage::cache::job::SharedJobControlBlock;
use spider_storage::db::DbError;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::StorageServerError;
use spider_storage::state::SubmittedJob;
use spider_storage::test_hooks::ArmedHook;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;

use crate::db_proxy::CommandKind;
use crate::db_proxy::CutPoint;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::value;

/// How long a test lets a submission run that it expects to stay unanswered.
const UNANSWERED_WAIT: Duration = Duration::from_millis(200);

/// Each combination of early publication and a first attempt, in that order.
const ATTEMPTS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// Each combination of early publication and a first attempt whose creation opens a transaction, in
/// that order: all but a first attempt with early publication.
const OPENED_ATTEMPTS: [(bool, bool); 3] = [(false, false), (false, true), (true, false)];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submitted_job_is_absent_to_client_rpcs_until_its_creation_round_commits_it()
-> anyhow::Result<()> {
    for (early_publication, first_attempt) in ATTEMPTS {
        let env = start(early_publication).await;
        let is_single_statement = early_publication && first_attempt;
        let creation_pause = env.pause(
            if is_single_statement {
                HookPoint::CommitterCreateRootAfterEarlyPublication
            } else {
                HookPoint::CommitterCreateRootBeforeInsert
            },
            HookFilter::default(),
        );
        let after_insert = env.pause(
            HookPoint::CommitterCreateRootAfterInsert,
            HookFilter::default(),
        );

        let submission = tokio::spawn(env.submit_attempt(
            env.resource_group_id,
            SubmissionToken::generate(),
            first_attempt,
        ));
        reached(&creation_pause, 1).await;
        let job_id = hooked_job(&creation_pause);
        let what = format!(
            "early publication {early_publication}, first attempt {first_attempt}, before the \
             creation's commit"
        );
        if !is_single_statement {
            assert!(
                !env.has_row(job_id).await,
                "{what}: the job should have no row"
            );
        }
        env.assert_absent_to_client_rpcs(&[job_id], &what).await;
        let task_success = if early_publication {
            env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
                .await;
            let task_instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
            Some(tokio::spawn(env.task_success(
                job_id,
                0,
                task_instance_id,
                &value(0x10, 0),
                Vec::new(),
            )))
        } else {
            env.assert_lanes_empty().await;
            None
        };
        creation_pause.release();

        reached(&after_insert, 1).await;
        let what = format!(
            "early publication {early_publication}, first attempt {first_attempt}, after the \
             commit"
        );
        assert_eq!(env.row_state(job_id).await, JobState::Running, "{what}");
        env.assert_absent_to_client_rpcs(&[job_id], &what).await;
        if !early_publication {
            env.assert_lanes_empty().await;
        }
        assert!(
            !submission.is_finished(),
            "{what}: the submission should wait"
        );
        after_insert.release();

        assert_eq!(
            join(submission).await?,
            SubmittedJob {
                job_id,
                state: JobState::Running
            }
        );
        let task_result = if let Some(task_success) = task_success {
            join(task_success).await?
        } else {
            env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
                .await;
            env.run_task(job_id, 0, &value(0x10, 0)).await
        };
        assert_eq!(task_result, JobState::Succeeded);
        env.assert_job_state(job_id, JobState::Succeeded).await;
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn repeated_submissions_of_a_token_create_one_job_and_answer_its_current_state()
-> anyhow::Result<()> {
    let env = start(true).await;
    let token = SubmissionToken::generate();
    let other_resource_group_id = env
        .service
        .add_resource_group(ExternalResourceGroupCredentials::new(
            format!("submission-test-{}", rand::random::<u64>()),
            b"test-password".to_vec(),
        ))
        .await?;
    let before_insert = env.pause(
        HookPoint::CommitterCreateRootBeforeInsert,
        HookFilter::default(),
    );

    let first = tokio::spawn(env.submit(env.resource_group_id, token));
    reached(&before_insert, 1).await;
    let waiting = tokio::spawn(env.submit(env.resource_group_id, token));
    tokio::time::sleep(UNANSWERED_WAIT).await;
    assert!(
        !waiting.is_finished(),
        "a repeat during the creation should wait for it"
    );
    before_insert.release();
    let created = join(first).await?;
    let job_id = created.job_id;
    assert_eq!(created.state, JobState::Running);
    assert_eq!(join(waiting).await?, created);
    assert_eq!(env.submit(env.resource_group_id, token).await?, created);
    let other_group_result = env.submit(other_resource_group_id, token).await;
    assert!(
        matches!(other_group_result, Err(StorageServerError::BadRequest(_))),
        "a repeat in another resource group gave {other_group_result:?}"
    );

    env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
        .await;
    assert_eq!(
        env.run_task(job_id, 0, &value(0x10, 0)).await,
        JobState::Succeeded
    );
    let succeeded = SubmittedJob {
        job_id,
        state: JobState::Succeeded,
    };
    assert_eq!(env.submit(env.resource_group_id, token).await?, succeeded);
    let env = env.restart().await;
    assert_eq!(
        env.submit(env.resource_group_id, token).await?,
        succeeded,
        "a repeat after a restart, whose job is no longer cached, should read the job's row"
    );
    assert_eq!(env.num_job_rows().await, 1);
    assert_eq!(env.submission_token_rows(token).await, [job_id]);
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submission_in_an_unknown_resource_group_creates_nothing() -> anyhow::Result<()> {
    let env = start(true).await;
    let unknown_resource_group_id = ResourceGroupId::from(env.resource_group_id.get() + 1);

    let result = env
        .submit(unknown_resource_group_id, SubmissionToken::generate())
        .await;
    assert!(
        matches!(
            result,
            Err(StorageServerError::Db(DbError::ResourceGroupNotFound(id)))
                if id == unknown_resource_group_id
        ),
        "a submission in an unknown resource group gave {result:?}"
    );
    assert_eq!(env.num_job_rows().await, 0);
    env.assert_lanes_empty().await;
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_after_a_creation_commits_recovers_the_job_for_a_repeat_of_its_token()
-> anyhow::Result<()> {
    for first_attempt in [false, true] {
        let env = start(true).await;
        let token = SubmissionToken::generate();
        let crash = crash_at(&env, HookPoint::CommitterCreateRootAfterInsert);

        let result = env
            .submit_attempt(env.resource_group_id, token, first_attempt)
            .await;
        assert_poisoned(&result);
        assert!(env.is_fatal());
        let job_id = hooked_job(&crash);

        let env = env.restart().await;
        assert_eq!(
            env.submit(env.resource_group_id, token).await?,
            SubmittedJob {
                job_id,
                state: JobState::Running
            },
            "first attempt {first_attempt}"
        );
        env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
            .await;
        assert_eq!(
            env.run_task(job_id, 0, &value(0x10, 0)).await,
            JobState::Succeeded
        );
        assert_eq!(env.num_job_rows().await, 1);
        assert_eq!(env.submission_token_rows(token).await, [job_id]);
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_before_a_creation_commits_leaves_no_row_and_a_repeat_creates_the_job_once()
-> anyhow::Result<()> {
    for (first_attempt, crash_point) in [
        (false, HookPoint::CommitterCreateRootBeforeInsert),
        (true, HookPoint::CommitterCreateRootAfterEarlyPublication),
    ] {
        crash_before_a_creation_commits(first_attempt, crash_point).await?;
    }
    Ok(())
}

/// Crashes a submission at `crash_point`, a point of its creation round before its commit, then
/// checks that its job has no row after a restart and that a repeat creates the job once. The
/// submission is a first attempt if `first_attempt`, whose insert the database never receives: the
/// crash may come before the insert is sent, and the connection that sends it is cut before the
/// insert reaches the database.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`TestEnv::submit`]'s errors.
async fn crash_before_a_creation_commits(
    first_attempt: bool,
    crash_point: HookPoint,
) -> anyhow::Result<()> {
    let env = TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig {
            early_publication: true,
        },
        routes_db_through_proxy: first_attempt,
        ..TestRuntimeConfig::default()
    })
    .await;
    let token = SubmissionToken::generate();
    let crash = crash_at(&env, crash_point);
    let before_insert = env.observe(
        HookPoint::CommitterCreateRootBeforeInsert,
        HookFilter::default(),
    );
    let start = env.db_proxy.as_ref().map(|proxy| {
        let start = proxy.next_command_sequence();
        proxy.cut_connection_at_command(CommandKind::StmtExecute, CutPoint::BeforeForwarding);
        start
    });

    let result = env
        .submit_attempt(env.resource_group_id, token, first_attempt)
        .await;
    if let (Some(proxy), Some(start)) = (env.db_proxy.as_ref(), start) {
        let executions: Vec<_> = proxy
            .connections()
            .into_iter()
            .flat_map(|connection| connection.commands)
            .filter(|command| command.sequence >= start && command.kind == CommandKind::StmtExecute)
            .collect();
        assert!(
            matches!(executions.as_slice(), [] | [_])
                && executions.iter().all(|insert| !insert.is_answered()),
            "the first attempt's insert should be cut before the database receives it, or never \
             sent, got {executions:?}"
        );
        assert_eq!(before_insert.hits(), 0);
        proxy.disarm_cuts();
    }
    assert_poisoned(&result);
    assert!(env.is_fatal());
    let provisional_job_id = hooked_job(&crash);
    env.drain_lane(
        Lane::Task,
        &JobShape::ONE_TASK.ready_tasks(provisional_job_id),
    )
    .await;
    let old_session_id = env.service.session_id();

    let env = env.restart().await;
    assert!(
        !env.has_row(provisional_job_id).await,
        "a job published before a crash before its insert should have no row"
    );
    assert_eq!(env.submission_token_rows(token).await, Vec::new());
    for (session_id, what) in [
        (old_session_id, "an old-session registration"),
        (env.service.session_id(), "a new-session registration"),
    ] {
        let registration = env
            .service
            .create_task_instance(
                session_id,
                provisional_job_id,
                TaskId::Index(0),
                env.execution_manager_id,
            )
            .await;
        let is_expected = if session_id == old_session_id {
            matches!(registration, Err(StorageServerError::StaleSession(_)))
        } else {
            matches!(
                registration,
                Err(StorageServerError::JobNotFound(id)) if id == provisional_job_id
            )
        };
        assert!(
            is_expected,
            "{what} of the provisional job's task gave {registration:?}"
        );
    }

    let created = env.submit(env.resource_group_id, token).await?;
    assert_eq!(created.state, JobState::Running);
    assert!(
        created.job_id.get() > provisional_job_id.get(),
        "the job created after the restart should have an ID above the provisional one"
    );
    assert_eq!(env.num_job_rows().await, 1);
    assert_eq!(env.submission_token_rows(token).await, [created.job_id]);
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_graceful_stop_during_a_creation_round_commits_and_answers_the_submission()
-> anyhow::Result<()> {
    let env = start(false).await;
    let token = SubmissionToken::generate();
    let before_insert = env.pause(
        HookPoint::CommitterCreateRootBeforeInsert,
        HookFilter::default(),
    );

    let submission = tokio::spawn(env.submit(env.resource_group_id, token));
    reached(&before_insert, 1).await;
    let job_id = hooked_job(&before_insert);
    env.runtime.get_shutdown_handle().shut_down_gracefully();
    assert_eq!(
        join(submission).await?,
        SubmittedJob {
            job_id,
            state: JobState::Running
        }
    );
    let stopped = env.stop().await;

    let env = stopped.start(TestHooks::default()).await;
    env.assert_job_state(job_id, JobState::Running).await;
    assert_eq!(env.submission_token_rows(token).await, [job_id]);
    assert_eq!(
        env.submit(env.resource_group_id, token).await?,
        SubmittedJob {
            job_id,
            state: JobState::Running
        }
    );
    env.audit().await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_submission_to_a_fenced_off_process_fails_fenced_and_creates_nothing()
-> anyhow::Result<()> {
    for (early_publication, first_attempt) in [(false, false), (false, true), (true, false)] {
        let env = start(early_publication).await;
        let newer = env.start_newer_process().await;
        let token = SubmissionToken::generate();

        let result = env
            .submit_attempt(env.resource_group_id, token, first_attempt)
            .await;
        let what = format!("early publication {early_publication}, first attempt {first_attempt}");
        assert!(
            matches!(result, Err(StorageServerError::Db(DbError::Fenced { .. }))),
            "{what}: a submission to a fenced-off process gave {result:?}"
        );
        assert_eq!(
            env.service
                .cached_jobs()
                .await
                .iter()
                .map(SharedJobControlBlock::id)
                .collect::<Vec<_>>(),
            Vec::new(),
            "{what}: nothing should be cached"
        );
        env.assert_lanes_empty().await;
        assert_eq!(env.num_job_rows().await, 0, "{what}");
        assert_eq!(env.submission_token_rows(token).await, Vec::new(), "{what}");
        newer
            .stop()
            .await
            .context("the newer process should stop cleanly")?;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_newer_process_kills_the_creation_of_a_submission_paused_before_its_insert()
-> anyhow::Result<()> {
    for (early_publication, first_attempt) in OPENED_ATTEMPTS {
        let env = start(early_publication).await;
        let token = SubmissionToken::generate();
        let before_insert = env.pause(
            HookPoint::CommitterCreateRootBeforeInsert,
            HookFilter::default(),
        );
        let submission =
            tokio::spawn(env.submit_attempt(env.resource_group_id, token, first_attempt));
        reached(&before_insert, 1).await;
        let job_id = hooked_job(&before_insert);

        let newer = env.start_newer_process().await;
        before_insert.release();
        assert_poisoned(&join(submission).await);
        let what = format!("early publication {early_publication}, first attempt {first_attempt}");
        assert!(
            env.is_fatal(),
            "{what}: the fenced-off process should shut down"
        );
        assert!(
            !env.has_row(job_id).await,
            "{what}: the killed creation should leave no row"
        );
        assert_eq!(env.submission_token_rows(token).await, Vec::new(), "{what}");
        let newer_service = newer.get_service_state();
        let newer_state = newer_service.get_job_state(job_id).await;
        assert!(
            matches!(
                newer_state,
                Err(StorageServerError::Db(DbError::JobNotFound(not_found_id)))
                    if not_found_id == job_id
            ),
            "{what}: the newer process should not know the killed creation's job, got \
             {newer_state:?}"
        );
        let submission = JobShape::ONE_TASK.child().job;
        let retried = newer_service
            .submit_job(
                env.resource_group_id,
                submission.compressed_serialized_task_graph,
                submission.compressed_serialized_job_inputs,
                token,
                false,
            )
            .await?;
        assert_eq!(retried.state, JobState::Running, "{what}");
        assert_eq!(
            env.submission_token_rows(token).await,
            [retried.job_id],
            "{what}: a retry against the newer process should create the job once"
        );
        drop(newer_service);
        newer
            .stop()
            .await
            .context("the newer process should stop cleanly")?;
        env.finish().await;
    }
    Ok(())
}

/// Starts an environment with `early_publication` as its job creation configuration.
///
/// # Returns
///
/// The started environment.
async fn start(early_publication: bool) -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig { early_publication },
        ..TestRuntimeConfig::default()
    })
    .await
}

/// Arms a hook in `env` that panics the first hit of `point`.
///
/// # Returns
///
/// The armed hook.
fn crash_at(env: &TestEnv, point: HookPoint) -> ArmedHook {
    env.hooks.arm(
        point,
        HookFilter::default(),
        HookAction::Panic,
        HookCount::Once,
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
        "a submission whose creation round crashed gave {result:?}"
    );
}
