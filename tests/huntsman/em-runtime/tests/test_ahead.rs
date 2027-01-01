//! Integration tests for tasks that an execution manager fetches while its executor is busy.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use spider_core::task::TaskClass;
use spider_core::task::TdlContext;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskAssignmentId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::scheduler::TaskAssignment;
use spider_execution_manager::client::SchedulerError;
use spider_execution_manager::client::SchedulerResponse;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_execution_manager::runtime::RuntimeError;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::HeldCall;
use test_utils::MockLiveness;
use test_utils::MockScheduler;
use test_utils::MockStorage;
use test_utils::PACKAGE_NAME;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::task::JoinHandle;
use tokio::time::Instant;

const SESSION_ID: SessionId = 5;

/// An execution manager waits for a fifth of this in the first task of a job.
const MAX_WAIT: Duration = Duration::from_millis(500);

const TIMEOUT: Duration = Duration::from_secs(10);

struct Env {
    scheduler: MockScheduler,
    storage: MockStorage,
    shutdown_handle: ShutdownHandle,
    join_handle: JoinHandle<Result<(), RuntimeError>>,
}

impl Env {
    /// Starts an execution manager whose first task sleeps for `first_ms`. The tasks that it gets
    /// ahead sleep for 1 ms.
    async fn start(
        next_task_max_wait: Duration,
        first_ms: i64,
        hard_timeout_ms: u64,
        holds: Vec<Result<(), StorageResponseError>>,
        job_id: JobId,
    ) -> anyhow::Result<Self> {
        let scheduler = MockScheduler::new();
        let storage = MockStorage::new();
        scheduler.push(Ok(assign(job_id)));
        storage.push_register_response(Ok(sleep_for(first_ms, hard_timeout_ms)));
        if !holds.is_empty() {
            scheduler.push_ahead(assign(job_id));
        }
        for hold in holds {
            storage.push_hold_response(hold.map(|()| sleep_for(1, 5_000)));
        }
        let (runtime, shutdown_handle) = Runtime::create(
            scheduler.clone(),
            storage.clone(),
            Arc::new(MockLiveness::with_initial_session(SESSION_ID)),
            RuntimeConfig {
                heartbeat_interval: Duration::from_secs(1),
                scheduler_heartbeat_interval: Duration::from_secs(1),
                scheduler_poll_wait_ms: 1_000,
                next_task_max_wait,
                executor_binary_path: task_executor_bin(),
                package_dir: tdl_package_dir(),
                max_log_line_bytes: NonZeroUsize::MIN.saturating_add(64 * 1024),
                inherited_env: Vec::new(),
                resource_group_credentials: None,
            },
        )
        .await?;
        Ok(Self {
            scheduler,
            storage,
            shutdown_handle,
            join_handle: tokio::spawn(runtime.run()),
        })
    }

    async fn held_call(&self) -> HeldCall {
        let mut held = None;
        wait_until("a task is held", || {
            held = self.storage.pop_held_call();
            held.is_some()
        })
        .await;
        held.expect("a task should be held")
    }

    /// Waits until the execution manager has asked for a task `num_calls` times because it was idle.
    async fn wait_for_idle_calls(&self, num_calls: u64) {
        wait_until("the scheduler is asked", || {
            self.scheduler.call_count() == num_calls
        })
        .await;
    }

    async fn stop(self) -> anyhow::Result<()> {
        self.shutdown_handle.shut_down_gracefully();
        self.join_handle.await??;
        assert_eq!(self.scheduler.outstanding(), &[]);
        assert!(!self.shutdown_handle.is_fatal());
        Ok(())
    }
}

fn assign(job_id: JobId) -> SchedulerResponse {
    SchedulerResponse {
        task_assignment: TaskAssignment {
            id: TaskAssignmentId::random(),
            resource_group_id: ResourceGroupId::random(),
            job_id,
            task_id: TaskId::Index(0),
            session_id: SESSION_ID,
            class: TaskClass::Regular,
        },
        scheduler_id: SchedulerId::random(),
    }
}

fn sleep_for(millis: i64, hard_timeout_ms: u64) -> ExecutionContext {
    let mut serializer = TaskInputsSerializer::new();
    for input in single_input(&millis) {
        serializer
            .append(input)
            .expect("input serialization should succeed");
    }
    ExecutionContext {
        task_instance_id: 1,
        tdl_context: TdlContext {
            package: PACKAGE_NAME.to_owned(),
            task_func: "sleep_for".to_owned(),
        },
        timeout_policy: TimeoutPolicy {
            soft_timeout_ms: 1_000,
            hard_timeout_ms,
        },
        serialized_task_io: serializer.release(),
        num_aggregators: 0,
    }
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !condition() {
        assert!(Instant::now() < deadline, "timeout before {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_starts_when_the_executor_is_free() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 40, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.start.await?;
    assert!(held.held_at.elapsed() >= Duration::from_millis(20));
    env.wait_for_idle_calls(2).await;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    assert_eq!(env.storage.register_calls().len(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_that_waits_too_long_is_given_back() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 600, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    assert_eq!(held.max_wait, MAX_WAIT / 5);
    assert!(held.start.await.is_err(), "the task should be given back");
    let waited = held.held_at.elapsed();
    assert!(
        waited >= held.max_wait && waited < held.max_wait + Duration::from_millis(100),
        "the task waited for {waited:?}"
    );
    assert!(env.storage.success_reports().is_empty());
    env.wait_for_idle_calls(2).await;
    wait_until("the long task is reported", || {
        env.storage.success_reports().len() == 1
    })
    .await;
    assert_eq!(env.scheduler.ahead_call_count(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_revoked_task_never_starts() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 60, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.revoker.revoke();
    assert!(held.start.await.is_err(), "the task should not start");
    env.wait_for_idle_calls(2).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(env.storage.success_reports().len(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_starts_after_its_predecessor_was_killed() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 60_000, 50, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.start.await?;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 1 && env.storage.failure_reports().len() == 1
    })
    .await;
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_hold_without_an_answer_is_repeated() -> anyhow::Result<()> {
    let lost = || Err(StorageResponseError::Transport("lost".to_owned()));
    let holds = vec![lost(), lost(), Ok(())];
    let env = Env::start(MAX_WAIT, 1, 5_000, holds, JobId::random()).await?;
    env.held_call().await.start.await?;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_refused_hold_drops_the_assignment() -> anyhow::Result<()> {
    for refusal in [
        StorageResponseError::CacheStale("ended".to_owned()),
        StorageResponseError::StaleSession("6".to_owned()),
    ] {
        let env = Env::start(MAX_WAIT, 20, 5_000, vec![Err(refusal)], JobId::random()).await?;
        env.wait_for_idle_calls(2).await;
        assert_eq!(env.storage.register_calls().len(), 1);
        env.stop().await?;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_shutdown_gives_a_held_task_back() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 50, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    env.stop().await?;
    assert!(held.start.await.is_err(), "the task should be given back");
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn nothing_is_fetched_ahead_in_jobs_of_long_tasks_or_if_it_is_off() -> anyhow::Result<()> {
    for (max_wait, num_ahead_calls) in [(Duration::from_millis(50), 1), (Duration::ZERO, 0)] {
        let job_id = JobId::random();
        let env = Env::start(max_wait, 80, 5_000, Vec::new(), job_id).await?;
        env.scheduler.push(Ok(assign(job_id)));
        env.storage.push_register_response(Ok(sleep_for(80, 5_000)));
        env.wait_for_idle_calls(3).await;
        assert_eq!(env.scheduler.ahead_call_count(), num_ahead_calls);
        env.stop().await?;
    }
    Ok(())
}

/// The execution manager can't know whether a lost answer had a task. So it tells the scheduler
/// which requests have ended, and which assignments it got.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn lost_answers_of_the_scheduler_are_told_to_it() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let lost = || SchedulerError::Transport("connection reset".to_owned());
    let env = Env::start(MAX_WAIT, 2_500, 10_000, Vec::new(), job_id).await?;
    env.scheduler.push_ahead_error(lost());

    // The task takes long, so only a heartbeat can tell it.
    let start = Instant::now();
    wait_until("a heartbeat tells of both requests", || {
        env.scheduler.progress().num_ended_requests == 2
    })
    .await;
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(env.scheduler.outstanding(), &[]);
    assert_eq!(env.scheduler.call_count(), 1);

    env.scheduler.push(Err(lost()));
    env.wait_for_idle_calls(3).await;
    assert_eq!(env.scheduler.progress().num_ended_requests, 3);
    env.stop().await
}

/// A request hasn't ended before its task is registered, however long that takes.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_that_is_being_registered_is_not_reported_as_lost() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 1, 5_000, Vec::new(), JobId::random()).await?;
    env.wait_for_idle_calls(2).await;
    let num_ended_requests = env.scheduler.progress().num_ended_requests;
    env.storage.block_register();
    env.scheduler.push(Ok(assign(JobId::random())));
    let num_heartbeats = env.scheduler.heartbeat_count();
    wait_until("two heartbeats", || {
        env.scheduler.heartbeat_count() >= num_heartbeats + 2
    })
    .await;
    assert_eq!(
        env.scheduler.progress().num_ended_requests,
        num_ended_requests
    );
    assert_eq!(env.scheduler.outstanding().len(), 1);
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_silent_scheduler_does_not_keep_an_execution_manager() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 1, 5_000, Vec::new(), JobId::random()).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.fall_silent();
    let (num_heartbeats, num_ahead_calls) = (
        env.scheduler.heartbeat_count(),
        env.scheduler.ahead_call_count(),
    );
    env.scheduler.push(Ok(assign(JobId::random())));
    env.storage.push_register_response(Ok(sleep_for(1, 5_000)));
    wait_until("a heartbeat and a request without an answer", || {
        env.scheduler.heartbeat_count() > num_heartbeats
            && env.scheduler.ahead_call_count() > num_ahead_calls
    })
    .await;
    env.shutdown_handle.shut_down_gracefully();
    tokio::time::timeout(TIMEOUT, env.join_handle).await???;
    Ok(())
}

/// If the scheduler believed that the task is taken, nobody would give it to another execution
/// manager.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_ahead_is_taken_only_once_storage_holds_it() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start(MAX_WAIT, 1_500, 5_000, Vec::new(), job_id).await?;
    env.storage.block_hold();
    env.scheduler.push_ahead(assign(job_id));
    wait_until("storage is asked", || env.storage.num_blocked_holds() == 1).await;
    let num_heartbeats = env.scheduler.heartbeat_count();
    wait_until("a heartbeat", || {
        env.scheduler.heartbeat_count() > num_heartbeats
    })
    .await;
    assert_eq!(env.scheduler.progress().num_ended_requests, 1);
    assert_eq!(env.scheduler.outstanding().len(), 1);
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    assert_eq!(env.scheduler.outstanding().len(), 1);
    Ok(())
}
