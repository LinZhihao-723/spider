//! Integration tests for [`spider_execution_manager::runtime::Runtime`].
//!
//! Each test wires up the runtime with the in-process mocks from `em_runtime_tests` plus a real
//! `spider-task-executor` binary spawned by the runtime's owned process pool. The binary path and
//! the TDL package staging directory are read from the same env vars the rest of the huntsman
//! integration suite uses (`SPIDER_TASK_EXECUTOR_BIN`, `SPIDER_TDL_PACKAGE_DIR`).
//!
//! The tests with several executors use `signal_and_wait` tasks, which block on files, to control
//! when tasks run and overlap.
//!
//! All tests are `#[ignore]` so the workspace's plain `cargo test` doesn't run them.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use spider_core::task::AggregatorId;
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
use spider_core::types::io::TaskInput;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::TaskAssignment;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_execution_manager::client::LivenessResponseError;
use spider_execution_manager::client::RegistrationResponse;
use spider_execution_manager::client::SchedulerError;
use spider_execution_manager::client::SchedulerResponse;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_execution_manager::runtime::RuntimeError;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::MockLiveness;
use test_utils::MockScheduler;
use test_utils::MockStorage;
use test_utils::PACKAGE_NAME;
use test_utils::SignalDir;
use test_utils::decode_single_output;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::task::JoinHandle;

const HEARTBEAT_INTERVAL: Duration = Duration::from_millis(100);
const SLOW_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const BOUNDED_WAIT: Duration = Duration::from_secs(2);
const TIGHT_WAIT: Duration = Duration::from_millis(500);
const SCHEDULER_POLL_WAIT_MS: u64 = 2_000;

/// Maximum length, in bytes, of a captured executor log line.
const MAX_LOG_LINE_BYTES: usize = 64 * 1024;

/// A running [`Runtime`] with several executors, and the mocks it is connected to.
struct RunningRuntime {
    scheduler: MockScheduler,
    storage: MockStorage,
    liveness: MockLiveness,
    shutdown_handle: ShutdownHandle,
    join_handle: JoinHandle<Result<(), RuntimeError>>,
}

impl RunningRuntime {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A running runtime with `num_executors` executors on success. Storage is in session
    /// `session_id`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Runtime::create`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if `num_executors` is zero.
    async fn start(
        num_executors: usize,
        session_id: SessionId,
        heartbeat_interval: Duration,
    ) -> anyhow::Result<Self> {
        let scheduler = MockScheduler::new();
        let storage = MockStorage::new();
        let liveness = MockLiveness::with_initial_session(session_id);
        let config = RuntimeConfig {
            num_executors: NonZeroUsize::new(num_executors).expect("non-zero executor count"),
            ..runtime_config(heartbeat_interval)
        };
        let (runtime, shutdown_handle) = Runtime::create(
            scheduler.clone(),
            storage.clone(),
            Arc::new(liveness.clone()),
            config,
        )
        .await?;
        Ok(Self {
            scheduler,
            storage,
            liveness,
            shutdown_handle,
            join_handle: tokio::spawn(runtime.run()),
        })
    }

    /// Queues an assignment of the storage's session, whose registration returns `context` with
    /// `task_instance_id`.
    ///
    /// # Returns
    ///
    /// The queued assignment.
    fn push_task(
        &self,
        session_id: SessionId,
        task_instance_id: u64,
        mut context: ExecutionContext,
    ) -> SchedulerResponse {
        context.task_instance_id = task_instance_id;
        self.storage.push_register_response(Ok(context));
        let response = assignment_with_session(session_id);
        self.scheduler.push(Ok(response));
        response
    }

    /// Queues one task per name in `names`, waits until all of them run, and leaves them blocked
    /// until `release` is raised. The task instance IDs count up from `1`.
    ///
    /// # Returns
    ///
    /// The queued assignments.
    ///
    /// # Panics
    ///
    /// Panics if a task doesn't start within [`BOUNDED_WAIT`].
    async fn run_blocked_tasks(
        &self,
        session_id: SessionId,
        signals: &SignalDir,
        names: &[&str],
        release: &str,
    ) -> Vec<SchedulerResponse> {
        let mut responses = Vec::new();
        for (task_instance_id, name) in (1..).zip(names) {
            responses.push(self.push_task(
                session_id,
                task_instance_id,
                execution_context("signal_and_wait", signals.task_inputs(name, &[release])),
            ));
        }
        for name in names {
            assert!(
                signals.wait_for(name, BOUNDED_WAIT).await,
                "task {name} did not start"
            );
        }
        responses
    }

    /// # Returns
    ///
    /// The ID of the executor process that ran each successful `signal_and_wait` task.
    fn successful_process_ids(&self) -> Vec<u32> {
        self.storage
            .success_reports()
            .iter()
            .map(|report| {
                decode_single_output(
                    report
                        .serialized_outputs
                        .as_ref()
                        .expect("success report should carry outputs"),
                )
            })
            .collect()
    }

    /// Asserts that the runtime acknowledged each assignment in `responses` exactly once, and no
    /// other assignment.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    fn assert_acknowledged_exactly_once(&self, responses: &[SchedulerResponse]) {
        let acknowledgements = self.scheduler.acknowledgements();
        assert_eq!(acknowledgements.len(), responses.len());
        assert_eq!(
            acknowledgements.into_iter().collect::<HashSet<_>>(),
            responses.iter().map(assignment_record).collect()
        );
    }

    /// Asserts that the runtime, while it still runs the tasks assigned by `responses`, has left
    /// the scheduler, acknowledged exactly these assignments, and keeps sending heartbeats to the
    /// storage.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails or doesn't hold within [`BOUNDED_WAIT`].
    async fn assert_draining(&self, responses: &[SchedulerResponse]) {
        const NUM_HEARTBEATS: u64 = 3;

        assert!(
            wait_until(|| !self.scheduler.is_em_registered(), BOUNDED_WAIT).await,
            "the runtime did not leave the scheduler"
        );
        self.assert_acknowledged_exactly_once(responses);
        assert!(
            self.liveness
                .wait_for_heartbeats(
                    self.liveness.heartbeat_count() + NUM_HEARTBEATS,
                    BOUNDED_WAIT
                )
                .await,
            "the storage heartbeats stopped"
        );
        assert!(!self.scheduler.is_em_registered());
        assert!(!self.join_handle.is_finished());
    }

    /// Waits for [`Runtime::run`] to return, bounded by [`BOUNDED_WAIT`].
    ///
    /// # Returns
    ///
    /// The result of [`Runtime::run`].
    ///
    /// # Panics
    ///
    /// Panics if [`Runtime::run`] panicked or doesn't return in time.
    async fn join(&mut self) -> Result<(), RuntimeError> {
        tokio::time::timeout(BOUNDED_WAIT, &mut self.join_handle)
            .await
            .expect("run should return within bounded time")
            .expect("run task should not panic")
    }
}

/// Builds a [`SchedulerResponse`] tagged with `session_id` and fresh ids for the rest.
///
/// # Returns
///
/// A scheduler assignment carrying freshly generated `job_id`, `task_id`, and `resource_group_id`
/// alongside the requested `session_id`.
fn assignment_with_session(session_id: u64) -> SchedulerResponse {
    SchedulerResponse {
        task_assignment: TaskAssignment {
            id: TaskAssignmentId::random(),
            resource_group_id: ResourceGroupId::random(),
            job_id: JobId::random(),
            task_id: TaskId::Index(0),
            session_id,
            class: TaskClass::Regular,
        },
        scheduler_id: SchedulerId::random(),
    }
}

/// Builds an [`ExecutionContext`] pointing at `task_func` in the integration package with the given
/// inputs. Uses a generous hard timeout so well-behaved tasks always finish before the process pool
/// kills them.
///
/// # Returns
///
/// A populated [`ExecutionContext`] suitable for handing to the runtime via
/// [`MockStorage::push_register_response`].
fn execution_context(task_func: &str, inputs: Vec<TaskInput>) -> ExecutionContext {
    let mut serializer = TaskInputsSerializer::new();
    for input in inputs {
        serializer
            .append(input)
            .expect("input serialization should succeed");
    }

    ExecutionContext {
        task_instance_id: 1,
        tdl_context: TdlContext {
            package: PACKAGE_NAME.to_owned(),
            task_func: task_func.to_owned(),
        },
        timeout_policy: TimeoutPolicy {
            soft_timeout_ms: 1_000,
            hard_timeout_ms: 5_000,
        },
        serialized_task_io: serializer.release(),
        num_aggregators: 0,
    }
}

/// Polls `predicate` every 5 ms until it returns `true` or `timeout` elapses.
///
/// # Returns
///
/// Whether `predicate` returned `true` before the deadline.
async fn wait_until(predicate: impl Fn() -> bool, timeout: Duration) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    while !predicate() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    true
}

/// Builds a fresh [`RuntimeConfig`] pointing at the real executor binary with the requested
/// `heartbeat_interval`.
///
/// # Returns
///
/// A [`RuntimeConfig`] ready to hand to [`Runtime::create`].
///
/// # Panics
///
/// Panics if [`MAX_LOG_LINE_BYTES`] is zero.
fn runtime_config(heartbeat_interval: Duration) -> RuntimeConfig {
    RuntimeConfig {
        heartbeat_interval,
        scheduler_heartbeat_interval: heartbeat_interval,
        scheduler_poll_wait_ms: SCHEDULER_POLL_WAIT_MS,
        next_task_max_wait: Duration::ZERO,
        num_executors: NonZeroUsize::MIN,
        executor_binary_path: task_executor_bin(),
        package_dir: tdl_package_dir(),
        max_log_line_bytes: NonZeroUsize::new(MAX_LOG_LINE_BYTES).expect("non-zero line cap"),
        inherited_env: Vec::new(),
        resource_group_credentials: None,
    }
}

/// # Returns
///
/// The record that acknowledges `response`'s assignment.
fn assignment_record(response: &SchedulerResponse) -> TaskAssignmentRecord {
    TaskAssignmentRecord::new(response.task_assignment.id, response.scheduler_id)
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn create_registers_and_starts_heartbeats() -> anyhow::Result<()> {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();

    let (_runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness.clone()),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    assert_eq!(liveness.register_calls().len(), 1);
    assert_eq!(
        liveness.register_calls()[0]
            .1
            .as_ref()
            .map(ExternalResourceGroupCredentials::get_external_resource_group_id),
        None
    );
    assert!(
        liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await,
        "liveness actor should send at least one heartbeat after create returns; observed {} so \
         far",
        liveness.heartbeat_count()
    );

    shutdown_handle.shut_down_gracefully();
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn registers_resource_group_and_polls_with_internal_id() -> anyhow::Result<()> {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();
    let resource_group_id = ResourceGroupId::random();
    liveness.set_register_response(Ok(RegistrationResponse {
        em_id: liveness.em_id(),
        session_id: 1,
        resource_group_id: Some(resource_group_id),
    }));
    let config = RuntimeConfig {
        resource_group_credentials: Some(ExternalResourceGroupCredentials::new(
            "external-test-group".to_owned(),
            b"test-password".to_vec(),
        )),
        ..runtime_config(HEARTBEAT_INTERVAL)
    };

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage,
        Arc::new(liveness.clone()),
        config,
    )
    .await?;

    let calls = liveness.register_calls();
    assert_eq!(calls.len(), 1);
    let credentials = calls[0]
        .1
        .as_ref()
        .context("registration did not receive resource group credentials")?;
    assert_eq!(
        credentials.get_external_resource_group_id(),
        "external-test-group"
    );
    assert_eq!(credentials.get_password(), b"test-password");

    let join = tokio::spawn(runtime.run());
    assert!(wait_until(|| scheduler.call_count() > 0, BOUNDED_WAIT).await);
    assert_eq!(
        scheduler.resource_group_ids(),
        vec![Some(resource_group_id)]
    );

    shutdown_handle.shut_down_gracefully();
    tokio::time::timeout(BOUNDED_WAIT, join)
        .await
        .context("run did not return within bounded time")?
        .context("run task panicked")??;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn create_propagates_resource_group_auth_error() -> anyhow::Result<()> {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();
    liveness.set_register_response(Err(LivenessResponseError::ResourceGroupAuth));
    let config = RuntimeConfig {
        resource_group_credentials: Some(ExternalResourceGroupCredentials::new(
            "external-test-group".to_owned(),
            b"incorrect-password".to_vec(),
        )),
        ..runtime_config(HEARTBEAT_INTERVAL)
    };

    match Runtime::create(scheduler, storage, Arc::new(liveness), config).await {
        Err(RuntimeError::Registration(LivenessResponseError::ResourceGroupAuth)) => {}
        Err(other) => panic!("expected resource group authentication error, got {other:?}"),
        Ok(_) => panic!("expected resource group authentication error, got Ok"),
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn create_propagates_pool_init_error() {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();
    let bad_config = RuntimeConfig {
        executor_binary_path: PathBuf::from("/nonexistent/spider-task-executor"),
        ..runtime_config(HEARTBEAT_INTERVAL)
    };

    let result = Runtime::create(scheduler, storage, Arc::new(liveness), bad_config).await;
    match result {
        Err(RuntimeError::ProcessPool(_)) => {}
        Err(other) => panic!("expected ProcessPool error, got {other:?}"),
        Ok(_) => panic!("expected ProcessPool error, got Ok"),
    }
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn marked_dead_heartbeat_requests_fatal_shutdown() -> anyhow::Result<()> {
    let liveness = MockLiveness::new();
    liveness.push_heartbeat_response(Err(LivenessResponseError::MarkedDead));
    let (runtime, shutdown_handle) = Runtime::create(
        MockScheduler::new(),
        MockStorage::new(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    tokio::time::timeout(BOUNDED_WAIT, runtime.run())
        .await
        .context("run did not return after being marked dead")??;
    assert!(shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn external_cancellation_returns_ok() -> anyhow::Result<()> {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage,
        Arc::new(liveness.clone()),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    let join = tokio::spawn(runtime.run());
    // Let at least one heartbeat happen so we know the loop is alive before cancelling.
    assert!(liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await);
    assert!(wait_until(|| scheduler.call_count() > 0, BOUNDED_WAIT).await);
    assert_eq!(scheduler.resource_group_ids(), vec![None]);

    shutdown_handle.shut_down_gracefully();
    let result = tokio::time::timeout(BOUNDED_WAIT, join)
        .await
        .context("run did not return within bounded time")?
        .context("run task panicked")?;
    assert!(matches!(result, Ok(())), "expected Ok(()), got {result:?}");
    assert!(!shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn scheduler_error_is_retried() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    // The first poll errors; the loop should log it and poll again rather than bail. The second
    // poll returns a real assignment, which we drop on the storage side to keep the test focused.
    scheduler.push(Err(SchedulerError::Transport("boom".to_owned())));
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Err(StorageResponseError::CacheStale(
        "test drop".to_owned(),
    )));

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    let join = tokio::spawn(runtime.run());

    // Reaching register proves the loop retried past the scheduler error onto the next poll.
    assert!(
        wait_until(|| !storage.register_calls().is_empty(), BOUNDED_WAIT).await,
        "expected the loop to retry past the scheduler error and register the next assignment"
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn stale_bundle_is_dropped_without_register() -> anyhow::Result<()> {
    const CURRENT_SESSION: SessionId = 10;
    const STALE_SESSION: SessionId = 5;
    const { assert!(CURRENT_SESSION > STALE_SESSION) };

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(CURRENT_SESSION);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    scheduler.push(Ok(assignment_with_session(STALE_SESSION)));
    let join = tokio::spawn(runtime.run());

    assert!(
        wait_until(|| scheduler.call_count() >= 2, BOUNDED_WAIT).await,
        "expected scheduler to be polled again after dropping stale bundle; call_count = {}",
        scheduler.call_count()
    );
    assert!(
        storage.register_calls().is_empty(),
        "storage should not be touched for a stale bundle"
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn newer_bundle_triggers_liveness_refresh() -> anyhow::Result<()> {
    const CURRENT_SESSION: SessionId = 5;
    const LATEST_SESSION: SessionId = 10;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(CURRENT_SESSION);

    // Slow interval so we can be sure the second observed heartbeat is the refresh-induced one (the
    // periodic tick is 5 s away).
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness.clone()),
        runtime_config(SLOW_HEARTBEAT_INTERVAL),
    )
    .await?;

    // Wait for the periodic-interval's leading tick to settle so the count is a clean baseline.
    assert!(liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await);
    let baseline = liveness.heartbeat_count();

    // The newer-session bundle: the runtime should call `LivenessHandle::refresh` before
    // registering. Drop the bundle on the storage side to keep the test focused on the refresh.
    scheduler.push(Ok(assignment_with_session(LATEST_SESSION)));
    storage.push_register_response(Err(StorageResponseError::CacheStale(
        "test drop".to_owned(),
    )));
    let join = tokio::spawn(runtime.run());

    assert!(
        liveness.wait_for_heartbeats(baseline + 1, TIGHT_WAIT).await,
        "expected an extra heartbeat (refresh) within {TIGHT_WAIT:?}; heartbeats = {}",
        liveness.heartbeat_count()
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn equal_session_passes_through_to_register() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // Bundle session matches the tracker exactly — runtime should skip triage and call register.
    // Drop on the storage side so we don't need a real execution.
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Err(StorageResponseError::CacheStale(
        "test drop".to_owned(),
    )));
    let join = tokio::spawn(runtime.run());

    assert!(
        wait_until(|| !storage.register_calls().is_empty(), BOUNDED_WAIT).await,
        "expected register_task_instance to be called with the bundle's session id"
    );
    let calls = storage.register_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].session_id, SESSION_ID);

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn stale_session_drops_assignment_and_refreshes() -> anyhow::Result<()> {
    const CURRENT_SESSION: SessionId = 10;
    const STALE_SESSION: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(STALE_SESSION);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness.clone()),
        runtime_config(SLOW_HEARTBEAT_INTERVAL),
    )
    .await?;

    assert!(liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await);
    let baseline = liveness.heartbeat_count();

    scheduler.push(Ok(assignment_with_session(STALE_SESSION)));
    storage.push_register_response(Err(StorageResponseError::StaleSession(format!(
        "storage now at {CURRENT_SESSION}"
    ))));
    let join = tokio::spawn(runtime.run());

    // Stale-session response triggers liveness refresh and drops the assignment.
    assert!(
        liveness.wait_for_heartbeats(baseline + 1, TIGHT_WAIT).await,
        "expected refresh-induced heartbeat after StaleSession; heartbeats = {}",
        liveness.heartbeat_count()
    );
    assert!(
        wait_until(|| scheduler.call_count() >= 2, BOUNDED_WAIT).await,
        "expected scheduler to be polled again after stale assignment was dropped"
    );
    assert_eq!(storage.register_calls().len(), 1);
    assert!(storage.success_reports().is_empty());
    assert!(storage.failure_reports().is_empty());

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn recoverable_storage_errors_drop_assignment() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // Two bundles, two recoverable register failures. Each one should cause the loop to drop the
    // assignment and poll the scheduler again.
    let recoverable_errors = [
        StorageResponseError::CacheStale("stale cache".to_owned()),
        StorageResponseError::StaleSession(format!("storage now at {}", SESSION_ID + 1)),
    ];
    let num_errors = recoverable_errors.len() as u64;
    for err in recoverable_errors {
        scheduler.push(Ok(assignment_with_session(SESSION_ID)));
        storage.push_register_response(Err(err));
    }
    let join = tokio::spawn(runtime.run());

    assert!(
        wait_until(|| scheduler.call_count() >= (num_errors + 1), BOUNDED_WAIT).await,
        "expected {} drops + 1 idle poll; call_count = {}",
        num_errors,
        scheduler.call_count()
    );
    assert_eq!(storage.register_calls().len(), usize::try_from(num_errors)?);
    assert!(storage.success_reports().is_empty());
    assert!(storage.failure_reports().is_empty());

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn registration_without_an_answer_is_repeated() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_LOST: usize = 3;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    let lost = || StorageResponseError::Transport("connection lost".to_owned());
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    for _ in 0..NUM_LOST {
        storage.push_register_response(Err(lost()));
    }
    storage.push_register_response(Err(StorageResponseError::StaleSession(format!(
        "storage now at {}",
        SESSION_ID + 1
    ))));
    let response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(response));
    storage.push_register_response(Err(lost()));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    let join = tokio::spawn(runtime.run());

    assert!(
        storage.wait_for_any_report(BOUNDED_WAIT).await,
        "the runtime should survive lost registrations; finished = {}",
        join.is_finished()
    );
    assert_eq!(storage.register_calls().len(), NUM_LOST + 3);
    let reports = storage.success_reports();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].task_id, response.task_assignment.task_id);

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn repeated_registration_rejected_by_cache_ends_runtime() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, _shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // The lost answer may have been a success. Storage only gives that instance's task out again
    // once the execution manager is dead.
    let response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(response));
    storage.push_register_response(Err(StorageResponseError::Transport(
        "connection lost".to_owned(),
    )));
    storage.push_register_response(Err(StorageResponseError::CacheStale(
        "too many task instances".to_owned(),
    )));

    let result = tokio::time::timeout(BOUNDED_WAIT, runtime.run()).await?;
    assert!(
        matches!(
            result,
            Err(RuntimeError::StorageResponse(
                StorageResponseError::CacheStale(_)
            ))
        ),
        "unexpected result {result:?}"
    );
    assert_eq!(storage.register_calls().len(), 2);
    let expected = TaskAssignmentRecord::new(response.task_assignment.id, response.scheduler_id);
    assert_eq!(scheduler.outstanding(), &[expected]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn cancellation_between_repeated_registrations_returns_ok() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_LOST: usize = 1000;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    let response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(response));
    for _ in 0..NUM_LOST {
        storage.push_register_response(Err(StorageResponseError::Transport(
            "connection lost".to_owned(),
        )));
    }
    let join = tokio::spawn(runtime.run());
    assert!(wait_until(|| storage.register_calls().len() >= 3, BOUNDED_WAIT).await);

    shutdown_handle.shut_down_gracefully();
    tokio::time::timeout(BOUNDED_WAIT, join).await???;
    let expected = TaskAssignmentRecord::new(response.task_assignment.id, response.scheduler_id);
    assert_eq!(scheduler.outstanding(), &[expected]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn success_outcome_reports_outputs() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness.clone()),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;
    let em_id = liveness.em_id();

    let response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(response));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    let join = tokio::spawn(runtime.run());

    assert!(storage.wait_for_any_report(BOUNDED_WAIT).await);
    let reports = storage.success_reports();
    assert_eq!(reports.len(), 1);
    let report = &reports[0];
    assert_eq!(report.job_id, response.task_assignment.job_id);
    assert_eq!(report.task_id, response.task_assignment.task_id);
    assert_eq!(report.task_instance_id, 1);
    assert_eq!(report.em_id, em_id);
    assert_eq!(report.session_id, SESSION_ID);
    let outputs = report
        .serialized_outputs
        .as_ref()
        .context("success report should carry outputs")?;
    assert_eq!(decode_single_output::<u64>(outputs), 55);
    assert_eq!(
        report.children,
        [] as [spider_core::job::submission::ChildJobSubmission; 0]
    );
    assert!(storage.failure_reports().is_empty());

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn commit_success_reports_no_outputs_or_children() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;
    let mut response = assignment_with_session(SESSION_ID);
    response.task_assignment.task_id = TaskId::Commit;
    scheduler.push(Ok(response));
    storage.push_register_response(Ok(execution_context("assert_initialized", vec![])));
    let join = tokio::spawn(runtime.run());
    assert!(storage.wait_for_any_report(BOUNDED_WAIT).await);
    let reports = storage.success_reports();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].task_id, TaskId::Commit);
    assert!(reports[0].serialized_outputs.is_none());
    assert_eq!(
        reports[0].children,
        [] as [spider_core::job::submission::ChildJobSubmission; 0]
    );
    assert!(storage.failure_reports().is_empty());
    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn reports_children_only_after_successful_execution() -> anyhow::Result<()> {
    use spider_core::task::TaskGraph;
    use spider_core::types::io::TaskGraphInput;
    use spider_core::types::io::TaskGraphInputBuilder;

    const SESSION_ID: SessionId = 5;
    const CHILD_COUNT: u64 = 2;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let em_id = liveness.em_id();

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    let failed_assignment = assignment_with_session(SESSION_ID);
    storage.push_register_response(Ok(execution_context("create_children_then_fail", vec![])));
    scheduler.push(Ok(failed_assignment));
    let join = tokio::spawn(runtime.run());

    assert!(storage.wait_for_any_report(BOUNDED_WAIT).await);
    let reports = storage.success_reports();
    assert!(
        reports.is_empty(),
        "unexpected success reports: {reports:?}"
    );

    let successful_assignment = assignment_with_session(SESSION_ID);
    let mut context = execution_context("create_children", single_input(&CHILD_COUNT));
    context.task_instance_id = 2;
    storage.push_register_response(Ok(context));
    scheduler.push(Ok(successful_assignment));
    assert!(
        wait_until(|| !storage.success_reports().is_empty(), BOUNDED_WAIT).await,
        "runtime must report the next task's successful execution"
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;

    let failures = storage.failure_reports();
    assert_eq!(failures.len(), 1);
    let failure = &failures[0];
    assert_eq!(failure.job_id, failed_assignment.task_assignment.job_id);
    assert_eq!(failure.task_id, failed_assignment.task_assignment.task_id);
    assert_eq!(failure.task_instance_id, 1);
    assert_eq!(failure.em_id, em_id);
    assert_eq!(failure.session_id, SESSION_ID);
    assert!(
        failure
            .error_message
            .contains("intentional failure after child creation"),
        "{}",
        failure.error_message
    );

    let successes = storage.success_reports();
    assert_eq!(successes.len(), 1);
    let success = &successes[0];
    assert_eq!(success.job_id, successful_assignment.task_assignment.job_id);
    assert_eq!(
        success.task_id,
        successful_assignment.task_assignment.task_id
    );
    assert_eq!(success.task_instance_id, 2);
    assert_eq!(success.em_id, em_id);
    assert_eq!(success.session_id, SESSION_ID);
    let outputs = success
        .serialized_outputs
        .as_deref()
        .context("success report should carry outputs")?;
    assert_eq!(decode_single_output::<u64>(outputs), CHILD_COUNT);
    assert_eq!(u64::try_from(success.children.len())?, CHILD_COUNT);
    for (index, child) in (0..CHILD_COUNT).zip(&success.children) {
        let graph =
            TaskGraph::from_zstd_compressed_json(&child.job.compressed_serialized_task_graph)?;
        assert_eq!(graph.get_num_tasks(), 1);
        let task = graph
            .get_task(0)
            .context("child graph should contain a task")?;
        assert_eq!(task.get_tdl_context().package, PACKAGE_NAME);
        assert_eq!(task.get_tdl_context().task_func, "fibonacci");

        let inputs = TaskGraphInput::from_zstd_compressed_bytes(
            &child.job.compressed_serialized_job_inputs,
        )?;
        let mut expected_inputs = TaskGraphInputBuilder::new();
        expected_inputs.append_task_input(&index)?;
        assert_eq!(inputs, expected_inputs.build());
    }

    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn storage_report_error_does_not_kill_runtime() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // The first success report fails, the second succeeds. The runtime should keep serving
    // assignments either way.
    storage.push_success_response(Err(StorageResponseError::Server("report boom".to_owned())));
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    let join = tokio::spawn(runtime.run());

    assert!(
        wait_until(|| storage.success_reports().len() >= 2, BOUNDED_WAIT).await,
        "expected two success reports; got {}",
        storage.success_reports().len()
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;
    assert!(
        storage.failure_reports().is_empty(),
        "unexpected fallback reports: {:?}",
        storage.failure_reports()
    );
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

/// The first report with maps is lost or refused several times. Until it has an answer, the second
/// one isn't sent.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn one_report_with_maps_is_repeated_at_a_time() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_ERRORS: usize = 4;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    for index in 0..NUM_ERRORS {
        storage.push_success_response(Err(if index % 2 == 0 {
            StorageResponseError::Transport("connection lost".to_owned())
        } else {
            StorageResponseError::Busy("no memory for reports".to_owned())
        }));
    }
    storage.push_success_response(Ok(()));
    storage.push_success_response(Err(StorageResponseError::Transport(
        "connection lost".to_owned(),
    )));
    storage.push_success_response(Err(StorageResponseError::CacheStale(
        "task already succeeded".to_owned(),
    )));
    for task_instance_id in [1, 2, 3] {
        let maps = [(
            AggregatorId::new(0),
            [("key", i64::try_from(task_instance_id)?)],
        )];
        let mut context = if task_instance_id == 3 {
            execution_context("fibonacci", single_input(&10_u64))
        } else {
            let mut inputs = single_input(&maps);
            inputs.extend(single_input(&"success"));
            execution_context("add_maps", inputs)
        };
        context.task_instance_id = task_instance_id;
        context.num_aggregators = 1;
        storage.push_register_response(Ok(context));
        scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    }
    let join = tokio::spawn(runtime.run());

    let expected = [1, 1, 1, 1, 1, 2, 2, 3];
    assert!(
        wait_until(
            || storage.success_reports().len() >= expected.len(),
            5 * BOUNDED_WAIT
        )
        .await,
        "expected {} reports; got {}",
        expected.len(),
        storage.success_reports().len()
    );
    // Nothing is repeated after the last answers.
    tokio::time::sleep(TIGHT_WAIT).await;
    shutdown_handle.shut_down_gracefully();
    join.await??;

    let reports = storage.success_reports();
    let mut with_maps: Vec<_> = reports
        .iter()
        .filter(|report| !report.serialized_aggregator_maps.is_empty())
        .collect();
    assert_eq!(
        with_maps
            .iter()
            .map(|report| report.task_instance_id)
            .collect::<Vec<_>>(),
        expected[..7]
    );
    with_maps.dedup_by(|report, previous| {
        report.task_instance_id == previous.task_instance_id
            && report.serialized_aggregator_maps == previous.serialized_aggregator_maps
    });
    assert_eq!(with_maps.len(), 2, "a repeated report should be the same");
    assert_eq!(reports.len(), expected.len());
    assert!(storage.failure_reports().is_empty());
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

/// No report with maps gets an answer. Each executor may have one such report, whatever the others
/// do.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn every_executor_has_a_place_for_a_report_with_maps() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_EXECUTORS: usize = 3;

    let mut runtime = RunningRuntime::start(NUM_EXECUTORS, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    runtime.storage.set_success_report_delay(BOUNDED_WAIT);
    let maps = [(AggregatorId::new(0), [("key", 1_i64)])];
    for task_instance_id in 1..=u64::try_from(2 * NUM_EXECUTORS)? {
        let mut inputs = single_input(&maps);
        inputs.extend(single_input(&"success"));
        let mut context = execution_context("add_maps", inputs);
        context.num_aggregators = 1;
        runtime.push_task(SESSION_ID, task_instance_id, context);
    }
    // The executors only register these tasks if none of them waits for the report of another one.
    assert!(
        wait_until(
            || runtime.storage.register_calls().len() == 2 * NUM_EXECUTORS,
            BOUNDED_WAIT / 2
        )
        .await,
        "only {} tasks were registered",
        runtime.storage.register_calls().len()
    );

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    Ok(())
}

/// The tasks end after the shutdown began.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_shutdown_waits_for_a_report_with_maps_of_each_executor() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_EXECUTORS: usize = 3;

    let mut runtime = RunningRuntime::start(NUM_EXECUTORS, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    runtime
        .storage
        .set_success_report_delay(Duration::from_millis(200));
    let maps = [(AggregatorId::new(0), [("key", 1_i64)])];
    for task_instance_id in 1..=u64::try_from(NUM_EXECUTORS)? {
        let mut inputs = single_input(&maps);
        inputs.extend(single_input(&"sleep"));
        let mut context = execution_context("add_maps", inputs);
        context.num_aggregators = 1;
        runtime.push_task(SESSION_ID, task_instance_id, context);
    }
    assert!(
        wait_until(
            || runtime.storage.register_calls().len() == NUM_EXECUTORS,
            BOUNDED_WAIT
        )
        .await
    );
    tokio::time::sleep(Duration::from_millis(20)).await;
    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    assert_eq!(runtime.storage.success_reports().len(), NUM_EXECUTORS);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_report_without_an_answer_blocks_neither_other_reports_nor_the_shutdown()
-> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;
    for _ in 0..1000 {
        storage.push_success_response(Err(StorageResponseError::Transport(
            "connection lost".to_owned(),
        )));
    }
    // The second one with maps waits for the first one, so the last task never runs.
    let mut inputs = single_input(&[(AggregatorId::new(0), [("key", 1)])]);
    inputs.extend(single_input(&"success"));
    let contexts = [
        execution_context("fibonacci", single_input(&10_u64)),
        execution_context("add_maps", inputs.clone()),
        execution_context("fibonacci", single_input(&10_u64)),
        execution_context("add_maps", inputs),
        execution_context("fibonacci", single_input(&10_u64)),
    ];
    for (task_instance_id, mut context) in (1..).zip(contexts) {
        context.task_instance_id = task_instance_id;
        context.num_aggregators = 1;
        storage.push_register_response(Ok(context));
        scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    }
    let join = tokio::spawn(runtime.run());
    assert!(
        wait_until(
            || storage
                .success_reports()
                .iter()
                .any(|report| report.task_instance_id == 3),
            BOUNDED_WAIT
        )
        .await,
        "the third task should be reported while two reports have no answer"
    );
    assert!(wait_until(|| storage.register_calls().len() == 4, BOUNDED_WAIT).await);
    tokio::time::sleep(TIGHT_WAIT).await;
    assert_eq!(storage.register_calls().len(), 4);

    shutdown_handle.shut_down_gracefully();
    tokio::time::timeout(BOUNDED_WAIT, join)
        .await
        .context("the runtime should not wait for reports")???;
    let reports = storage.success_reports();
    assert!(reports.iter().all(|report| report.task_instance_id <= 3));
    assert!((1..=3).all(|id| {
        reports
            .iter()
            .filter(|report| report.task_instance_id == id)
            .count()
            > 1
    }));
    tokio::time::sleep(2 * TIGHT_WAIT).await;
    assert_eq!(storage.success_reports().len(), reports.len());
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn oversized_success_report_becomes_failure_and_runtime_keeps_serving() -> anyhow::Result<()>
{
    const SESSION_ID: SessionId = 5;
    const REPORT_LIMIT: u64 = 32 * 1024 * 1024;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let em_id = liveness.em_id();
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;
    let response = assignment_with_session(SESSION_ID);
    let error = StorageResponseError::ReportTooLarge {
        size: REPORT_LIMIT + 1,
        limit: REPORT_LIMIT,
    };
    let expected_error = format!("invalid success payload: {error}");
    // The task executes normally; the mock supplies the transport's local size-check result.
    storage.push_success_response(Err(error));
    scheduler.push(Ok(response));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    let join = tokio::spawn(runtime.run());

    assert!(wait_until(|| storage.failure_reports().len() == 1, BOUNDED_WAIT).await);
    let failures = storage.failure_reports();
    let failure = &failures[0];
    assert_eq!(failure.job_id, response.task_assignment.job_id);
    assert_eq!(failure.task_id, response.task_assignment.task_id);
    assert_eq!(failure.task_instance_id, 1);
    assert_eq!(failure.em_id, em_id);
    assert_eq!(failure.session_id, SESSION_ID);
    assert_eq!(failure.error_message, expected_error);

    let next_response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(next_response));
    let mut next_context = execution_context("fibonacci", single_input(&7_u64));
    next_context.task_instance_id = 2;
    storage.push_register_response(Ok(next_context));
    assert!(wait_until(|| storage.success_reports().len() == 2, BOUNDED_WAIT).await);

    shutdown_handle.shut_down_gracefully();
    join.await??;
    let reports = storage.success_reports();
    assert_eq!(reports.len(), 2);
    let report = &reports[1];
    assert_eq!(report.job_id, next_response.task_assignment.job_id);
    assert_eq!(report.task_instance_id, 2);
    let outputs = report
        .serialized_outputs
        .as_ref()
        .context("subsequent success report should carry outputs")?;
    assert_eq!(decode_single_output::<u64>(outputs), 13);
    assert_eq!(storage.failure_reports().len(), 1);
    assert_eq!(scheduler.outstanding(), &[]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn drop_guard_cancels_token_when_run_future_dropped() -> anyhow::Result<()> {
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::new();

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler,
        storage,
        Arc::new(liveness.clone()),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // Make sure the actor is actively ticking before we drop the runtime.
    assert!(liveness.wait_for_heartbeats(2, BOUNDED_WAIT).await);

    // Dropping the `runtime.run()` future inside a short timeout drops the Runtime itself, which
    // fires the `ShutdownGuard` and closes the liveness actor's command channel.
    let timeout_result = tokio::time::timeout(Duration::from_millis(150), runtime.run()).await;
    assert!(
        timeout_result.is_err(),
        "run unexpectedly returned within the timeout window: {timeout_result:?}"
    );

    assert!(shutdown_handle.is_cancelled());
    assert!(!shutdown_handle.is_fatal());

    // Give the actor a moment to observe the closed channel and drain any in-flight heartbeat call.
    tokio::time::sleep(2 * HEARTBEAT_INTERVAL).await;
    let snapshot = liveness.heartbeat_count();

    // Five heartbeat intervals must elapse without the counter advancing.
    tokio::time::sleep(5 * HEARTBEAT_INTERVAL).await;
    let current = liveness.heartbeat_count();
    assert_eq!(
        current, snapshot,
        "liveness actor kept heartbeating after Runtime drop; was {snapshot}, now {current}"
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn liveness_and_scheduler_heartbeats_advance_in_lockstep() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    // Run for 3.5 intervals so the runtime is dropped mid-interval — comfortably clear of a tick
    // edge — leaving both heartbeat loops with the same count instead of racing one extra tick at
    // the boundary.
    const RUN_WINDOW: Duration = Duration::from_millis(350);
    const { assert!(RUN_WINDOW.as_millis() == 3 * HEARTBEAT_INTERVAL.as_millis() + 50) };

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, _shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness.clone()),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // A single assignment that storage skips without execution via a recoverable error that does
    // not refresh liveness, so the loop keeps serving (no real task is run) while both heartbeat
    // tasks tick off the same interval.
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Err(StorageResponseError::CacheStale("skip".to_owned())));

    // Dropping the `run` future stops the liveness actor and the scheduler heartbeat task at the
    // same point.
    let timeout_result = tokio::time::timeout(RUN_WINDOW, runtime.run()).await;
    assert!(
        timeout_result.is_err(),
        "run unexpectedly returned within the window: {timeout_result:?}"
    );

    // Let both tasks stop before sampling their counters.
    tokio::time::sleep(2 * HEARTBEAT_INTERVAL).await;

    let liveness_beats = liveness.heartbeat_count();
    let scheduler_beats = scheduler.heartbeat_count();
    assert!(
        liveness_beats >= 2 && scheduler_beats >= 2,
        "expected both heartbeat loops to have ticked several times; liveness = {liveness_beats}, \
         scheduler = {scheduler_beats}"
    );
    assert_eq!(
        liveness_beats, scheduler_beats,
        "liveness and scheduler heartbeats should advance in lockstep off the same interval"
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn cancellation_during_register_leaves_assignment_unacked() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);

    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        runtime_config(HEARTBEAT_INTERVAL),
    )
    .await?;

    // Storage parks the registration so we can cancel the runtime while it is in flight. The
    // assignment is therefore never "truly returned from storage", so it must not be acknowledged.
    storage.block_register();
    let response = assignment_with_session(SESSION_ID);
    scheduler.push(Ok(response));
    let join = tokio::spawn(runtime.run());

    // Wait until the registration is in flight (recorded, then parked) before cancelling, so the
    // cancellation lands inside `register_task_instance`.
    assert!(
        wait_until(|| !storage.register_calls().is_empty(), BOUNDED_WAIT).await,
        "expected the runtime to enter register_task_instance before cancelling"
    );

    shutdown_handle.shut_down_gracefully();
    join.await??;

    // Cancellation mid-register pushes nothing into `prev_assignments`, so the runtime never
    // acknowledges the assignment: the scheduler still holds it as outstanding after the runtime
    // exits.
    let expected = TaskAssignmentRecord::new(response.task_assignment.id, response.scheduler_id);
    assert_eq!(scheduler.outstanding(), &[expected]);
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn invalid_executor_response_reports_failure() -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    const SESSION_ID: SessionId = 5;
    let directory =
        std::env::temp_dir().join(format!("spider-invalid-runtime-{}", JobId::random()));
    std::fs::create_dir(&directory)?;
    let script = directory.join("executor");
    std::fs::write(
        &script,
        "#!/bin/sh\nprintf '\\000\\000\\000\\001\\377'\nexec sleep 60\n",
    )?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;
    let scheduler = MockScheduler::new();
    let storage = MockStorage::new();
    let liveness = MockLiveness::with_initial_session(SESSION_ID);
    let mut config = runtime_config(HEARTBEAT_INTERVAL);
    config.executor_binary_path = script;
    config.package_dir = directory.clone();
    let (runtime, shutdown_handle) = Runtime::create(
        scheduler.clone(),
        storage.clone(),
        Arc::new(liveness),
        config,
    )
    .await?;
    scheduler.push(Ok(assignment_with_session(SESSION_ID)));
    storage.push_register_response(Ok(execution_context("fibonacci", single_input(&10_u64))));
    let join = tokio::spawn(runtime.run());
    assert!(storage.wait_for_any_report(BOUNDED_WAIT).await);
    let failures = storage.failure_reports();
    assert_eq!(failures.len(), 1);
    assert!(
        failures[0]
            .error_message
            .starts_with("invalid executor response:")
    );
    assert!(storage.success_reports().is_empty());
    shutdown_handle.shut_down_gracefully();
    join.await??;
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn tasks_overlap_on_distinct_executors_under_one_identity() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 4] = ["a", "b", "c", "d"];

    let signals = SignalDir::new();
    let mut runtime = RunningRuntime::start(NAMES.len(), SESSION_ID, HEARTBEAT_INTERVAL).await?;

    // Every task waits for all the tasks to start, so none of them succeeds unless all overlap.
    let responses: Vec<_> = (1..)
        .zip(NAMES)
        .map(|(task_instance_id, name)| {
            runtime.push_task(
                SESSION_ID,
                task_instance_id,
                execution_context("signal_and_wait", signals.task_inputs(name, &NAMES)),
            )
        })
        .collect();
    assert!(
        wait_until(
            || runtime.storage.success_reports().len() == NAMES.len(),
            BOUNDED_WAIT
        )
        .await,
        "failures: {:?}",
        runtime.storage.failure_reports()
    );
    let process_ids: HashSet<_> = runtime.successful_process_ids().into_iter().collect();
    assert_eq!(process_ids.len(), NAMES.len());

    assert!(
        wait_until(
            || runtime.scheduler.open_requests() == NAMES.len(),
            BOUNDED_WAIT
        )
        .await
    );
    assert_eq!(runtime.scheduler.max_open_requests(), NAMES.len());

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    runtime.assert_acknowledged_exactly_once(&responses);
    assert_eq!(runtime.liveness.register_calls().len(), 1);
    assert_eq!(runtime.scheduler.em_ids(), &[runtime.liveness.em_id()]);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn single_executor_runs_one_task_at_a_time() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let signals = SignalDir::new();
    let mut runtime = RunningRuntime::start(1, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let mut responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &["first"], "release")
        .await;
    responses.push(runtime.push_task(
        SESSION_ID,
        2,
        execution_context("signal_and_wait", signals.task_inputs("second", &[])),
    ));

    assert!(!signals.wait_for("second", TIGHT_WAIT).await);
    assert_eq!(runtime.scheduler.call_count(), 1);
    assert!(
        !runtime
            .scheduler
            .acknowledgements()
            .contains(&assignment_record(&responses[1]))
    );

    signals.raise("release");
    assert!(
        wait_until(
            || runtime.storage.success_reports().len() == 2,
            BOUNDED_WAIT
        )
        .await
    );
    let process_ids = runtime.successful_process_ids();
    assert_eq!(process_ids[0], process_ids[1]);

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    assert_eq!(runtime.scheduler.max_open_requests(), 1);
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn crash_and_timeout_do_not_disturb_other_executors() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 3] = ["a", "b", "c"];

    let signals = SignalDir::new();
    let mut runtime = RunningRuntime::start(NAMES.len(), SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let mut responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &["survivor"], "release")
        .await;

    responses.push(runtime.push_task(SESSION_ID, 2, execution_context("always_panic", vec![])));
    let mut timed_out_context =
        execution_context("signal_and_wait", signals.task_inputs("slow", &["never"]));
    timed_out_context.timeout_policy.hard_timeout_ms = 200;
    responses.push(runtime.push_task(SESSION_ID, 3, timed_out_context));
    assert!(
        wait_until(
            || runtime.storage.failure_reports().len() == 2,
            BOUNDED_WAIT
        )
        .await
    );
    for report in runtime.storage.failure_reports() {
        let expected = match report.task_instance_id {
            2 => "executor crashed",
            3 => "hard timeout",
            id => panic!("unexpected failure of task instance {id}: {report:?}"),
        };
        assert!(report.error_message.contains(expected), "{report:?}");
    }
    assert!(runtime.storage.success_reports().is_empty());

    signals.raise("release");
    assert!(
        wait_until(
            || runtime.storage.success_reports().len() == 1,
            BOUNDED_WAIT
        )
        .await
    );
    let survivor_process_id = runtime.successful_process_ids()[0];

    // The pool is back at full capacity, and still uses the executor that was not replaced.
    for (task_instance_id, name) in (4..).zip(NAMES) {
        responses.push(runtime.push_task(
            SESSION_ID,
            task_instance_id,
            execution_context("signal_and_wait", signals.task_inputs(name, &NAMES)),
        ));
    }
    assert!(
        wait_until(
            || runtime.storage.success_reports().len() == 1 + NAMES.len(),
            BOUNDED_WAIT
        )
        .await
    );
    assert!(runtime.successful_process_ids()[1..].contains(&survivor_process_id));

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn shutdown_under_load_acknowledges_each_consumed_assignment_once() -> anyhow::Result<()> {
    const CURRENT_SESSION: SessionId = 5;
    const STALE_SESSION: SessionId = 4;
    const NUM_EXECUTORS: usize = 8;
    const NUM_ROUNDS: usize = 200;
    const NUM_ITERATIONS: usize = 10;

    for iteration in 1..=NUM_ITERATIONS {
        let mut runtime =
            RunningRuntime::start(NUM_EXECUTORS, CURRENT_SESSION, HEARTBEAT_INTERVAL).await?;
        let mut current_assignments = Vec::new();
        for _ in 0..NUM_ROUNDS {
            current_assignments.push(runtime.push_task(
                CURRENT_SESSION,
                1,
                execution_context("fibonacci", single_input(&10_u64)),
            ));
            runtime
                .scheduler
                .push(Ok(assignment_with_session(STALE_SESSION)));
            let rejected = assignment_with_session(CURRENT_SESSION);
            runtime
                .storage
                .push_register_response(Err(StorageResponseError::CacheStale(
                    "test drop".to_owned(),
                )));
            runtime.scheduler.push(Ok(rejected));
            current_assignments.push(rejected);
        }

        // Each iteration shuts down at a different point of the load.
        let num_reports = iteration * NUM_ROUNDS / (NUM_ITERATIONS + 1);
        assert!(
            wait_until(
                || runtime.storage.success_reports().len() >= num_reports,
                BOUNDED_WAIT
            )
            .await
        );
        runtime.shutdown_handle.shut_down_gracefully();
        runtime.join().await?;

        let acknowledgements = runtime.scheduler.acknowledgements();
        let distinct: HashSet<_> = acknowledgements.iter().copied().collect();
        assert_eq!(acknowledgements.len(), distinct.len());
        // An assignment stays unacknowledged only if the shutdown interrupts it between the
        // scheduler's response and its registration.
        let registered_job_ids: HashSet<_> = runtime
            .storage
            .register_calls()
            .iter()
            .map(|call| call.job_id)
            .collect();
        let unregistered: HashSet<_> = current_assignments
            .iter()
            .filter(|response| !registered_job_ids.contains(&response.task_assignment.job_id))
            .map(assignment_record)
            .collect();
        let outstanding = runtime.scheduler.outstanding();
        assert!(
            outstanding
                .iter()
                .all(|record| unregistered.contains(record)),
            "consumed assignments were not acknowledged: {outstanding:?}"
        );
        assert!(runtime.scheduler.max_open_requests() <= NUM_EXECUTORS);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn graceful_shutdown_finishes_and_reports_every_running_task() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 3] = ["a", "b", "c"];

    let signals = SignalDir::new();
    let mut runtime = RunningRuntime::start(NAMES.len(), SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &NAMES, "release")
        .await;
    let num_polls = runtime.scheduler.call_count();
    runtime.storage.set_success_report_delay(TIGHT_WAIT);

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.push_task(SESSION_ID, 4, execution_context("always_fail", vec![]));
    runtime.assert_draining(&responses).await;

    signals.raise("release");
    runtime.join().await?;
    assert!(!runtime.shutdown_handle.is_fatal());
    assert_eq!(runtime.scheduler.call_count(), num_polls);
    assert_eq!(runtime.storage.success_reports().len(), NAMES.len());
    assert!(runtime.storage.failure_reports().is_empty());
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn shutdown_during_register_leaves_the_scheduler_before_the_running_tasks_finish()
-> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 2] = ["a", "b"];

    let signals = SignalDir::new();
    let mut runtime =
        RunningRuntime::start(NAMES.len() + 1, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &NAMES, "release")
        .await;

    runtime.storage.block_register();
    let interrupted = assignment_with_session(SESSION_ID);
    runtime.scheduler.push(Ok(interrupted));
    assert!(
        wait_until(
            || runtime.storage.register_calls().len() > NAMES.len(),
            BOUNDED_WAIT
        )
        .await
    );

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.assert_draining(&responses).await;
    assert_eq!(
        runtime.scheduler.outstanding(),
        &[assignment_record(&interrupted)]
    );

    signals.raise("release");
    runtime.join().await?;
    assert_eq!(runtime.storage.success_reports().len(), NAMES.len());
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_heartbeat_without_an_answer_keeps_neither_the_executors_nor_the_shutdown()
-> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_EXECUTORS: usize = 24;

    let mut runtime =
        RunningRuntime::start(NUM_EXECUTORS, SESSION_ID, SLOW_HEARTBEAT_INTERVAL).await?;
    assert!(runtime.liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await);
    runtime.liveness.set_heartbeat_delay(10 * BOUNDED_WAIT);
    runtime.storage.synchronize_registers(NUM_EXECUTORS);

    let mut responses = Vec::new();
    for _ in 0..NUM_EXECUTORS {
        runtime
            .storage
            .push_register_response(Err(StorageResponseError::StaleSession(
                "test drop".to_owned(),
            )));
        let response = assignment_with_session(SESSION_ID);
        responses.push(response);
        runtime.scheduler.push(Ok(response));
    }
    assert!(
        wait_until(
            || runtime.storage.register_calls().len() == NUM_EXECUTORS
                && runtime.scheduler.open_requests() == NUM_EXECUTORS,
            BOUNDED_WAIT
        )
        .await
    );
    assert_eq!(runtime.liveness.heartbeat_count(), 2);

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn scheduler_heartbeat_reports_the_number_of_executors() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NUM_EXECUTORS: usize = 4;

    let mut runtime = RunningRuntime::start(NUM_EXECUTORS, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    assert!(
        wait_until(
            || runtime.scheduler.heartbeat_num_executors().is_some(),
            BOUNDED_WAIT
        )
        .await
    );
    assert_eq!(
        runtime.scheduler.heartbeat_num_executors(),
        NonZeroUsize::new(NUM_EXECUTORS)
    );

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn heartbeat_in_flight_at_shutdown_does_not_register_the_em_again() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;

    let mut runtime = RunningRuntime::start(1, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    runtime
        .scheduler
        .set_heartbeat_delay(HEARTBEAT_INTERVAL / 2);
    let num_heartbeats = runtime.scheduler.heartbeat_count();
    assert!(
        wait_until(
            || runtime.scheduler.heartbeat_count() > num_heartbeats + 1,
            BOUNDED_WAIT
        )
        .await
    );
    assert!(runtime.scheduler.is_em_registered());

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    assert!(!runtime.scheduler.is_em_registered());
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn fatal_error_in_one_main_loop_stops_the_runtime_after_the_running_tasks()
-> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 2] = ["a", "b"];

    let signals = SignalDir::new();
    let mut runtime =
        RunningRuntime::start(NAMES.len() + 1, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &NAMES, "release")
        .await;

    let rejected = assignment_with_session(SESSION_ID);
    runtime
        .storage
        .push_register_response(Err(StorageResponseError::Server("boom".to_owned())));
    runtime.scheduler.push(Ok(rejected));
    tokio::time::timeout(BOUNDED_WAIT, runtime.shutdown_handle.cancelled())
        .await
        .context("the fatal error did not cancel the runtime")?;
    runtime.assert_draining(&responses).await;

    signals.raise("release");
    let result = runtime.join().await;
    assert!(
        matches!(
            &result,
            Err(RuntimeError::StorageResponse(StorageResponseError::Server(message)))
                if message == "boom"
        ),
        "got {result:?}"
    );
    assert_eq!(runtime.storage.success_reports().len(), NAMES.len());
    runtime.assert_acknowledged_exactly_once(&responses);
    assert_eq!(
        runtime.scheduler.outstanding(),
        &[assignment_record(&rejected)]
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn panic_in_one_main_loop_stops_the_runtime_fatally() -> anyhow::Result<()> {
    const SESSION_ID: SessionId = 5;
    const NAMES: [&str; 2] = ["a", "b"];

    let signals = SignalDir::new();
    let mut runtime =
        RunningRuntime::start(NAMES.len() + 1, SESSION_ID, HEARTBEAT_INTERVAL).await?;
    let responses = runtime
        .run_blocked_tasks(SESSION_ID, &signals, &NAMES, "release")
        .await;

    // The mock storage panics when it is asked for a registration response it doesn't have.
    let interrupted = assignment_with_session(SESSION_ID);
    runtime.scheduler.push(Ok(interrupted));
    tokio::time::timeout(BOUNDED_WAIT, runtime.shutdown_handle.cancelled())
        .await
        .context("the panic did not cancel the runtime")?;
    assert!(runtime.shutdown_handle.is_fatal());
    runtime.assert_draining(&responses).await;

    signals.raise("release");
    runtime.join().await?;
    assert_eq!(runtime.storage.success_reports().len(), NAMES.len());
    runtime.assert_acknowledged_exactly_once(&responses);
    assert_eq!(
        runtime.scheduler.outstanding(),
        &[assignment_record(&interrupted)]
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn stale_session_seen_by_every_main_loop_drops_assignments_and_refreshes()
-> anyhow::Result<()> {
    const STALE_SESSION: SessionId = 5;
    const CURRENT_SESSION: SessionId = 10;
    const NUM_EXECUTORS: usize = 4;

    let mut runtime =
        RunningRuntime::start(NUM_EXECUTORS, STALE_SESSION, SLOW_HEARTBEAT_INTERVAL).await?;
    assert!(runtime.liveness.wait_for_heartbeats(1, BOUNDED_WAIT).await);
    let num_heartbeats = runtime.liveness.heartbeat_count();
    runtime.storage.synchronize_registers(NUM_EXECUTORS);

    let mut responses = Vec::new();
    for _ in 0..NUM_EXECUTORS {
        runtime
            .storage
            .push_register_response(Err(StorageResponseError::StaleSession(format!(
                "storage now at {CURRENT_SESSION}"
            ))));
    }
    runtime
        .liveness
        .set_default_heartbeat_session(CURRENT_SESSION);
    for _ in 0..NUM_EXECUTORS {
        let response = assignment_with_session(STALE_SESSION);
        responses.push(response);
        runtime.scheduler.push(Ok(response));
    }
    assert!(
        wait_until(
            || runtime.scheduler.open_requests() == NUM_EXECUTORS
                && runtime.storage.register_calls().len() == NUM_EXECUTORS,
            BOUNDED_WAIT
        )
        .await
    );
    runtime.assert_acknowledged_exactly_once(&responses);
    // The next periodic heartbeat is several seconds away, so this one comes from a refresh.
    assert!(
        runtime
            .liveness
            .wait_for_heartbeats(num_heartbeats + 1, TIGHT_WAIT)
            .await
    );
    assert!(!runtime.shutdown_handle.is_cancelled());

    // Every main loop keeps serving the new session.
    for task_instance_id in 1..=u64::try_from(NUM_EXECUTORS)? {
        responses.push(runtime.push_task(
            CURRENT_SESSION,
            task_instance_id,
            execution_context("fibonacci", single_input(&10_u64)),
        ));
    }
    assert!(
        wait_until(
            || runtime.storage.success_reports().len() == NUM_EXECUTORS,
            BOUNDED_WAIT
        )
        .await
    );

    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    assert!(runtime.storage.failure_reports().is_empty());
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn session_change_drops_the_outcomes_of_every_running_task() -> anyhow::Result<()> {
    const INITIAL_SESSION: SessionId = 5;
    const LATEST_SESSION: SessionId = 10;
    const NAMES: [&str; 3] = ["a", "b", "c"];

    let signals = SignalDir::new();
    let mut runtime =
        RunningRuntime::start(NAMES.len(), INITIAL_SESSION, HEARTBEAT_INTERVAL).await?;
    let responses = runtime
        .run_blocked_tasks(INITIAL_SESSION, &signals, &NAMES, "release")
        .await;

    // The second heartbeat after the change starts only once the first one's session is applied.
    let num_heartbeats = runtime.liveness.heartbeat_count();
    runtime
        .liveness
        .set_default_heartbeat_session(LATEST_SESSION);
    assert!(
        runtime
            .liveness
            .wait_for_heartbeats(num_heartbeats + 3, BOUNDED_WAIT)
            .await
    );

    signals.raise("release");
    assert!(
        wait_until(
            || runtime.scheduler.open_requests() == NAMES.len(),
            BOUNDED_WAIT
        )
        .await
    );
    runtime.shutdown_handle.shut_down_gracefully();
    runtime.join().await?;
    assert!(runtime.storage.success_reports().is_empty());
    assert!(runtime.storage.failure_reports().is_empty());
    runtime.assert_acknowledged_exactly_once(&responses);
    Ok(())
}
