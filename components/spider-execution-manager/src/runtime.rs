//! Runtime — the execution manager's main loops.

use std::collections::VecDeque;
use std::net::Ipv4Addr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::time::Duration;

use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::session::SessionTracker;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_utils::shutdown::ShutdownGuard;
use spider_utils::shutdown::ShutdownHandle;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;
use tokio::time::timeout;
use tokio_util::task::TaskTracker;

use crate::client::LivenessClient;
use crate::client::LivenessResponseError;
use crate::client::SchedulerClient;
use crate::client::SchedulerError;
use crate::client::SchedulerResponse;
use crate::client::StorageClient;
use crate::client::StorageResponseError;
use crate::executor_log_collection::{self};
use crate::liveness::LivenessHandle;
use crate::liveness::{self};
use crate::process_pool::ExecuteRequest;
use crate::process_pool::Outcome;
use crate::process_pool::ProcessPool;
use crate::process_pool::ProcessPoolConfig;
use crate::process_pool::{self};

/// Static configuration for a [`Runtime`]. Supplied once at bootstrap and never mutated.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Credentials for the execution manager's pinned resource group, if any.
    pub resource_group_credentials: Option<ExternalResourceGroupCredentials>,

    /// Interval between liveness heartbeats. Handed verbatim to the liveness actor.
    pub heartbeat_interval: Duration,

    /// Interval between scheduler heartbeats. Handed verbatim to the scheduler heartbeat task.
    pub scheduler_heartbeat_interval: Duration,

    /// How long, in milliseconds, the scheduler is asked to block each
    /// [`SchedulerClient::next_task`] long poll before returning `NoTask`. Passed verbatim to the
    /// scheduler gRPC as `wait_time_ms`.
    pub scheduler_poll_wait_ms: u64,

    /// Number of `spider-task-executor` processes in the process pool, and of tasks the runtime
    /// runs concurrently.
    pub num_executors: NonZeroUsize,

    /// Absolute path to the `spider-task-executor` binary the process pool spawns.
    pub executor_binary_path: PathBuf,

    /// Directory of TDL packages exposed to executors via `SPIDER_TDL_PACKAGE_DIR`.
    pub package_dir: PathBuf,

    /// Maximum length, in bytes, of a single log line captured from an executor's stderr. A longer
    /// line is dropped rather than forwarded.
    pub max_log_line_bytes: NonZeroUsize,

    /// Names of environment variables forwarded from the execution manager's process into each
    /// spawned `spider-task-executor` (values read from this process's environment at spawn time).
    pub inherited_env: Vec<String>,
}

/// Errors returned by [`Runtime`] during bootstrap or the main loops.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// Boot-time registration with storage failed.
    #[error("failed to register with storage: {0}")]
    Registration(#[from] LivenessResponseError),

    /// The initial process pool could not be created.
    #[error("failed to create the process pool: {0}")]
    ProcessPool(#[from] process_pool::InternalError),

    /// Storage response error.
    #[error(transparent)]
    StorageResponse(#[from] StorageResponseError),
}

/// The execution manager runtime: the main loops plus all the state they share.
///
/// # Type Parameters
///
/// * `SchedulerClientType` - Concrete [`SchedulerClient`] the main loops pull task assignments
///   from.
/// * `StorageClientType` - Concrete [`StorageClient`] used to register task instances and report
///   their outcome.
pub struct Runtime<
    SchedulerClientType: SchedulerClient + Clone + 'static,
    StorageClientType: StorageClient + Clone + 'static,
> {
    em_id: ExecutionManagerId,
    task_runner: Arc<TaskRunner<SchedulerClientType, StorageClientType>>,
    liveness_join: JoinHandle<()>,
    scheduler_heartbeat_join: JoinHandle<()>,
    log_join: JoinHandle<()>,
    report_tracker: TaskTracker,
    shutdown_handle: ShutdownHandle,
    _shutdown_guard: ShutdownGuard,
}

impl<
    SchedulerClientType: SchedulerClient + Clone + 'static,
    StorageClientType: StorageClient + Clone + 'static,
> Runtime<SchedulerClientType, StorageClientType>
{
    /// Factory function.
    ///
    /// Registers the execution manager with storage, seeds the [`SessionTracker`] with the session
    /// ID returned by registration, spawns the executor log actor, the initial executor
    /// [`ProcessPool`], and the liveness actor, then assembles a ready-to-run runtime. The liveness
    /// actor sends the first heartbeat by the time this returns.
    ///
    /// # Type Parameters
    ///
    /// * `LivenessClientType` - Concrete [`LivenessClient`] used to register at boot and, through
    ///   the spawned liveness actor, heartbeat thereafter.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The created [`Runtime`] instance, ready to run.
    /// * The [`ShutdownHandle`] that the caller can use to request shutdown.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`LivenessClient::register`]'s errors, wrapped in [`RuntimeError::Registration`].
    /// * [`ProcessPool::new`]'s errors, wrapped in [`RuntimeError::ProcessPool`].
    pub async fn create<LivenessClientType: LivenessClient + Clone + 'static>(
        scheduler_client: SchedulerClientType,
        storage_client: StorageClientType,
        liveness_client: LivenessClientType,
        config: RuntimeConfig,
    ) -> Result<(Self, ShutdownHandle), RuntimeError> {
        // TODO: Register with a placeholder address. This should be updated when the system needs
        // to store locality metadata. See https://github.com/y-scope/spider/issues/406 for detail.
        let registration = liveness_client
            .register(
                Ipv4Addr::UNSPECIFIED.into(),
                config.resource_group_credentials,
            )
            .await?;
        let em_id = registration.em_id;
        let session_tracker = SessionTracker::new(registration.session_id);
        tracing::info!(
            em_id = ? em_id,
            session_id = registration.session_id,
            resource_group_id = ? registration.resource_group_id,
            "Execution manager registered with storage."
        );

        let shutdown_handle = ShutdownHandle::new();
        let (log_handle, log_join) =
            executor_log_collection::spawn(tokio::io::stdout(), shutdown_handle.clone());

        let process_pool = ProcessPool::new(
            ProcessPoolConfig {
                num_executors: config.num_executors,
                executor_binary_path: config.executor_binary_path,
                package_dir: config.package_dir,
                max_log_line_bytes: config.max_log_line_bytes,
                inherited_env: config.inherited_env,
            },
            log_handle,
        )?;

        let (liveness_handle, liveness_join) = liveness::spawn(
            em_id,
            liveness_client,
            session_tracker.clone(),
            shutdown_handle.clone(),
            config.heartbeat_interval,
        );

        let scheduler_heartbeat_client = scheduler_client.clone();
        let scheduler_heartbeat_interval = config.scheduler_heartbeat_interval;
        let num_executors = process_pool.get_num_executors();
        let scheduler_heartbeat_shutdown_handle = shutdown_handle.clone();
        let scheduler_heartbeat_join = tokio::spawn(async move {
            let mut interval = tokio::time::interval(scheduler_heartbeat_interval);
            loop {
                tokio::select! {
                    () = scheduler_heartbeat_shutdown_handle.cancelled() => {
                        tracing::info!(em_id = ? em_id, "Scheduler heartbeat task cancelled.");
                        break;
                    }
                    _ = interval.tick() => {
                        if let Err(e) =
                            scheduler_heartbeat_client.heartbeat(em_id, num_executors).await
                        {
                            tracing::warn!(
                                em_id = ? em_id,
                                error = ? e,
                                "Failed to heartbeat to scheduler."
                            );
                            // Will continue to try on the next tick (if the runtime is not
                            // cancelled).
                        }
                    }
                }
            }
        });

        let report_tracker = TaskTracker::new();
        let runtime = Self {
            em_id,
            task_runner: Arc::new(TaskRunner {
                em_id,
                resource_group_id: registration.resource_group_id,
                scheduler_client,
                storage_client,
                process_pool,
                session_tracker,
                liveness_handle,
                scheduler_poll_wait_ms: config.scheduler_poll_wait_ms,
                prev_assignments: Mutex::new(VecDeque::new()),
                dispatch_tracker: TaskTracker::new(),
                report_tracker: report_tracker.clone(),
                shutdown_handle: shutdown_handle.clone(),
            }),
            liveness_join,
            scheduler_heartbeat_join,
            log_join,
            report_tracker,
            shutdown_handle: shutdown_handle.clone(),
            _shutdown_guard: shutdown_handle.drop_guard(),
        };
        Ok((runtime, shutdown_handle))
    }

    /// # Returns
    ///
    /// The ID of the registered execution manager.
    #[must_use]
    pub const fn get_em_id(&self) -> ExecutionManagerId {
        self.em_id
    }

    /// Runs one main loop per executor until the runtime is cancelled, then tears it down.
    ///
    /// # Returns
    ///
    /// `Ok(())` if every main loop stopped without an error. Check [`ShutdownHandle::is_fatal`]
    /// after shutdown to determine whether a main loop panicked or a background task failed.
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * [`TaskRunner::run_main_loops`]'s errors.
    pub async fn run(self) -> Result<(), RuntimeError> {
        tracing::info!(em_id = ? self.em_id, "Runtime main loops starting.");
        let leave_scheduler = async {
            self.shutdown_handle.cancelled().await;
            match self.scheduler_heartbeat_join.await {
                Ok(()) => {
                    tracing::info!("Scheduler heartbeat task stopped.");
                }
                Err(e) => {
                    tracing::error!(error = ? e, "Scheduler heartbeat task exited on panic.");
                    self.shutdown_handle.shut_down_fatally();
                }
            }
            let prev_assignments = self.task_runner.drain_prev_assignments().await;
            self.task_runner
                .scheduler_client
                .shutdown(self.em_id, prev_assignments)
                .await;
        };
        let (result, ()) = tokio::join!(self.task_runner.run_main_loops(), leave_scheduler);
        tracing::info!(em_id = ? self.em_id, "Runtime main loops exited. Shutting down.");

        // NOTE: The task runner is dropped before the liveness actor and the executor log actor are
        // joined: it holds a [`LivenessHandle`] and, through the process pool, an
        // [`executor_log_collection::ExecutorLogHandle`], which must be closed to terminate the
        // actors.
        drop(self.task_runner);

        let join_liveness_actor = async {
            match self.liveness_join.await {
                Ok(()) => {
                    tracing::info!("Liveness actor stopped.");
                }
                Err(e) => {
                    tracing::error!(error = ? e, "Liveness actor exited on panic.");
                    self.shutdown_handle.shut_down_fatally();
                }
            }
        };

        let log_join = self.log_join;
        let join_log_actor = async {
            // Upper bound on how long the shutdown path waits for the executor log actor to drain.
            // This timeout is conservative enough to allow the actor to flush all the buffered
            // messages.
            const LOG_ACTOR_JOIN_TIMEOUT: Duration = Duration::from_secs(5);

            let Ok(join_result) = timeout(LOG_ACTOR_JOIN_TIMEOUT, log_join).await else {
                tracing::warn!("Executor log actor join timed out. Dropping the actor.");
                return;
            };

            match join_result {
                Ok(()) => {
                    tracing::info!("Executor log actor stopped.");
                }
                Err(e) => {
                    tracing::error!(error = ? e, "Executor log actor exited on panic.");
                    self.shutdown_handle.shut_down_fatally();
                }
            }
        };

        self.report_tracker.close();
        let join_reports = async {
            const REPORT_JOIN_TIMEOUT: Duration = Duration::from_secs(5);

            if timeout(REPORT_JOIN_TIMEOUT, self.report_tracker.wait())
                .await
                .is_err()
            {
                tracing::warn!(
                    num_reports = self.report_tracker.len(),
                    "Task outcome reports timed out. Dropping the reports."
                );
            }
        };

        tokio::join!(join_liveness_actor, join_log_actor, join_reports);

        // yscope-linter: allow(errors-doc-opaque): the main loops' result, documented under
        // `Forwarded from values`
        result
    }
}

/// The state shared by the runtime's concurrent main loops, each of which runs one task at a time.
///
/// # Type Parameters
///
/// * `SchedulerClientType` - Concrete [`SchedulerClient`] the main loops pull task assignments
///   from.
/// * `StorageClientType` - Concrete [`StorageClient`] used to register task instances and report
///   their outcome.
struct TaskRunner<
    SchedulerClientType: SchedulerClient + Clone + 'static,
    StorageClientType: StorageClient + Clone + 'static,
> {
    em_id: ExecutionManagerId,
    resource_group_id: Option<ResourceGroupId>,
    scheduler_client: SchedulerClientType,
    storage_client: StorageClientType,
    process_pool: ProcessPool,
    session_tracker: SessionTracker,
    liveness_handle: LivenessHandle,
    scheduler_poll_wait_ms: u64,
    prev_assignments: Mutex<VecDeque<TaskAssignmentRecord>>,
    dispatch_tracker: TaskTracker,
    report_tracker: TaskTracker,
    shutdown_handle: ShutdownHandle,
}

impl<
    SchedulerClientType: SchedulerClient + Clone + 'static,
    StorageClientType: StorageClient + Clone + 'static,
> TaskRunner<SchedulerClientType, StorageClientType>
{
    /// Runs one main loop per executor. As soon as one exits, the runtime is cancelled, and the
    /// others finish the tasks they are running.
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * [`Self::main_loop`]'s error, from the first main loop that returns one.
    async fn run_main_loops(self: &Arc<Self>) -> Result<(), RuntimeError> {
        let mut main_loops = JoinSet::new();
        for _ in 0..self.process_pool.get_num_executors().get() {
            main_loops.spawn(Arc::clone(self).main_loop());
        }

        let mut result = Ok(());
        while let Some(join_result) = main_loops.join_next().await {
            match join_result {
                Ok(main_loop_result) => {
                    self.shutdown_handle.shut_down_gracefully();
                    result = result.and(main_loop_result);
                }
                Err(e) => {
                    tracing::error!(error = ? e, "Runtime main loop exited on panic.");
                    self.shutdown_handle.shut_down_fatally();
                }
            }
        }
        // yscope-linter: allow(errors-doc-opaque): the first main loop's error, documented under
        // `Forwarded from values`
        result
    }

    /// Iterates the main loop. Each iteration pulls a task assignment from the scheduler and runs
    /// it through the local pipeline. Returns when the runtime is cancelled or a fatal error
    /// occurs.
    ///
    /// # Returns
    ///
    /// `Ok(())` when the loop exits cleanly because the runtime was cancelled.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::register_task_instance`]'s errors.
    /// * [`ProcessPool::execute`]'s errors, wrapped in [`RuntimeError::ProcessPool`].
    async fn main_loop(self: Arc<Self>) -> Result<(), RuntimeError> {
        loop {
            let dispatch_token = self.dispatch_tracker.token();
            let response = tokio::select! {
                biased;
                () = self.shutdown_handle.cancelled() => return Ok(()),
                result = self.poll_scheduler() => {
                    match result {
                        Ok(response) => response,
                        Err(e) => {
                            tracing::warn!(err = ? e, "Scheduler returned an error. Retrying.");
                            continue;
                        }
                    }
                }
            };

            tracing::info!(
                bundle_session = response.task_assignment.session_id,
                job_id = ? response.task_assignment.job_id,
                task_id = ? response.task_assignment.task_id,
                "Received a new task assignment from the scheduler."
            );

            let current_session = self.session_tracker.current();
            if response.task_assignment.session_id < current_session {
                tracing::warn!(
                    bundle_session = response.task_assignment.session_id,
                    current_session,
                    job_id = ? response.task_assignment.job_id,
                    task_id = ? response.task_assignment.task_id,
                    "Dropping stale task assignment from the scheduler."
                );
                self.mark_consume(&response);
                continue;
            }
            if response.task_assignment.session_id > current_session {
                tracing::info!(
                    new_session = response.task_assignment.session_id,
                    "Observed a newer session via the scheduler. Refreshing liveness."
                );
                self.liveness_handle.refresh().await;
            }

            let Some(execution_context) = self.register_task_instance(response).await? else {
                continue;
            };
            drop(dispatch_token);
            let task_instance_id = execution_context.task_instance_id;

            let hard_timeout =
                Duration::from_millis(execution_context.timeout_policy.hard_timeout_ms);
            let request = ExecuteRequest {
                job_id: response.task_assignment.job_id,
                task_id: response.task_assignment.task_id,
                resource_group_id: response.task_assignment.resource_group_id,
                ctx: execution_context,
            };
            let outcome = self
                .process_pool
                .execute(request, hard_timeout)
                .await
                .inspect_err(|err| {
                    tracing::error!(
                        err = ? err,
                        job_id = ? response.task_assignment.job_id,
                        task_id = ? response.task_assignment.task_id,
                        "Process pool failed to dispatch task. Bailing out."
                    );
                })?;

            let current_session = self.session_tracker.current();
            if response.task_assignment.session_id < current_session {
                tracing::warn!(
                    bundle_session = response.task_assignment.session_id,
                    current_session,
                    job_id = ? response.task_assignment.job_id,
                    task_id = ? response.task_assignment.task_id,
                    "Dropping stale task assignment's outcome."
                );
                continue;
            }

            // Fire-and-forget the outcome report so the main loop can dispatch the next task
            // without waiting on storage. Errors are logged inside `report_outcome`.
            self.report_tracker.spawn(report_outcome(
                self.storage_client.clone(),
                ReportTarget {
                    em: self.em_id,
                    job: response.task_assignment.job_id,
                    task: response.task_assignment.task_id,
                    task_instance_id,
                    session: response.task_assignment.session_id,
                },
                outcome,
            ));
        }
    }

    /// Polls the scheduler for the next task assignment, acknowledging one consumed assignment
    /// along with the request.
    ///
    /// # Cancel safety
    ///
    /// Dropping the returned future before it is first polled doesn't lose an acknowledgement.
    /// Dropping it later may lose the acknowledgement if the request has not reached the scheduler
    /// yet.
    ///
    /// # Returns
    ///
    /// The scheduler's response on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SchedulerClient::next_task`]'s errors.
    async fn poll_scheduler(&self) -> Result<SchedulerResponse, SchedulerError> {
        let prev_assignment = self.lock_prev_assignments().pop_front();
        self.scheduler_client
            .next_task(
                self.em_id,
                self.resource_group_id,
                prev_assignment,
                self.scheduler_poll_wait_ms,
            )
            .await
    }

    /// Registers a task instance with storage.
    ///
    /// Races the storage call against [`Self::shutdown_handle`]: when it fires, the method returns
    /// `Ok(None)` and the next [`Self::main_loop`] iteration observes the token via its top-level
    /// [`tokio::select!`] and exits.
    ///
    /// # Returns
    ///
    /// * `Ok(Some(execution_context))` if storage accepted the registration.
    /// * `Ok(None)` if:
    ///   * The assignment is stale: either from a stale cache session or the task has already in a
    ///     terminal state.
    ///   * The runtime is cancelled.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`RuntimeError::StorageResponse`] if storage client returns an error that cannot be
    ///   handled by the runtime.
    async fn register_task_instance(
        &self,
        response: SchedulerResponse,
    ) -> Result<Option<ExecutionContext>, RuntimeError> {
        let register_result = tokio::select! {
            biased;
            () = self.shutdown_handle.cancelled() => return Ok(None),
            result = self.storage_client.register_task_instance(
                response.task_assignment.job_id,
                response.task_assignment.task_id,
                self.em_id,
                response.task_assignment.session_id,
            ) => result,
        };

        match register_result {
            Ok(execution_context) => {
                self.mark_consume(&response);
                Ok(Some(execution_context))
            }
            Err(err) => match &err {
                StorageResponseError::StaleSession(message) => {
                    tracing::warn!(
                        bundle_session = response.task_assignment.session_id,
                        error = % message,
                        job_id = ? response.task_assignment.job_id,
                        task_id = ? response.task_assignment.task_id,
                        "Storage rejected task registration as stale. Dropping the assignment."
                    );
                    self.liveness_handle.refresh().await;
                    self.mark_consume(&response);
                    Ok(None)
                }
                StorageResponseError::CacheStale(_) => {
                    tracing::warn!(
                        err = % err,
                        job_id = ? response.task_assignment.job_id,
                        task_id = ? response.task_assignment.task_id,
                        "Storage rejected task registration. Dropping the assignment."
                    );
                    self.mark_consume(&response);
                    Ok(None)
                }
                _ => {
                    tracing::error!(
                        err = % err,
                        job_id = ? response.task_assignment.job_id,
                        task_id = ? response.task_assignment.task_id,
                        "Storage client returns an error. Bailing out."
                    );
                    Err(RuntimeError::StorageResponse(err))
                }
            },
        }
    }

    /// Records `response`'s assignment as consumed, queueing it to be acknowledged to the scheduler
    /// on the next [`SchedulerClient::next_task`] poll of any main loop, or at shutdown if no loop
    /// polls again.
    fn mark_consume(&self, response: &SchedulerResponse) {
        self.lock_prev_assignments()
            .push_back(TaskAssignmentRecord::new(
                response.task_assignment.id,
                response.scheduler_id,
            ));
    }

    /// Waits until no main loop is polling the scheduler or registering a task instance, then takes
    /// the consumed assignments that are not yet acknowledged to the scheduler.
    ///
    /// The runtime must be cancelled first. The main loops then consume no further assignment, even
    /// if they are still running tasks.
    ///
    /// # Returns
    ///
    /// The records of the consumed assignments.
    async fn drain_prev_assignments(&self) -> Vec<TaskAssignmentRecord> {
        self.dispatch_tracker.close();
        self.dispatch_tracker.wait().await;
        std::mem::take(&mut *self.lock_prev_assignments()).into()
    }

    /// # Returns
    ///
    /// A guard over the consumed assignments that are not yet acknowledged to the scheduler.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    fn lock_prev_assignments(&self) -> MutexGuard<'_, VecDeque<TaskAssignmentRecord>> {
        self.prev_assignments
            .lock()
            .expect("previous assignments lock should not be poisoned")
    }
}

/// Identifies a single task-instance attempt that an outcome report belongs to.
#[derive(Debug, Clone, Copy)]
struct ReportTarget {
    em: ExecutionManagerId,
    job: JobId,
    task: TaskId,
    task_instance_id: TaskInstanceId,
    session: SessionId,
}

/// A task outcome prepared for transmission to storage. Splits the storage API's two reporting
/// endpoints (success / failure) and carries their payloads.
#[derive(Debug)]
enum Report {
    Success(TaskSuccessOutcome),
    Failure(String),
}

impl Report {
    /// # Returns
    ///
    /// The constructed report from the task executor's outcome.
    fn from_outcome(outcome: Outcome, target: ReportTarget) -> Self {
        match outcome {
            Outcome::Success {
                outputs,
                children,
                elapsed_us,
            } => {
                let outcome = match TaskSuccessOutcome::new(target.task, outputs, children) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        tracing::warn!(
                            job_id = ? target.job,
                            task_id = ? target.task,
                            error = ? error,
                            "Task returned an invalid success outcome."
                        );
                        return Self::Failure(format!("invalid success payload: {error}"));
                    }
                };
                tracing::info!(
                    job_id = ? target.job,
                    task_id = ? target.task,
                    elapsed_us,
                    "Task completed successfully."
                );
                Self::Success(outcome)
            }
            Outcome::InTaskFailure { error, elapsed_us } => {
                tracing::info!(
                    job_id = ? target.job,
                    task_id = ? target.task,
                    elapsed_us,
                    "Task reported an in-task failure."
                );
                Self::Failure(format!(
                    "in-task failure: {}",
                    String::from_utf8_lossy(&error)
                ))
            }
            Outcome::InvalidResponse { message } => {
                tracing::warn!(
                    job_id = ? target.job,
                    task_id = ? target.task,
                    message = % message,
                    "Task executor returned an invalid response."
                );
                Self::Failure(format!("invalid executor response: {message}"))
            }
            Outcome::Timeout { hard_timeout } => {
                tracing::warn!(
                    job_id = ? target.job,
                    task_id = ? target.task,
                    hard_timeout_ms = ? hard_timeout.as_millis(),
                    "Task hit the hard timeout."
                );
                Self::Failure(format!(
                    "hard timeout ({} ms) exceeded",
                    hard_timeout.as_millis()
                ))
            }
            Outcome::ExecutorCrash { exit_status } => {
                tracing::warn!(
                    job_id = ? target.job,
                    task_id = ? target.task,
                    exit_status = ? exit_status,
                    "Task executor crashed."
                );
                Self::Failure(format!("executor crashed (exit_status = {exit_status:?})"))
            }
        }
    }

    /// Sends the report to storage, reporting an oversized success as a task failure instead.
    ///
    /// # Type Parameters
    ///
    /// * `StorageClientType` - Concrete [`StorageClient`] the report is sent through.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`StorageClient::report_task_success`]'s errors, except
    ///   [`StorageResponseError::ReportTooLarge`], which it reports as a task failure instead.
    /// * [`StorageClient::report_task_failure`]'s errors.
    async fn send<StorageClientType: StorageClient>(
        self,
        storage_client: &StorageClientType,
        target: ReportTarget,
    ) -> Result<(), StorageResponseError> {
        let ReportTarget {
            em,
            job,
            task,
            task_instance_id,
            session,
        } = target;
        match self {
            Self::Success(outcome) => {
                match storage_client
                    .report_task_success(job, task, task_instance_id, em, session, outcome)
                    .await
                {
                    Err(error @ StorageResponseError::ReportTooLarge { .. }) => {
                        storage_client
                            .report_task_failure(
                                job,
                                task,
                                task_instance_id,
                                em,
                                session,
                                format!("invalid success payload: {error}"),
                            )
                            .await
                    }
                    result => result,
                }
            }
            Self::Failure(message) => {
                storage_client
                    .report_task_failure(job, task, task_instance_id, em, session, message)
                    .await
            }
        }
    }
}

/// Reports a single task outcome to storage. Designed to run as a background task spawned by
/// [`TaskRunner::main_loop`] so reporting overlaps with the next round of task dispatching; errors
/// are logged rather than propagated.
///
/// # Type Parameters
///
/// * `StorageClientType` - Concrete [`StorageClient`] the report is sent through.
async fn report_outcome<StorageClientType: StorageClient + 'static>(
    storage_client: StorageClientType,
    target: ReportTarget,
    outcome: Outcome,
) {
    let report = Report::from_outcome(outcome, target);
    let _ = report
        .send(&storage_client, target)
        .await
        .inspect_err(|err| {
            tracing::error!(
                err = ? err,
                job_id = ? target.job,
                task_id = ? target.task,
                "Failed to report task outcome to storage. Dropping the report."
            );
        });
}
