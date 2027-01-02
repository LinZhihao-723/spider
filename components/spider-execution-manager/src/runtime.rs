//! Runtime — the execution manager's main loops.

use std::net::Ipv4Addr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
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
use spider_utils::grpc::retry::backoff;
use spider_utils::shutdown::ShutdownGuard;
use spider_utils::shutdown::ShutdownHandle;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio::time::timeout;
use tokio_util::sync::DropGuard;
use tokio_util::task::TaskTracker;

use crate::ahead::AheadFetcher;
use crate::ahead::AheadPlanner;
use crate::ahead::HeldTask;
use crate::ahead::admit_session;
use crate::client::LivenessClient;
use crate::client::LivenessResponseError;
use crate::client::SchedulerClient;
use crate::client::SchedulerResponse;
use crate::client::StorageClient;
use crate::client::StorageResponseError;
use crate::executor_log_collection::{self};
use crate::ledger::RequestLedger;
use crate::liveness::LivenessHandle;
use crate::liveness::{self};
use crate::process_pool::ExecuteRequest;
use crate::process_pool::ExecutorLease;
use crate::process_pool::Outcome;
use crate::process_pool::ProcessPool;
use crate::process_pool::ProcessPoolConfig;
use crate::process_pool::{self};
use crate::shelf::NextTask;
use crate::shelf::PollGuard;
use crate::shelf::TaskShelf;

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

    pub next_task_max_wait: Duration,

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

        let request_ledger = RequestLedger::default();
        let scheduler_heartbeat_client = scheduler_client.clone();
        let scheduler_heartbeat_ledger = request_ledger.clone();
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
                        let progress = scheduler_heartbeat_ledger.progress();
                        match scheduler_heartbeat_client
                            .heartbeat(em_id, num_executors, progress.clone())
                            .await
                        {
                            Ok(()) => scheduler_heartbeat_ledger.acknowledge(&progress),
                            // Will continue to try on the next tick (if the runtime is not
                            // cancelled).
                            Err(e) => tracing::warn!(
                                em_id = ? em_id,
                                error = ? e,
                                "Failed to heartbeat to scheduler."
                            ),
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
                next_task_max_wait: config.next_task_max_wait,
                request_ledger,
                shelf: TaskShelf::default(),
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
        let mut scheduler_heartbeat_join = self.scheduler_heartbeat_join;
        let leave_scheduler = async {
            // Upper bound on how long the shutdown path waits for a silent scheduler, which notices
            // the missing heartbeats by itself.
            const SCHEDULER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

            self.shutdown_handle.cancelled().await;
            let leave = async {
                match (&mut scheduler_heartbeat_join).await {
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
            if timeout(SCHEDULER_SHUTDOWN_TIMEOUT, leave).await.is_err() {
                tracing::warn!("Scheduler gave no answer to the shutdown notification.");
                scheduler_heartbeat_join.abort();
            }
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
    next_task_max_wait: Duration,
    request_ledger: RequestLedger,
    shelf: TaskShelf,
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

    /// Iterates the main loop of one executor. Each iteration takes the task that already waits in
    /// the executor, or else one that was fetched ahead, or else pulls a task assignment from the
    /// scheduler, and runs it through the local pipeline. Returns when the runtime is cancelled or
    /// a fatal error occurs.
    ///
    /// # Returns
    ///
    /// `Ok(())` when the loop exits cleanly because the runtime was cancelled.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::next_task`]'s errors.
    /// * [`ProcessPool::lease`]'s errors, wrapped in [`RuntimeError::ProcessPool`].
    /// * [`ExecutorLease::send`]'s errors, wrapped in [`RuntimeError::ProcessPool`].
    /// * [`ExecutorLease::receive`]'s errors, wrapped in [`RuntimeError::ProcessPool`].
    ///
    /// # Panics
    ///
    /// Never: the semaphore for reports with maps is never closed.
    async fn main_loop(self: Arc<Self>) -> Result<(), RuntimeError> {
        let ahead_planner = Arc::new(Mutex::new(AheadPlanner::new(self.next_task_max_wait)));

        // Its only permit belongs to the executor's report with aggregator maps that has no answer
        // yet.
        let map_report_slot = Arc::new(Semaphore::new(1));

        let mut num_failed_polls = 0;
        let mut waiting_task = None;
        loop {
            let (task, mut executor) = if let Some(waiting_task) = waiting_task.take() {
                waiting_task
            } else {
                if self.shutdown_handle.is_cancelled() {
                    return Ok(());
                }
                let Some(started_task) = self.next_task(&mut num_failed_polls).await? else {
                    continue;
                };
                let mut executor = self.process_pool.lease().await.inspect_err(|err| {
                    tracing::error!(err = ? err, "Process pool has no executor. Bailing out.");
                })?;
                (send_task(&mut executor, started_task).await?, executor)
            };
            let SentTask {
                response,
                task_instance_id,
                hard_timeout,
            } = task;
            let started_at = Instant::now();
            let next_task = self.take_brief_task(response.task_assignment.job_id, &ahead_planner);
            let fetch = self.fetch_ahead(response.task_assignment.job_id, &ahead_planner);
            let next_task = match next_task {
                Some(next_task) => Some(send_task(&mut executor, next_task).await?),
                None => None,
            };
            let outcome = executor.receive(hard_timeout).await.inspect_err(|err| {
                tracing::error!(
                    err = ? err,
                    job_id = ? response.task_assignment.job_id,
                    task_id = ? response.task_assignment.task_id,
                    "Process pool failed to dispatch task. Bailing out."
                );
            })?;
            drop(fetch);
            lock(&ahead_planner).record(response.task_assignment.job_id, started_at.elapsed());
            waiting_task = next_task.map(|next_task| (next_task, executor));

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

            let target = ReportTarget {
                em: self.em_id,
                job: response.task_assignment.job_id,
                task: response.task_assignment.task_id,
                task_instance_id,
                session: response.task_assignment.session_id,
            };
            let map_report_permit = if outcome.has_aggregator_maps() {
                let permit = tokio::select! {
                    biased;
                    permit = Arc::clone(&map_report_slot).acquire_owned() => permit,
                    () = self.shutdown_handle.cancelled() => {
                        tracing::warn!(
                            job_id = ? target.job,
                            task_id = ? target.task,
                            "The execution manager is shutting down. Dropping the report."
                        );
                        return Ok(());
                    }
                };
                Some(permit.expect("the semaphore should never be closed"))
            } else {
                None
            };

            // Fire-and-forget the outcome report so the main loop can dispatch the next task
            // without waiting on storage. Errors are logged inside `report_outcome`.
            self.report_tracker.spawn(report_outcome(
                self.storage_client.clone(),
                target,
                outcome,
                self.session_tracker.clone(),
                self.shutdown_handle.clone(),
                map_report_permit,
            ));
        }
    }

    /// # Returns
    ///
    /// A held task of the job `job_id` that can wait in the executor while another one runs, or
    /// [`None`] if there is none, or if the job's tasks aren't short.
    fn take_brief_task(
        &self,
        job_id: JobId,
        ahead_planner: &Mutex<AheadPlanner>,
    ) -> Option<(SchedulerResponse, ExecutionContext)> {
        let has_brief_tasks = lock(ahead_planner).has_brief_tasks(job_id);
        has_brief_tasks
            .then(|| self.shelf.take_of_job(job_id))
            .flatten()
            .and_then(HeldTask::start)
    }

    /// # Returns
    ///
    /// A guard that stops the fetch when dropped, unless the scheduler was already asked.
    fn fetch_ahead(
        &self,
        job_id: JobId,
        ahead_planner: &Arc<Mutex<AheadPlanner>>,
    ) -> Option<DropGuard> {
        let plan = lock(ahead_planner).plan(job_id)?;
        let fetcher = AheadFetcher {
            job_id,
            em_id: self.em_id,
            resource_group_id: self.resource_group_id,
            num_executors: self.process_pool.get_num_executors(),
            scheduler_client: self.scheduler_client.clone(),
            storage_client: self.storage_client.clone(),
            session_tracker: self.session_tracker.clone(),
            liveness_handle: self.liveness_handle.clone(),
            request_ledger: self.request_ledger.clone(),
            shelf: self.shelf.clone(),
            planner: Arc::clone(ahead_planner),
            shutdown_handle: self.shutdown_handle.clone(),
        };
        Some(fetcher.spawn(plan, &self.dispatch_tracker))
    }

    async fn next_task(
        &self,
        num_failed_polls: &mut usize,
    ) -> Result<Option<(SchedulerResponse, ExecutionContext)>, RuntimeError> {
        let _dispatch_token = self.dispatch_tracker.token();
        let next = tokio::select! {
            biased;
            () = self.shutdown_handle.cancelled() => return Ok(None),
            next = self.shelf.next() => next?,
        };
        match next {
            NextTask::Held(held) => Ok(held.start()),
            NextTask::Poll(guard) => self.poll_scheduler(guard, num_failed_polls).await,
        }
    }

    async fn poll_scheduler(
        &self,
        guard: PollGuard,
        num_failed_polls: &mut usize,
    ) -> Result<Option<(SchedulerResponse, ExecutionContext)>, RuntimeError> {
        let (request, progress) = self.request_ledger.begin_request();
        let result = tokio::select! {
            biased;
            () = self.shutdown_handle.cancelled() => return Ok(None),
            result = self.scheduler_client.next_task(
                self.em_id,
                self.resource_group_id,
                self.process_pool.get_num_executors(),
                progress.clone(),
                self.scheduler_poll_wait_ms,
            ) => result,
        };
        drop(guard);
        let response = match result {
            Ok(response) => {
                *num_failed_polls = 0;
                self.request_ledger.acknowledge(&progress);
                response
            }
            Err(e) => {
                tracing::warn!(err = ? e, "Scheduler returned an error. Retrying.");
                self.request_ledger.end_request(request, None);
                if let Some(num_repeats) = num_failed_polls.checked_sub(1) {
                    tokio::select! {
                        () = self.shutdown_handle.cancelled() => {}
                        () = tokio::time::sleep(backoff(num_repeats, MAX_BACKOFF)) => {}
                    }
                }
                *num_failed_polls += 1;
                return Ok(None);
            }
        };

        tracing::info!(
            bundle_session = response.task_assignment.session_id,
            job_id = ? response.task_assignment.job_id,
            task_id = ? response.task_assignment.task_id,
            "Received a new task assignment from the scheduler."
        );

        if !admit_session(&response, &self.session_tracker, &self.liveness_handle) {
            self.request_ledger.end_request(request, Some(&response));
            return Ok(None);
        }
        Ok(self
            .register_task_instance(request, response)
            .await?
            .map(|execution_context| (response, execution_context)))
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
        request: u64,
        response: SchedulerResponse,
    ) -> Result<Option<ExecutionContext>, RuntimeError> {
        let mut num_repeats = 0;
        let register_result = loop {
            let result = tokio::select! {
                biased;
                () = self.shutdown_handle.cancelled() => return Ok(None),
                result = self.storage_client.register_task_instance(
                    response.task_assignment.job_id,
                    response.task_assignment.task_id,
                    self.em_id,
                    response.task_assignment.session_id,
                ) => result,
            };
            let Err(StorageResponseError::Transport(message)) = result else {
                break result;
            };
            tracing::warn!(
                err = % message,
                job_id = ? response.task_assignment.job_id,
                task_id = ? response.task_assignment.task_id,
                num_repeats,
                "Storage gave no answer to a task registration. Retrying."
            );
            tokio::select! {
                biased;
                () = self.shutdown_handle.cancelled() => return Ok(None),
                () = tokio::time::sleep(backoff(num_repeats, MAX_BACKOFF)) => {}
            }
            num_repeats += 1;
        };

        match register_result {
            Ok(execution_context) => {
                self.request_ledger.end_request(request, Some(&response));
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
                    self.liveness_handle.refresh();
                    self.request_ledger.end_request(request, Some(&response));
                    Ok(None)
                }
                StorageResponseError::CacheStale(_) if num_repeats == 0 => {
                    tracing::warn!(
                        err = % err,
                        job_id = ? response.task_assignment.job_id,
                        task_id = ? response.task_assignment.task_id,
                        "Storage rejected task registration. Dropping the assignment."
                    );
                    self.request_ledger.end_request(request, Some(&response));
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

    /// Waits until no main loop is polling the scheduler or registering a task instance, and
    /// nothing is being fetched ahead.
    ///
    /// The runtime must be cancelled first. The main loops then consume no further assignment, even
    /// if they are still running tasks.
    ///
    /// # Returns
    ///
    /// The records of the consumed assignments that are not yet acknowledged to the scheduler.
    async fn drain_prev_assignments(&self) -> Vec<TaskAssignmentRecord> {
        self.dispatch_tracker.close();
        self.dispatch_tracker.wait().await;
        self.request_ledger.progress().prev_assignments
    }
}

/// A task that an executor got.
struct SentTask {
    response: SchedulerResponse,
    task_instance_id: TaskInstanceId,
    hard_timeout: Duration,
}

/// Sends a started task to `executor`.
///
/// # Returns
///
/// What is needed to wait for the task's outcome and to report it on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`ExecutorLease::send`]'s errors.
async fn send_task(
    executor: &mut ExecutorLease<'_>,
    (response, execution_context): (SchedulerResponse, ExecutionContext),
) -> Result<SentTask, process_pool::InternalError> {
    let assignment = &response.task_assignment;
    let task_instance_id = execution_context.task_instance_id;
    let hard_timeout = Duration::from_millis(execution_context.timeout_policy.hard_timeout_ms);
    let request = ExecuteRequest {
        job_id: assignment.job_id,
        task_id: assignment.task_id,
        resource_group_id: assignment.resource_group_id,
        ctx: execution_context,
    };
    executor.send(request).await.inspect_err(|err| {
        tracing::error!(
            err = ? err,
            job_id = ? assignment.job_id,
            task_id = ? assignment.task_id,
            "Process pool failed to dispatch task. Bailing out."
        );
    })?;
    Ok(SentTask {
        response,
        task_instance_id,
        hard_timeout,
    })
}

fn lock(ahead_planner: &Mutex<AheadPlanner>) -> std::sync::MutexGuard<'_, AheadPlanner> {
    ahead_planner.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The longest delay before a request without an answer from storage is repeated.
pub(crate) const MAX_BACKOFF: Duration = Duration::from_secs(1);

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
                aggregator_updates,
                aggregator_maps,
                elapsed_us,
            } => {
                let outcome = match TaskSuccessOutcome::new(
                    target.task,
                    outputs,
                    children,
                    aggregator_updates,
                    aggregator_maps,
                ) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        tracing::warn!(
                            job_id = ? target.job,
                            task_id = ? target.task,
                            error = ? error,
                            "Task returned an invalid success outcome."
                        );
                        return Self::invalid_success(&error);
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

    /// # Returns
    ///
    /// The report of a task failure for a success that can't be reported because of `error`.
    fn invalid_success(error: &impl std::fmt::Display) -> Self {
        Self::Failure(format!("invalid success payload: {error}"))
    }

    /// Sends the report to storage once.
    ///
    /// # Type Parameters
    ///
    /// * `StorageClientType` - Concrete [`StorageClient`] the report is sent through.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`StorageClient::report_task_success`]'s errors.
    /// * [`StorageClient::report_task_failure`]'s errors.
    async fn send<StorageClientType: StorageClient>(
        &self,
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
                storage_client
                    .report_task_success(job, task, task_instance_id, em, session, outcome.clone())
                    .await
            }
            Self::Failure(message) => {
                storage_client
                    .report_task_failure(job, task, task_instance_id, em, session, message.clone())
                    .await
            }
        }
    }

    /// Sends the report to storage until storage gives a definite answer, or until no answer
    /// matters any more. An oversized success is reported as a task failure instead.
    ///
    /// Repeating is safe: storage answers a report that it has already processed as stale.
    ///
    /// # Type Parameters
    ///
    /// * `StorageClientType` - Concrete [`StorageClient`] the report is sent through.
    ///
    /// # Returns
    ///
    /// Why the report isn't sent any more.
    async fn send_until_answered<StorageClientType: StorageClient>(
        mut self,
        storage_client: &StorageClientType,
        target: ReportTarget,
        session_tracker: &SessionTracker,
        shutdown_handle: &ShutdownHandle,
    ) -> ReportEnd {
        let mut num_repeats = 0;
        loop {
            let result = tokio::select! {
                biased;
                () = wait_for_newer_session(session_tracker, target.session) => {
                    return ReportEnd::SessionEnded;
                }
                result = self.send(storage_client, target) => result,
            };
            let error = match result {
                Ok(()) => return ReportEnd::Accepted,
                Err(error @ StorageResponseError::ReportTooLarge { .. })
                    if matches!(self, Self::Success(_)) =>
                {
                    self = Self::invalid_success(&error);
                    continue;
                }
                Err(
                    StorageResponseError::StaleSession(_) | StorageResponseError::CacheStale(_),
                ) if num_repeats > 0 => return ReportEnd::StaleAfterRepeat,
                Err(
                    error @ (StorageResponseError::Transport(_) | StorageResponseError::Busy(_)),
                ) => error,
                Err(error) => return ReportEnd::Rejected(error),
            };

            tracing::warn!(
                err = % error,
                job_id = ? target.job,
                task_id = ? target.task,
                task_instance_id = target.task_instance_id,
                num_repeats,
                "Storage gave no definite answer to a report. Repeating it."
            );
            tokio::select! {
                biased;
                () = shutdown_handle.cancelled() => return ReportEnd::ShutDown,
                () = wait_for_newer_session(session_tracker, target.session) => {
                    return ReportEnd::SessionEnded;
                }
                () = tokio::time::sleep(backoff(num_repeats, MAX_BACKOFF)) => {}
            }
            num_repeats += 1;
        }
    }
}

/// Why a report isn't sent any more.
#[derive(Debug)]
enum ReportEnd {
    Accepted,

    /// Storage has already processed the report, or doesn't need it any more.
    StaleAfterRepeat,

    Rejected(StorageResponseError),

    /// The session of the task instance is over, and the instance with it.
    SessionEnded,

    ShutDown,
}

/// Waits until the current session is newer than `session`.
async fn wait_for_newer_session(session_tracker: &SessionTracker, session: SessionId) {
    const POLL_INTERVAL: Duration = Duration::from_millis(100);

    while session_tracker.current() <= session {
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Reports a single task outcome to storage. Designed to run as a detached background task spawned
/// by [`TaskRunner::main_loop`] so reporting overlaps with the next round of task dispatching;
/// errors are logged rather than propagated.
///
/// `_map_report_permit` is held until the report isn't sent any more.
///
/// # Type Parameters
///
/// * `StorageClientType` - Concrete [`StorageClient`] the report is sent through.
async fn report_outcome<StorageClientType: StorageClient + 'static>(
    storage_client: StorageClientType,
    target: ReportTarget,
    outcome: Outcome,
    session_tracker: SessionTracker,
    shutdown_handle: ShutdownHandle,
    _map_report_permit: Option<OwnedSemaphorePermit>,
) {
    let end = Report::from_outcome(outcome, target)
        .send_until_answered(&storage_client, target, &session_tracker, &shutdown_handle)
        .await;
    match end {
        ReportEnd::Accepted => {}
        ReportEnd::StaleAfterRepeat => {
            tracing::info!(
                job_id = ? target.job,
                task_id = ? target.task,
                task_instance_id = target.task_instance_id,
                "The repeated report is stale. Storage has processed it or doesn't need it."
            );
        }
        ReportEnd::Rejected(err) => {
            tracing::error!(
                err = ? err,
                job_id = ? target.job,
                task_id = ? target.task,
                "Failed to report task outcome to storage. Dropping the report."
            );
        }
        ReportEnd::SessionEnded | ReportEnd::ShutDown => {
            tracing::warn!(
                reason = ? end,
                job_id = ? target.job,
                task_id = ? target.task,
                task_instance_id = target.task_instance_id,
                "Dropping the report without an answer from storage."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use spider_core::task::TaskState;

    use super::*;

    const SESSION: SessionId = 5;

    /// What the mock does with a report.
    enum Reaction {
        Answer(Result<(), StorageResponseError>),
        Hang,
    }

    /// Answers reports with `reactions`, then with success, or with a lost connection.
    #[derive(Default)]
    struct ScriptedStorage {
        reactions: Mutex<VecDeque<Reaction>>,
        is_always_lost: bool,

        /// The outcome of each report, or the message of a failure.
        reports: Mutex<Vec<Result<TaskSuccessOutcome, String>>>,
    }

    impl ScriptedStorage {
        fn new(reactions: impl IntoIterator<Item = Reaction>) -> Self {
            Self {
                reactions: Mutex::new(reactions.into_iter().collect()),
                ..Self::default()
            }
        }

        fn num_reports(&self) -> usize {
            self.reports.lock().expect("lock poisoned").len()
        }

        async fn react(
            &self,
            report: Result<TaskSuccessOutcome, String>,
        ) -> Result<(), StorageResponseError> {
            self.reports.lock().expect("lock poisoned").push(report);
            let reaction = self.reactions.lock().expect("lock poisoned").pop_front();
            match reaction {
                Some(Reaction::Answer(answer)) => answer,
                Some(Reaction::Hang) => std::future::pending().await,
                None if self.is_always_lost => Err(lost()),
                None => Ok(()),
            }
        }
    }

    #[async_trait]
    impl StorageClient for ScriptedStorage {
        async fn register_task_instance(
            &self,
            _job_id: JobId,
            _task_id: TaskId,
            _em_id: ExecutionManagerId,
            _session_id: SessionId,
        ) -> Result<ExecutionContext, StorageResponseError> {
            unreachable!("reports register nothing")
        }

        async fn hold_task_instance(
            &self,
            _job_id: JobId,
            _task_index: spider_core::task::TaskIndex,
            _em_id: ExecutionManagerId,
            _session_id: SessionId,
            _max_wait: Duration,
        ) -> Result<(ExecutionContext, crate::client::TaskHold), StorageResponseError> {
            unreachable!("reports hold nothing")
        }

        async fn report_task_success(
            &self,
            _job_id: JobId,
            _task_id: TaskId,
            task_instance_id: TaskInstanceId,
            _em_id: ExecutionManagerId,
            session_id: SessionId,
            outcome: TaskSuccessOutcome,
        ) -> Result<(), StorageResponseError> {
            assert_eq!((task_instance_id, session_id), (13, SESSION));
            self.react(Ok(outcome)).await
        }

        async fn report_task_failure(
            &self,
            _job_id: JobId,
            _task_id: TaskId,
            task_instance_id: TaskInstanceId,
            _em_id: ExecutionManagerId,
            session_id: SessionId,
            error_message: String,
        ) -> Result<(), StorageResponseError> {
            assert_eq!((task_instance_id, session_id), (13, SESSION));
            self.react(Err(error_message)).await
        }
    }

    fn lost() -> StorageResponseError {
        StorageResponseError::Transport("connection lost".to_owned())
    }

    fn busy() -> StorageResponseError {
        StorageResponseError::Busy("no memory for reports".to_owned())
    }

    fn stale() -> StorageResponseError {
        StorageResponseError::CacheStale(format!("already {:?}", TaskState::Succeeded))
    }

    fn create_outcome() -> TaskSuccessOutcome {
        TaskSuccessOutcome::Regular {
            serialized_outputs: vec![1],
            children: Vec::new(),
            serialized_aggregator_updates: vec![2],
            serialized_aggregator_maps: vec![3],
        }
    }

    async fn send(
        storage: &ScriptedStorage,
        report: Report,
        session_tracker: &SessionTracker,
        shutdown_handle: &ShutdownHandle,
    ) -> ReportEnd {
        let target = ReportTarget {
            em: ExecutionManagerId::random(),
            job: JobId::random(),
            task: TaskId::Index(0),
            task_instance_id: 13,
            session: SESSION,
        };
        report
            .send_until_answered(storage, target, session_tracker, shutdown_handle)
            .await
    }

    async fn send_undisturbed(storage: &ScriptedStorage, report: Report) -> ReportEnd {
        send(
            storage,
            report,
            &SessionTracker::new(SESSION),
            &ShutdownHandle::new(),
        )
        .await
    }

    #[tokio::test(start_paused = true)]
    async fn a_report_without_a_definite_answer_is_repeated_unchanged() {
        const NUM_REPEATS: usize = 1000;

        for is_success in [true, false] {
            let storage =
                ScriptedStorage::new((0..NUM_REPEATS).map(|index| {
                    Reaction::Answer(Err(if index % 2 == 0 { lost() } else { busy() }))
                }));
            let (report, expected) = if is_success {
                (Report::Success(create_outcome()), Ok(create_outcome()))
            } else {
                (
                    Report::Failure("failure".to_owned()),
                    Err("failure".to_owned()),
                )
            };
            let start = tokio::time::Instant::now();
            let end = send_undisturbed(&storage, report).await;
            assert!(matches!(end, ReportEnd::Accepted), "unexpected end {end:?}");
            assert_eq!(
                *storage.reports.lock().expect("lock poisoned"),
                vec![expected; NUM_REPEATS + 1]
            );
            let elapsed = start.elapsed();
            assert!(
                elapsed > Duration::from_secs(990) && elapsed < Duration::from_secs(1030),
                "the backoff should grow to about a second, but all took {elapsed:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_stale_report_is_an_error_only_at_the_first_attempt() {
        for (first_error, is_stale_session) in [(lost(), false), (busy(), true)] {
            let last_error = if is_stale_session {
                StorageResponseError::StaleSession("6".to_owned())
            } else {
                stale()
            };
            let storage = ScriptedStorage::new([
                Reaction::Answer(Err(first_error)),
                Reaction::Answer(Err(last_error)),
            ]);
            let end = send_undisturbed(&storage, Report::Success(create_outcome())).await;
            assert!(
                matches!(end, ReportEnd::StaleAfterRepeat),
                "unexpected end {end:?}"
            );
            assert_eq!(storage.num_reports(), 2);
        }

        let storage = ScriptedStorage::new([Reaction::Answer(Err(stale()))]);
        let end = send_undisturbed(&storage, Report::Success(create_outcome())).await;
        assert!(
            matches!(
                end,
                ReportEnd::Rejected(StorageResponseError::CacheStale(_))
            ),
            "unexpected end {end:?}"
        );
        assert_eq!(storage.num_reports(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rejected_report_is_not_repeated() {
        for error in [
            StorageResponseError::Server("internal".to_owned()),
            StorageResponseError::InvalidInput("malformed".to_owned()),
        ] {
            let storage =
                ScriptedStorage::new([Reaction::Answer(Err(busy())), Reaction::Answer(Err(error))]);
            let end = send_undisturbed(&storage, Report::Success(create_outcome())).await;
            assert!(
                matches!(end, ReportEnd::Rejected(_)),
                "unexpected end {end:?}"
            );
            assert_eq!(storage.num_reports(), 2);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_failure_for_an_oversized_report_is_repeated_too() {
        let too_large = || StorageResponseError::ReportTooLarge { size: 2, limit: 1 };
        let storage = ScriptedStorage::new([
            Reaction::Answer(Err(too_large())),
            Reaction::Answer(Err(lost())),
        ]);
        let end = send_undisturbed(&storage, Report::Success(create_outcome())).await;
        assert!(matches!(end, ReportEnd::Accepted), "unexpected end {end:?}");
        let failure = Err(format!("invalid success payload: {}", too_large()));
        assert_eq!(
            *storage.reports.lock().expect("lock poisoned"),
            [Ok(create_outcome()), failure.clone(), failure]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn repeats_end_with_the_execution_manager() {
        let storage = ScriptedStorage {
            is_always_lost: true,
            ..ScriptedStorage::default()
        };
        let session_tracker = SessionTracker::new(SESSION);
        let shutdown_handle = ShutdownHandle::new();
        let (end, num_reports) = tokio::join!(
            send(
                &storage,
                Report::Success(create_outcome()),
                &session_tracker,
                &shutdown_handle
            ),
            async {
                tokio::time::sleep(Duration::from_secs(20)).await;
                shutdown_handle.shut_down_gracefully();
                storage.num_reports()
            }
        );
        assert!(matches!(end, ReportEnd::ShutDown), "unexpected end {end:?}");
        assert!(num_reports > 10);
        assert_eq!(storage.num_reports(), num_reports);
    }

    #[tokio::test(start_paused = true)]
    async fn an_answer_that_is_under_way_at_the_shutdown_counts() {
        let storage = ScriptedStorage::default();
        let shutdown_handle = ShutdownHandle::new();
        shutdown_handle.shut_down_gracefully();
        let end = send(
            &storage,
            Report::Success(create_outcome()),
            &SessionTracker::new(SESSION),
            &shutdown_handle,
        )
        .await;
        assert!(matches!(end, ReportEnd::Accepted), "unexpected end {end:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn repeats_end_with_the_session_even_if_storage_never_answers() {
        for reactions in [vec![Reaction::Hang], Vec::new()] {
            let storage = ScriptedStorage {
                is_always_lost: true,
                ..ScriptedStorage::new(reactions)
            };
            let session_tracker = SessionTracker::new(SESSION);
            let shutdown_handle = ShutdownHandle::new();
            let start = tokio::time::Instant::now();
            let (end, ()) = tokio::join!(
                send(
                    &storage,
                    Report::Success(create_outcome()),
                    &session_tracker,
                    &shutdown_handle
                ),
                async {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    assert!(session_tracker.try_advance(SESSION + 1));
                }
            );
            assert!(
                matches!(end, ReportEnd::SessionEnded),
                "unexpected end {end:?}"
            );
            assert!(start.elapsed() < Duration::from_secs(61));
        }
    }
}
