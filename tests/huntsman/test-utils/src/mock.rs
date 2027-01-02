//! In-process mock implementations of the execution manager's client traits.
//!
//! Each mock is `Clone` (internally `Arc`-backed) so the test body retains an inspection handle
//! while the runtime owns a clone. Response queues let the test drive deterministic call sequences;
//! inboxes record every call so assertions can be made.

use std::collections::VecDeque;
use std::net::IpAddr;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use async_trait::async_trait;
use dashmap::DashSet;
use spider_core::job::submission::ChildJobSubmission;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_execution_manager::client::LivenessClient;
use spider_execution_manager::client::LivenessResponseError;
use spider_execution_manager::client::RegistrationResponse;
use spider_execution_manager::client::SchedulerClient;
use spider_execution_manager::client::SchedulerError;
use spider_execution_manager::client::SchedulerResponse;
use spider_execution_manager::client::StorageClient;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::client::TaskHold;
use spider_execution_manager::client::TaskHoldRevoker;
use tokio::sync::Barrier;
use tokio::sync::Notify;
use tokio::sync::oneshot;
use tokio::time::Instant;

/// Mock [`SchedulerClient`].
#[derive(Clone)]
pub struct MockScheduler {
    inner: Arc<SchedulerInner>,
}

impl MockScheduler {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A fresh scheduler mock with an empty response queue. `next_task` blocks until the test
    /// pushes a response.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SchedulerInner {
                responses: Mutex::new(VecDeque::new()),
                notify: Notify::new(),
                ahead_responses: Mutex::new(VecDeque::new()),
                ahead_call_count: AtomicU64::new(0),
                progress: Mutex::new(RequestProgress::default()),
                is_silent: AtomicBool::new(false),
                call_count: AtomicU64::new(0),
                resource_group_ids: Mutex::new(Vec::new()),
                outstanding: DashSet::new(),
                acknowledgements: Mutex::new(Vec::new()),
                em_ids: DashSet::new(),
                num_executors: DashSet::new(),
                open_requests: AtomicUsize::new(0),
                max_open_requests: AtomicUsize::new(0),
                heartbeat_count: AtomicU64::new(0),
                heartbeat_num_executors: Mutex::new(None),
                heartbeat_delay: Mutex::new(Duration::ZERO),
                em_registered: AtomicBool::new(false),
            }),
        }
    }

    /// Queues `response` for the next pending or future [`SchedulerClient::next_task`] call.
    pub fn push(&self, response: Result<SchedulerResponse, SchedulerError>) {
        lock(&self.inner.responses).push_back(response);
        self.inner.notify.notify_waiters();
    }

    /// Queues `response` for the next [`SchedulerClient::next_task_ahead`] call, which is answered
    /// with no task if there is none.
    pub fn push_ahead(&self, response: SchedulerResponse) {
        lock(&self.inner.ahead_responses).push_back(Ok(response));
    }

    /// Queues `error` for the next [`SchedulerClient::next_task_ahead`] call.
    pub fn push_ahead_error(&self, error: SchedulerError) {
        lock(&self.inner.ahead_responses).push_back(Err(error));
    }

    /// # Returns
    ///
    /// What all calls so far tell about the requests, and the assignments that the last call
    /// carried.
    #[must_use]
    pub fn progress(&self) -> RequestProgress {
        lock(&self.inner.progress).clone()
    }

    /// # Returns
    ///
    /// The number of ended requests according to all calls so far.
    ///
    /// # Panics
    ///
    /// Panics if more requests are open than there were.
    #[must_use]
    pub fn num_ended_requests(&self) -> u64 {
        let requests = self.progress().requests;
        let num_open = u64::try_from(requests.open_requests.len()).expect("too many requests");
        requests
            .num_requests
            .checked_sub(num_open)
            .expect("more open requests than requests")
    }

    /// From now on, answers no heartbeat, shutdown notification or request for a task ahead.
    pub fn fall_silent(&self) {
        self.inner.is_silent.store(true, Ordering::Relaxed);
    }

    async fn answer(&self) {
        if self.inner.is_silent.load(Ordering::Relaxed) {
            std::future::pending::<()>().await;
        }
    }

    /// # Returns
    ///
    /// The distinct numbers of executors passed to `next_task`, `next_task_ahead` and `heartbeat`.
    #[must_use]
    pub fn num_executors(&self) -> Vec<NonZeroUsize> {
        self.inner.num_executors.iter().map(|num| *num).collect()
    }

    /// # Returns
    ///
    /// The number of `next_task_ahead` calls.
    #[must_use]
    pub fn ahead_call_count(&self) -> u64 {
        self.inner.ahead_call_count.load(Ordering::Relaxed)
    }

    /// Makes every subsequent `heartbeat` call take `delay` to register the execution manager.
    pub fn set_heartbeat_delay(&self, delay: Duration) {
        *lock(&self.inner.heartbeat_delay) = delay;
    }

    /// # Returns
    ///
    /// The number of `next_task` calls the scheduler has served (including ones that are still
    /// blocked waiting on the response queue).
    #[must_use]
    pub fn call_count(&self) -> u64 {
        self.inner.call_count.load(Ordering::Relaxed)
    }

    /// # Returns
    ///
    /// The resource group IDs passed to `next_task`.
    #[must_use]
    pub fn resource_group_ids(&self) -> Vec<Option<ResourceGroupId>> {
        lock(&self.inner.resource_group_ids).clone()
    }

    /// # Returns
    ///
    /// A snapshot of the assignment records that have been handed out but not yet checked off by a
    /// `prev_assignments` acknowledgement. An empty snapshot means the runtime has reported every
    /// assignment it was given as consumed.
    #[must_use]
    pub fn outstanding(&self) -> Vec<TaskAssignmentRecord> {
        self.inner.outstanding.iter().map(|r| *r).collect()
    }

    /// # Returns
    ///
    /// The record of every acknowledged assignment, in order of arrival and without repeated ones:
    /// an acknowledgement is sent until a call that carries it is answered.
    #[must_use]
    pub fn acknowledgements(&self) -> Vec<TaskAssignmentRecord> {
        lock(&self.inner.acknowledgements).clone()
    }

    /// # Returns
    ///
    /// The distinct execution manager IDs passed to any call.
    #[must_use]
    pub fn em_ids(&self) -> Vec<ExecutionManagerId> {
        self.inner.em_ids.iter().map(|id| *id).collect()
    }

    /// # Returns
    ///
    /// The number of `next_task` calls that are blocked waiting on the response queue.
    #[must_use]
    pub fn open_requests(&self) -> usize {
        self.inner.open_requests.load(Ordering::SeqCst)
    }

    /// # Returns
    ///
    /// The largest number of `next_task` calls that were open at the same time.
    #[must_use]
    pub fn max_open_requests(&self) -> usize {
        self.inner.max_open_requests.load(Ordering::SeqCst)
    }

    /// # Returns
    ///
    /// The number of `heartbeat` calls observed.
    #[must_use]
    pub fn heartbeat_count(&self) -> u64 {
        self.inner.heartbeat_count.load(Ordering::Relaxed)
    }

    /// # Returns
    ///
    /// The number of executors passed to the latest `heartbeat`, or `None` if there was none.
    #[must_use]
    pub fn heartbeat_num_executors(&self) -> Option<NonZeroUsize> {
        *lock(&self.inner.heartbeat_num_executors)
    }

    /// # Returns
    ///
    /// Whether the execution manager is registered: a heartbeat registers it, and a shutdown
    /// removes it.
    #[must_use]
    pub fn is_em_registered(&self) -> bool {
        self.inner.em_registered.load(Ordering::SeqCst)
    }
}

impl Default for MockScheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SchedulerClient for MockScheduler {
    async fn next_task(
        &self,
        em_id: ExecutionManagerId,
        resource_group_id: Option<ResourceGroupId>,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
        _wait_time_ms: u64,
    ) -> Result<SchedulerResponse, SchedulerError> {
        let _open_request = OpenRequest::new(self.inner.clone());
        self.inner.em_ids.insert(em_id);
        self.inner.record_progress(progress, num_executors);
        lock(&self.inner.resource_group_ids).push(resource_group_id);
        self.inner.call_count.fetch_add(1, Ordering::Relaxed);
        loop {
            let notified = self.inner.notify.notified();
            let popped = lock(&self.inner.responses).pop_front();
            if let Some(response) = popped {
                // Track every assignment handed out so the test can confirm the runtime later
                // reports it as consumed.
                if let Ok(assignment) = &response {
                    self.inner.outstanding.insert(TaskAssignmentRecord::new(
                        assignment.task_assignment.id,
                        assignment.scheduler_id,
                    ));
                }
                return response;
            }
            notified.await;
        }
    }

    async fn next_task_ahead(
        &self,
        em_id: ExecutionManagerId,
        _resource_group_id: Option<ResourceGroupId>,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
    ) -> Result<Option<SchedulerResponse>, SchedulerError> {
        self.inner.em_ids.insert(em_id);
        self.inner.record_progress(progress, num_executors);
        self.inner.ahead_call_count.fetch_add(1, Ordering::Relaxed);
        self.answer().await;
        let response = lock(&self.inner.ahead_responses).pop_front();
        if let Some(Ok(assignment)) = &response {
            self.inner.outstanding.insert(TaskAssignmentRecord::new(
                assignment.task_assignment.id,
                assignment.scheduler_id,
            ));
        }
        response.transpose()
    }

    async fn heartbeat(
        &self,
        em_id: ExecutionManagerId,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
    ) -> Result<(), SchedulerError> {
        self.inner.em_ids.insert(em_id);
        self.inner.heartbeat_count.fetch_add(1, Ordering::Relaxed);
        self.answer().await;
        *lock(&self.inner.heartbeat_num_executors) = Some(num_executors);
        let delay = *lock(&self.inner.heartbeat_delay);
        tokio::time::sleep(delay).await;
        self.inner.record_progress(progress, num_executors);
        self.inner.em_registered.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn shutdown(
        &self,
        em_id: ExecutionManagerId,
        prev_assignments: Vec<TaskAssignmentRecord>,
    ) {
        self.inner.em_ids.insert(em_id);
        self.answer().await;
        for record in prev_assignments {
            self.inner.acknowledge(record);
        }
        self.inner.em_registered.store(false, Ordering::SeqCst);
    }
}

/// Captured arguments of one `register_task_instance` call.
#[derive(Debug, Clone)]
pub struct RegisterCall {
    pub job_id: JobId,
    pub task_id: TaskId,
    pub em_id: ExecutionManagerId,
    pub session_id: SessionId,
}

/// Captured arguments of one `report_task_success` call.
#[derive(Debug, Clone)]
pub struct SuccessReport {
    pub job_id: JobId,
    pub task_id: TaskId,
    pub task_instance_id: TaskInstanceId,
    pub em_id: ExecutionManagerId,
    pub session_id: SessionId,
    pub serialized_outputs: Option<Vec<u8>>,
    pub children: Vec<ChildJobSubmission>,
    pub serialized_aggregator_updates: Vec<u8>,
    pub serialized_aggregator_maps: Vec<u8>,
}

/// Captured arguments of one `report_task_failure` call.
#[derive(Debug, Clone)]
pub struct FailureReport {
    pub job_id: JobId,
    pub task_id: TaskId,
    pub task_instance_id: TaskInstanceId,
    pub em_id: ExecutionManagerId,
    pub session_id: SessionId,
    pub error_message: String,
}

/// Storage's side of one `hold_task_instance` call.
pub struct HeldCall {
    pub job_id: JobId,
    pub max_wait: Duration,
    pub held_at: Instant,
    pub revoker: TaskHoldRevoker,

    /// Resolves to `Ok` if the task starts, and to `Err` if it is given back.
    pub start: oneshot::Receiver<()>,
}

/// Mock [`StorageClient`].
#[derive(Clone)]
pub struct MockStorage {
    inner: Arc<StorageInner>,
}

impl MockStorage {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A storage mock with no programmed responses. Tests must push register responses before they
    /// fire; success / failure reports default to `Ok(())`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(StorageInner {
                register_responses: Mutex::new(VecDeque::new()),
                hold_responses: Mutex::new(VecDeque::new()),
                held_calls: Mutex::new(VecDeque::new()),
                success_responses: Mutex::new(VecDeque::new()),
                failure_responses: Mutex::new(VecDeque::new()),
                register_calls: Mutex::new(Vec::new()),
                success_reports: Mutex::new(Vec::new()),
                failure_reports: Mutex::new(Vec::new()),
                notify: Notify::new(),
                block_register: AtomicBool::new(false),
                register_barrier: Mutex::new(None),
                success_report_delay: Mutex::new(Duration::ZERO),
                hold_response_delay: Mutex::new(Duration::ZERO),
                num_blocked_holds: AtomicU64::new(0),
                block_hold: AtomicBool::new(false),
            }),
        }
    }

    /// Queues `response` for the next `register_task_instance` call.
    pub fn push_register_response(&self, response: Result<ExecutionContext, StorageResponseError>) {
        lock(&self.inner.register_responses).push_back(response);
    }

    /// Queues `response` for the next `hold_task_instance` call.
    pub fn push_hold_response(&self, response: Result<ExecutionContext, StorageResponseError>) {
        lock(&self.inner.hold_responses).push_back(response);
    }

    /// # Returns
    ///
    /// The oldest `hold_task_instance` call that was answered with a task and not returned before.
    #[must_use]
    pub fn pop_held_call(&self) -> Option<HeldCall> {
        lock(&self.inner.held_calls).pop_front()
    }

    /// Makes every subsequent `register_task_instance` call record its arguments and then park
    /// indefinitely instead of returning. A test can use this to cancel the runtime while a
    /// registration is in flight.
    pub fn block_register(&self) {
        self.inner.block_register.store(true, Ordering::Relaxed);
    }

    /// Makes every subsequent `hold_task_instance` call park indefinitely instead of returning.
    pub fn block_hold(&self) {
        self.inner.block_hold.store(true, Ordering::Relaxed);
    }

    /// # Returns
    ///
    /// The number of `hold_task_instance` calls that were parked.
    #[must_use]
    pub fn num_blocked_holds(&self) -> u64 {
        self.inner.num_blocked_holds.load(Ordering::Relaxed)
    }

    /// Makes every subsequent `register_task_instance` call return only once `num_calls` calls are
    /// in flight, so that their callers see the responses at the same time.
    pub fn synchronize_registers(&self, num_calls: usize) {
        *lock(&self.inner.register_barrier) = Some(Arc::new(Barrier::new(num_calls)));
    }

    /// Makes every subsequent `report_task_success` call take `delay` to reach the storage.
    pub fn set_success_report_delay(&self, delay: Duration) {
        *lock(&self.inner.success_report_delay) = delay;
    }

    /// Makes the response to every subsequent `hold_task_instance` call take `delay` to arrive.
    pub fn set_hold_response_delay(&self, delay: Duration) {
        *lock(&self.inner.hold_response_delay) = delay;
    }

    /// Queues `response` for the next `report_task_success` call.
    pub fn push_success_response(&self, response: Result<(), StorageResponseError>) {
        lock(&self.inner.success_responses).push_back(response);
    }

    /// Queues `response` for the next `report_task_failure` call.
    pub fn push_failure_response(&self, response: Result<(), StorageResponseError>) {
        lock(&self.inner.failure_responses).push_back(response);
    }

    /// # Returns
    ///
    /// A snapshot of every `register_task_instance` call recorded so far.
    #[must_use]
    pub fn register_calls(&self) -> Vec<RegisterCall> {
        lock(&self.inner.register_calls).clone()
    }

    /// # Returns
    ///
    /// A snapshot of every `report_task_success` call recorded so far.
    #[must_use]
    pub fn success_reports(&self) -> Vec<SuccessReport> {
        lock(&self.inner.success_reports).clone()
    }

    /// # Returns
    ///
    /// A snapshot of every `report_task_failure` call recorded so far.
    #[must_use]
    pub fn failure_reports(&self) -> Vec<FailureReport> {
        lock(&self.inner.failure_reports).clone()
    }

    /// Waits for at least one `report_*` call to be recorded, with a bounded total wait time.
    ///
    /// # Returns
    ///
    /// Whether a report was observed before `timeout` elapsed.
    pub async fn wait_for_any_report(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if !self.success_reports().is_empty() || !self.failure_reports().is_empty() {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let notified = self.inner.notify.notified();
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep(remaining.min(POLL_INTERVAL)) => {}
            }
        }
    }
}

impl Default for MockStorage {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl StorageClient for MockStorage {
    async fn register_task_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
    ) -> Result<ExecutionContext, StorageResponseError> {
        lock(&self.inner.register_calls).push(RegisterCall {
            job_id,
            task_id,
            em_id,
            session_id,
        });
        if self.inner.block_register.load(Ordering::Relaxed) {
            // Park until this future is dropped (e.g. the runtime observes cancellation).
            std::future::pending::<()>().await;
        }
        let register_barrier = lock(&self.inner.register_barrier).clone();
        if let Some(barrier) = register_barrier {
            barrier.wait().await;
        }
        let response = lock(&self.inner.register_responses).pop_front();
        response.expect("mock storage exhausted register responses")
    }

    async fn hold_task_instance(
        &self,
        job_id: JobId,
        _task_index: TaskIndex,
        _em_id: ExecutionManagerId,
        _session_id: SessionId,
        max_wait: Duration,
    ) -> Result<(ExecutionContext, TaskHold), StorageResponseError> {
        if self.inner.block_hold.load(Ordering::Relaxed) {
            self.inner.num_blocked_holds.fetch_add(1, Ordering::Relaxed);
            std::future::pending::<()>().await;
        }
        let response = lock(&self.inner.hold_responses).pop_front();
        let execution_context = response.expect("mock storage exhausted hold responses")?;
        let held_at = Instant::now();
        let (hold, revoker, start) = TaskHold::create(held_at + max_wait);
        lock(&self.inner.held_calls).push_back(HeldCall {
            job_id,
            max_wait,
            held_at,
            revoker,
            start,
        });
        let delay = *lock(&self.inner.hold_response_delay);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        Ok((execution_context, hold))
    }

    async fn report_task_success(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        outcome: TaskSuccessOutcome,
    ) -> Result<(), StorageResponseError> {
        let delay = *lock(&self.inner.success_report_delay);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let (
            serialized_outputs,
            children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        ) = match outcome {
            TaskSuccessOutcome::Regular {
                serialized_outputs,
                children,
                serialized_aggregator_updates,
                serialized_aggregator_maps,
            } => (
                Some(serialized_outputs),
                children,
                serialized_aggregator_updates,
                serialized_aggregator_maps,
            ),
            TaskSuccessOutcome::Finalizing => (None, Vec::new(), Vec::new(), Vec::new()),
        };
        lock(&self.inner.success_reports).push(SuccessReport {
            job_id,
            task_id,
            task_instance_id,
            em_id,
            session_id,
            serialized_outputs,
            children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        });
        self.inner.notify.notify_waiters();
        lock(&self.inner.success_responses)
            .pop_front()
            .unwrap_or(Ok(()))
    }

    async fn report_task_failure(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        error_message: String,
    ) -> Result<(), StorageResponseError> {
        lock(&self.inner.failure_reports).push(FailureReport {
            job_id,
            task_id,
            task_instance_id,
            em_id,
            session_id,
            error_message,
        });
        self.inner.notify.notify_waiters();
        lock(&self.inner.failure_responses)
            .pop_front()
            .unwrap_or(Ok(()))
    }
}

/// Mock [`LivenessClient`].
#[derive(Clone)]
pub struct MockLiveness {
    inner: Arc<LivenessInner>,
}

impl MockLiveness {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A fresh liveness mock with a freshly generated `em_id`, initial session 1, and Ok(1)
    /// heartbeats by default.
    #[must_use]
    pub fn new() -> Self {
        Self::with_initial_session(1)
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// A fresh liveness mock with the given initial session id (used both for the registration
    /// response and as the default heartbeat reply).
    #[must_use]
    pub fn with_initial_session(initial_session: SessionId) -> Self {
        Self {
            inner: Arc::new(LivenessInner {
                em_id: ExecutionManagerId::random(),
                initial_session: AtomicU64::new(initial_session),
                register_response: Mutex::new(None),
                heartbeat_responses: Mutex::new(VecDeque::new()),
                default_session: AtomicU64::new(initial_session),
                register_calls: Mutex::new(Vec::new()),
                heartbeat_count: AtomicU64::new(0),
                heartbeat_delay: Mutex::new(Duration::ZERO),
                heartbeat_notify: Notify::new(),
            }),
        }
    }

    /// Overrides the registration response. By default `register` returns the mock's execution
    /// manager ID and initial session with no resource group ID.
    pub fn set_register_response(
        &self,
        response: Result<RegistrationResponse, LivenessResponseError>,
    ) {
        *lock(&self.inner.register_response) = Some(response);
    }

    /// Updates the fallback session id returned by `heartbeat` when the response queue is empty.
    pub fn set_default_heartbeat_session(&self, session: SessionId) {
        self.inner.default_session.store(session, Ordering::Relaxed);
    }

    /// Makes every subsequent `heartbeat` call take `delay` to return.
    pub fn set_heartbeat_delay(&self, delay: Duration) {
        *lock(&self.inner.heartbeat_delay) = delay;
    }

    /// Queues `response` for the next `heartbeat` call (takes priority over the default session).
    pub fn push_heartbeat_response(&self, response: Result<SessionId, LivenessResponseError>) {
        lock(&self.inner.heartbeat_responses).push_back(response);
    }

    /// # Returns
    ///
    /// The `em_id` baked into this mock — the same value the runtime sees through
    /// [`LivenessClient::register`].
    #[must_use]
    pub fn em_id(&self) -> ExecutionManagerId {
        self.inner.em_id
    }

    /// # Returns
    ///
    /// The number of `heartbeat` calls observed.
    #[must_use]
    pub fn heartbeat_count(&self) -> u64 {
        self.inner.heartbeat_count.load(Ordering::Relaxed)
    }

    /// # Returns
    ///
    /// The IP addresses and resource group credentials passed to `register`.
    #[must_use]
    pub fn register_calls(&self) -> Vec<(IpAddr, Option<ExternalResourceGroupCredentials>)> {
        lock(&self.inner.register_calls).clone()
    }

    /// Waits until at least `target` heartbeats have been observed, bounded by `timeout`.
    ///
    /// # Returns
    ///
    /// `true` if the threshold was reached, `false` if `timeout` elapsed first.
    pub async fn wait_for_heartbeats(&self, target: u64, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if self.heartbeat_count() >= target {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let notified = self.inner.heartbeat_notify.notified();
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep(remaining.min(POLL_INTERVAL)) => {}
            }
        }
    }
}

impl Default for MockLiveness {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LivenessClient for MockLiveness {
    async fn register(
        &self,
        ip: IpAddr,
        resource_group_credentials: Option<ExternalResourceGroupCredentials>,
    ) -> Result<RegistrationResponse, LivenessResponseError> {
        lock(&self.inner.register_calls).push((ip, resource_group_credentials));
        let programmed = lock(&self.inner.register_response).take();
        if let Some(response) = programmed {
            return response;
        }
        Ok(RegistrationResponse {
            em_id: self.inner.em_id,
            session_id: self.inner.initial_session.load(Ordering::Relaxed),
            resource_group_id: None,
        })
    }

    async fn heartbeat(
        &self,
        _em_id: ExecutionManagerId,
    ) -> Result<SessionId, LivenessResponseError> {
        self.inner.heartbeat_count.fetch_add(1, Ordering::Relaxed);
        self.inner.heartbeat_notify.notify_waiters();
        let delay = *lock(&self.inner.heartbeat_delay);
        tokio::time::sleep(delay).await;
        let queued = lock(&self.inner.heartbeat_responses).pop_front();
        queued.unwrap_or_else(|| Ok(self.inner.default_session.load(Ordering::Relaxed)))
    }
}

/// Default polling interval for `wait_until_*` helpers. Short enough to keep tests snappy.
const POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Shared state behind [`MockScheduler`].
struct SchedulerInner {
    responses: Mutex<VecDeque<Result<SchedulerResponse, SchedulerError>>>,
    ahead_responses: Mutex<VecDeque<Result<SchedulerResponse, SchedulerError>>>,
    ahead_call_count: AtomicU64,
    progress: Mutex<RequestProgress>,
    is_silent: AtomicBool,
    notify: Notify,
    call_count: AtomicU64,
    resource_group_ids: Mutex<Vec<Option<ResourceGroupId>>>,
    /// Records of the assignments handed out by `next_task` that are not yet checked off by a
    /// `prev_assignments` acknowledgement. An empty set on exit means the runtime reported every
    /// assignment it was given as consumed.
    outstanding: DashSet<TaskAssignmentRecord>,
    acknowledgements: Mutex<Vec<TaskAssignmentRecord>>,
    em_ids: DashSet<ExecutionManagerId>,
    num_executors: DashSet<NonZeroUsize>,
    open_requests: AtomicUsize,
    max_open_requests: AtomicUsize,
    heartbeat_count: AtomicU64,
    heartbeat_num_executors: Mutex<Option<NonZeroUsize>>,
    heartbeat_delay: Mutex<Duration>,
    em_registered: AtomicBool,
}

impl SchedulerInner {
    /// Records one acknowledgement and checks its assignment off.
    fn acknowledge(&self, record: TaskAssignmentRecord) {
        self.outstanding.remove(&record);
        let mut acknowledgements = lock(&self.acknowledgements);
        if !acknowledgements.contains(&record) {
            acknowledgements.push(record);
        }
    }

    /// Records the progress that one call carries.
    fn record_progress(&self, progress: RequestProgress, num_executors: NonZeroUsize) {
        for record in &progress.prev_assignments {
            self.acknowledge(*record);
        }
        let mut last_progress = lock(&self.progress);
        last_progress.requests.update(&progress.requests);
        last_progress.prev_assignments = progress.prev_assignments;
        drop(last_progress);
        self.num_executors.insert(num_executors);
    }
}

/// Counts one `next_task` call as open until dropped.
struct OpenRequest {
    scheduler: Arc<SchedulerInner>,
}

impl OpenRequest {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A guard that counts a new open call.
    fn new(scheduler: Arc<SchedulerInner>) -> Self {
        let open_requests = scheduler.open_requests.fetch_add(1, Ordering::SeqCst) + 1;
        scheduler
            .max_open_requests
            .fetch_max(open_requests, Ordering::SeqCst);
        Self { scheduler }
    }
}

impl Drop for OpenRequest {
    fn drop(&mut self) {
        self.scheduler.open_requests.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Shared state behind [`MockStorage`].
struct StorageInner {
    register_responses: Mutex<VecDeque<Result<ExecutionContext, StorageResponseError>>>,
    hold_responses: Mutex<VecDeque<Result<ExecutionContext, StorageResponseError>>>,
    held_calls: Mutex<VecDeque<HeldCall>>,
    success_responses: Mutex<VecDeque<Result<(), StorageResponseError>>>,
    failure_responses: Mutex<VecDeque<Result<(), StorageResponseError>>>,
    register_calls: Mutex<Vec<RegisterCall>>,
    success_reports: Mutex<Vec<SuccessReport>>,
    failure_reports: Mutex<Vec<FailureReport>>,
    notify: Notify,
    /// When set, `register_task_instance` parks forever (after recording the call) instead of
    /// returning. Lets a test cancel the runtime while a registration is in flight.
    block_register: AtomicBool,
    num_blocked_holds: AtomicU64,
    block_hold: AtomicBool,
    register_barrier: Mutex<Option<Arc<Barrier>>>,
    success_report_delay: Mutex<Duration>,
    hold_response_delay: Mutex<Duration>,
}

/// Shared state behind [`MockLiveness`].
struct LivenessInner {
    em_id: ExecutionManagerId,
    initial_session: AtomicU64,
    register_response: Mutex<Option<Result<RegistrationResponse, LivenessResponseError>>>,
    heartbeat_responses: Mutex<VecDeque<Result<SessionId, LivenessResponseError>>>,
    default_session: AtomicU64,
    register_calls: Mutex<Vec<(IpAddr, Option<ExternalResourceGroupCredentials>)>>,
    heartbeat_count: AtomicU64,
    heartbeat_delay: Mutex<Duration>,
    heartbeat_notify: Notify,
}

/// Acquires `mutex`, silently recovering from poisoning so the helpers never panic from a peer
/// test's failure.
///
/// # Type Parameters
///
/// * `InnerType` - The type wrapped by `mutex`.
///
/// # Returns
///
/// A [`MutexGuard`] over `mutex`'s contents.
fn lock<InnerType>(mutex: &Mutex<InnerType>) -> MutexGuard<'_, InnerType> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
