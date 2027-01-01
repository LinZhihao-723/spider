//! The execution-manager-facing scheduler service.
//!
//! [`SchedulerServiceState`] is the domain layer behind the scheduler gRPC service. It serves
//! execution managers by draining task assignments from the dispatch queue and bookkeeping them in
//! the [`ExecutionManagerRegistry`]: assignment, completion, heartbeat, and shutdown. The service
//! holds its dispatch queue handle as a trait object, so the runtime can drive it with the handle
//! of whichever dispatch structure the scheduler core owns in production, or with a mock in tests,
//! while the [`ExecutionManagerRegistry`] is shared by value.

use std::sync::Arc;
use std::time::Duration;

use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::TaskAssignmentId;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignmentRecord;

use crate::dispatch_queue::SharedDispatchQueueHandle;
use crate::error::SchedulerServiceError;
use crate::execution_manager_registry::ExecutionManagerRegistry;
use crate::types::TaskAssignment;

/// The execution-manager-facing scheduler service.
#[derive(Clone)]
pub struct SchedulerServiceState {
    inner: Arc<SchedulerServiceStateInner>,
}

impl SchedulerServiceState {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly constructed [`SchedulerServiceState`].
    #[must_use]
    pub fn new(
        dispatch_queue_handle: SharedDispatchQueueHandle,
        registry: ExecutionManagerRegistry,
        scheduler_id: SchedulerId,
    ) -> Self {
        Self {
            inner: Arc::new(SchedulerServiceStateInner {
                dispatch_queue_handle,
                registry,
                scheduler_id,
            }),
        }
    }

    /// # Returns
    ///
    /// The scheduler identifier this service stamps onto every assignment it hands out.
    #[must_use]
    pub fn scheduler_id(&self) -> SchedulerId {
        self.inner.scheduler_id
    }

    /// Hands the next task assignment to an execution manager that runs `num_executors` executors.
    ///
    /// The service first takes over `progress`: it completes the consumed assignments in the
    /// registry, and reschedules those that never reached the execution manager. It then drains the
    /// next assignment for `rg_id` from the dispatch queue, waiting up to `wait_time` for one to
    /// arrive, and records the assignment against the execution manager in the registry before
    /// returning it. When `rg_id` is not given, it may drain an assignment from any resource group
    /// that has assignments available. When `is_control_only` is set, it only drains control tasks,
    /// and the execution manager doesn't count as a part of the fleet that regular tasks are queued
    /// for.
    ///
    /// # Returns
    ///
    /// * The task assignment handed to the execution manager on success, whose `session_id` carries
    ///   the storage session.
    /// * `None` if no assignment becomes available within `wait_time`, or if the execution manager
    ///   no longer waits for the answer.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`crate::DispatchQueueHandle::dequeue`]'s errors.
    #[allow(clippy::too_many_arguments)]
    pub async fn next_task(
        &self,
        em_id: ExecutionManagerId,
        rg_id: Option<ResourceGroupId>,
        num_executors: usize,
        wait_time: Duration,
        progress: RequestProgress,
        is_ahead: bool,
        is_control_only: bool,
    ) -> Result<Option<TaskAssignment>, SchedulerServiceError> {
        let registry = &self.inner.registry;
        self.update_progress(em_id, &progress).await;
        let fleet_tracker = registry.fleet_tracker();
        if !is_control_only && !fleet_tracker.touch(em_id, rg_id, num_executors) {
            fleet_tracker.track(em_id, rg_id, num_executors);
        }
        let queue = &self.inner.dispatch_queue_handle;
        let assignment = if is_control_only {
            queue.dequeue_control(rg_id, wait_time).await?
        } else if is_ahead {
            let num_executors = fleet_tracker.num_executors(rg_id);
            queue.dequeue_ahead(rg_id, num_executors).await?
        } else {
            queue.dequeue(rg_id, wait_time).await?
        };
        match assignment {
            None => {
                tracing::debug!(
                    scheduler_id = % self.scheduler_id(),
                    em_id = % em_id,
                    "No task assignment available within the specified wait time."
                );
                Ok(None)
            }
            Some(assignment) => {
                tracing::debug!(
                    scheduler_id = % self.scheduler_id(),
                    em_id = % em_id,
                    assignment_id = % assignment.id,
                    assignment_job_id = % assignment.job_id,
                    assignment_task_id = % assignment.task_id,
                    "Task dispatched to execution manager."
                );
                let request = progress.requests.num_requests;
                let is_assigned = registry.assign(em_id, request, assignment).await;
                Ok(is_assigned.then_some(assignment))
            }
        }
    }

    /// Refreshes the liveness of an execution manager that runs `num_executors` executors, and
    /// takes over `progress` as [`Self::next_task`] does. An execution manager that takes only
    /// control tasks isn't counted, as there.
    ///
    /// Registers the execution manager if this is its first heartbeat.
    ///
    /// # Errors
    ///
    /// This method does not currently return an error. The [`Result`] return type is retained for a
    /// uniform service surface alongside [`Self::next_task`] and [`Self::shutdown`].
    pub async fn heartbeat(
        &self,
        em_id: ExecutionManagerId,
        num_executors: usize,
        progress: RequestProgress,
        is_control_only: bool,
    ) -> Result<(), SchedulerServiceError> {
        tracing::debug!(
            scheduler_id = % self.scheduler_id(),
            em_id = % em_id,
            "Execution manager heartbeat received."
        );
        self.update_progress(em_id, &progress).await;
        if !is_control_only {
            self.inner
                .registry
                .fleet_tracker()
                .heartbeat(em_id, num_executors);
        }
        Ok(())
    }

    /// Signals that an execution manager is shutting down.
    ///
    /// Each assignment in `prev_assignments` is acknowledged as completed best-effort, then the
    /// execution manager is marked as dead in the registry.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ExecutionManagerRegistry::mark_as_dead`]'s errors.
    pub async fn shutdown(
        &self,
        em_id: ExecutionManagerId,
        prev_assignments: Vec<TaskAssignmentRecord>,
    ) -> Result<(), SchedulerServiceError> {
        for prev in prev_assignments {
            Self::complete_task_assignment(
                self.scheduler_id(),
                self.inner.registry.clone(),
                em_id,
                prev,
            )
            .await;
        }
        self.inner.registry.mark_as_dead(em_id).await?;
        tracing::info!(
            scheduler_id = % self.scheduler_id(),
            em_id = % em_id,
            "Execution manager shutdown complete."
        );
        Ok(())
    }

    /// Forwards `progress` to the registry without the assignments of other schedulers.
    async fn update_progress(&self, em_id: ExecutionManagerId, progress: &RequestProgress) {
        let completed: Vec<TaskAssignmentId> = progress
            .prev_assignments
            .iter()
            .filter(|record| record.from == self.scheduler_id())
            .map(|record| record.id)
            .collect();
        self.inner
            .registry
            .update_progress(em_id, &progress.requests, &completed)
            .await;
    }

    /// Marks a task assignment as completed in the registry.
    async fn complete_task_assignment(
        scheduler_id: SchedulerId,
        registry: ExecutionManagerRegistry,
        em_id: ExecutionManagerId,
        record: TaskAssignmentRecord,
    ) {
        if scheduler_id != record.from {
            tracing::warn!(
                scheduler_id = % scheduler_id,
                assignment_id = % record.id,
                from_scheduler_id = % record.from,
                from_em_id = % em_id,
                "Received a completed assignment from a stale scheduler. Skipping."
            );
            return;
        }
        let _ = registry
            .complete(em_id, record.id)
            .await
            .inspect_err(|error| {
                tracing::warn!(
                    scheduler_id = % scheduler_id,
                    assignment_id = % record.id,
                    from_scheduler_id = % record.from,
                    from_em_id = % em_id,
                    error = % error,
                    "Failed to complete a previously consumed assignment. Skipping."
                );
            });
    }
}

/// The shared inner state of [`SchedulerServiceState`].
struct SchedulerServiceStateInner {
    dispatch_queue_handle: SharedDispatchQueueHandle,
    registry: ExecutionManagerRegistry,
    scheduler_id: SchedulerId,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use async_trait::async_trait;
    use spider_core::task::TaskClass;
    use spider_core::types::id::ExecutionManagerId;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SchedulerId;
    use spider_core::types::id::SessionId;
    use spider_core::types::id::TaskAssignmentId;
    use spider_core::types::id::TaskId;
    use spider_core::types::scheduler::RequestNumbers;
    use spider_core::types::scheduler::RequestProgress;
    use spider_core::types::scheduler::TaskAssignmentRecord;
    use tokio::sync::mpsc::UnboundedReceiver;
    use tokio::sync::mpsc::{self};
    use tokio::time::timeout;
    use tokio_util::sync::CancellationToken;

    use super::SchedulerServiceState;
    use crate::dispatch_queue::DispatchQueueHandle;
    use crate::dispatch_queue::create_dispatch_queue;
    use crate::error::SchedulerError;
    use crate::error::SchedulerServiceError;
    use crate::execution_manager_registry::ExecutionManagerRegistry;
    use crate::execution_manager_registry::ExecutionManagerRegistryConfig;
    use crate::fleet::FleetSnapshot;
    use crate::fleet::FleetTracker;
    use crate::types::TaskAssignment;

    /// The storage session the mock dispatch queue handle pairs with every assignment it returns.
    const SESSION_ID: SessionId = 7;

    /// The scheduler identifier the service stamps onto assignments.
    const SCHEDULER_ID: u64 = 42;

    /// The execution manager the tests drive the service with.
    const EM_ID: u64 = 1;

    /// The maximum time to wait for a rescheduled assignment before failing a test.
    const RESCHEDULE_TIMEOUT: Duration = Duration::from_secs(2);

    /// A [`DispatchQueueHandle`] mock backed by a counter.
    ///
    /// Each [`DispatchQueueHandle::dequeue`] claims one slot from the counter; while it is positive
    /// it returns a freshly minted task assignment, and once it reaches zero it returns [`None`]
    /// forever. Using a counter (rather than a canned list of assignments) lets the tests assert on
    /// dequeue behavior without coupling to recorded argument vectors.
    struct CounterDispatchQueueHandle {
        remaining: AtomicUsize,
    }

    impl CounterDispatchQueueHandle {
        /// # Returns
        ///
        /// A new [`CounterDispatchQueueHandle`] that hands out `remaining` assignments before
        /// reporting an empty queue.
        const fn new(remaining: usize) -> Self {
            Self {
                remaining: AtomicUsize::new(remaining),
            }
        }
    }

    #[async_trait]
    impl DispatchQueueHandle for CounterDispatchQueueHandle {
        async fn dequeue(
            &self,
            _resource_group_id: Option<ResourceGroupId>,
            _wait_time: Duration,
        ) -> Result<Option<TaskAssignment>, SchedulerError> {
            // Atomically claim one slot: return None once the counter is exhausted, otherwise
            // decrement and synthesize a fresh assignment.
            let mut current = self.remaining.load(Ordering::Relaxed);
            loop {
                if current == 0 {
                    return Ok(None);
                }
                match self.remaining.compare_exchange(
                    current,
                    current - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Ok(Some(make_assignment())),
                    Err(actual) => current = actual,
                }
            }
        }
    }

    /// # Returns
    ///
    /// A fresh [`TaskAssignment`] with a unique, counter-derived identifier. The remaining
    /// identifier fields are fixed since the service tests do not assert on them.
    fn make_assignment() -> TaskAssignment {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = u64::try_from(COUNTER.fetch_add(1, Ordering::Relaxed))
            .expect("the counter is well below u64::MAX");
        TaskAssignment {
            id: TaskAssignmentId::from(id),
            resource_group_id: ResourceGroupId::from(0),
            job_id: JobId::from(0),
            task_id: TaskId::Index(0),
            session_id: SESSION_ID,
            class: TaskClass::Regular,
        }
    }

    /// # Returns
    ///
    /// A [`TaskAssignmentRecord`] acknowledging `id` as consumed, issued by this scheduler.
    fn record(id: TaskAssignmentId) -> TaskAssignmentRecord {
        TaskAssignmentRecord::new(id, SchedulerId::from(SCHEDULER_ID))
    }

    /// Builds a registry whose background liveness tracker never fires during a test (a one-hour
    /// cutoff with a one-minute interval), so registration, completion, and teardown can be driven
    /// explicitly rather than by timeouts.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The registry.
    /// * The receiver end of the re-schedule queue.
    /// * The registry-level cancellation token.
    fn build_registry() -> (
        ExecutionManagerRegistry,
        UnboundedReceiver<TaskAssignment>,
        CancellationToken,
    ) {
        let config = ExecutionManagerRegistryConfig {
            dead_em_cutoff_sec: NonZeroU64::new(3600).expect("the cutoff should be non-zero"),
            liveness_tracking_interval_ms: NonZeroU64::new(60_000)
                .expect("the interval should be non-zero"),
        };
        let cancellation_token = CancellationToken::new();
        let (reschedule_queue_sender, reschedule_queue_receiver) = mpsc::unbounded_channel();
        let registry = ExecutionManagerRegistry::new(
            &config,
            cancellation_token.clone(),
            reschedule_queue_sender,
            FleetTracker::default(),
        );
        (registry, reschedule_queue_receiver, cancellation_token)
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * A [`SchedulerServiceState`] over a [`CounterDispatchQueueHandle`] with `remaining`
    ///   assignments, backed by a fresh test registry.
    /// * The receiver end of the registry's re-schedule queue.
    /// * The registry-level cancellation token.
    fn build_service(
        remaining: usize,
    ) -> (
        SchedulerServiceState,
        UnboundedReceiver<TaskAssignment>,
        CancellationToken,
    ) {
        let (registry, reschedule_queue_receiver, cancellation_token) = build_registry();
        let service = SchedulerServiceState::new(
            Arc::new(CounterDispatchQueueHandle::new(remaining)),
            registry,
            SchedulerId::from(SCHEDULER_ID),
        );
        (service, reschedule_queue_receiver, cancellation_token)
    }

    #[tokio::test]
    async fn next_task_returns_none_when_queue_empty() -> anyhow::Result<()> {
        let (service, _reschedule_queue_receiver, _cancellation_token) = build_service(0);

        let result = service
            .next_task(
                ExecutionManagerId::from(EM_ID),
                None,
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await?;
        assert_eq!(result, None);
        Ok(())
    }

    #[tokio::test]
    async fn next_task_with_resource_group_is_unsupported_by_single_queue() -> anyhow::Result<()> {
        const DISPATCH_QUEUE_CAPACITY: usize = 8;
        let (registry, _reschedule_queue_receiver, _cancellation_token) = build_registry();
        let (writer, reader) = create_dispatch_queue(DISPATCH_QUEUE_CAPACITY, SESSION_ID);
        let service =
            SchedulerServiceState::new(Arc::new(reader), registry, SchedulerId::from(SCHEDULER_ID));
        writer.enqueue(make_assignment()).await?;

        let result = service
            .next_task(
                ExecutionManagerId::from(EM_ID),
                Some(ResourceGroupId::from(1)),
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await;

        assert!(
            matches!(
                result,
                Err(SchedulerServiceError::Scheduler(
                    SchedulerError::Unsupported(_)
                ))
            ),
            "expected an unsupported error, got {result:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn next_task_assigns_and_records_assignment() -> anyhow::Result<()> {
        let (service, mut reschedule_queue_receiver, _cancellation_token) = build_service(1);
        let em_id = ExecutionManagerId::from(EM_ID);

        assert_eq!(service.scheduler_id(), SchedulerId::from(SCHEDULER_ID));

        let assignment = service
            .next_task(
                em_id,
                None,
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await?
            .expect("an assignment should be dequeued");
        assert_eq!(assignment.session_id, SESSION_ID);

        // The assignment was recorded against the execution manager, so shutting it down without
        // acknowledging the assignment reschedules it.
        service.shutdown(em_id, Vec::new()).await?;

        let rescheduled = timeout(RESCHEDULE_TIMEOUT, reschedule_queue_receiver.recv())
            .await
            .expect("the recorded assignment should be rescheduled before the timeout")
            .expect("the reschedule queue should remain open");
        assert_eq!(rescheduled.id, assignment.id);
        assert!(reschedule_queue_receiver.try_recv().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn a_control_only_execution_manager_is_not_part_of_the_fleet() -> anyhow::Result<()> {
        let (service, _reschedule_queue_receiver, _cancellation_token) = build_service(1);
        let em_id = ExecutionManagerId::from(EM_ID);
        for _ in 0..2 {
            service
                .heartbeat(em_id, 1, RequestProgress::default(), true)
                .await?;
            let assignment = service
                .next_task(
                    em_id,
                    None,
                    1,
                    Duration::ZERO,
                    RequestProgress::default(),
                    false,
                    true,
                )
                .await?;
            assert_eq!(assignment, None, "the policy has no control tasks");
        }
        let fleet_tracker = service.inner.registry.fleet_tracker();
        assert_eq!(fleet_tracker.snapshot(), FleetSnapshot::default());
        Ok(())
    }

    #[tokio::test]
    async fn a_queue_without_support_gives_busy_executors_nothing() -> anyhow::Result<()> {
        let (service, _reschedule_queue_receiver, _cancellation_token) = build_service(1);
        let em_id = ExecutionManagerId::from(EM_ID);
        for (is_ahead, is_assigned) in [(true, false), (false, true)] {
            let assignment = service
                .next_task(
                    em_id,
                    None,
                    1,
                    Duration::ZERO,
                    RequestProgress::default(),
                    is_ahead,
                    false,
                )
                .await?;
            assert_eq!(assignment.is_some(), is_assigned);
        }
        Ok(())
    }

    #[tokio::test]
    async fn heartbeat_registers_execution_manager() -> anyhow::Result<()> {
        let (service, mut reschedule_queue_receiver, _cancellation_token) = build_service(0);
        let em_id = ExecutionManagerId::from(EM_ID);

        service
            .heartbeat(em_id, 1, RequestProgress::default(), false)
            .await?;

        // `mark_as_dead` only succeeds for a registered execution manager, so a clean shutdown
        // confirms the heartbeat registered it.
        service.shutdown(em_id, Vec::new()).await?;
        assert!(reschedule_queue_receiver.try_recv().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn executors_are_counted_until_their_manager_shuts_down() -> anyhow::Result<()> {
        const RG_ID: ResourceGroupId = ResourceGroupId::from(3);
        let (service, _reschedule_queue_receiver, _cancellation_token) = build_service(0);
        let fleet_tracker = service.inner.registry.fleet_tracker().clone();
        let pinned_em_id = ExecutionManagerId::from(EM_ID);
        let general_em_id = ExecutionManagerId::from(EM_ID + 1);

        service
            .heartbeat(general_em_id, 4, RequestProgress::default(), false)
            .await?;
        service
            .next_task(
                pinned_em_id,
                Some(RG_ID),
                3,
                Duration::ZERO,
                RequestProgress::default(),
                false,
                false,
            )
            .await?;
        assert_eq!(
            fleet_tracker.snapshot(),
            FleetSnapshot {
                num_general: 4,
                num_pinned: HashMap::from([(RG_ID, 3)]),
            }
        );

        // Only a request registered the pinned execution manager, which must be enough for its
        // removal.
        service.shutdown(pinned_em_id, Vec::new()).await?;
        service.shutdown(general_em_id, Vec::new()).await?;
        timeout(RESCHEDULE_TIMEOUT, async {
            while fleet_tracker.snapshot() != FleetSnapshot::default() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await?;
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_completes_prevs_and_reschedules_outstanding() -> anyhow::Result<()> {
        let (service, mut reschedule_queue_receiver, _cancellation_token) = build_service(3);
        let em_id = ExecutionManagerId::from(EM_ID);

        let assignment_a = service
            .next_task(
                em_id,
                None,
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await?
            .expect("the first assignment should be dequeued");
        let assignment_b = service
            .next_task(
                em_id,
                None,
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await?
            .expect("the second assignment should be dequeued");
        let assignment_c = service
            .next_task(
                em_id,
                None,
                1,
                Duration::from_millis(1),
                RequestProgress::default(),
                false,
                false,
            )
            .await?
            .expect("the third assignment should be dequeued");

        // A and B are acknowledged as completed; C remains outstanding and is rescheduled.
        service
            .shutdown(
                em_id,
                vec![record(assignment_a.id), record(assignment_b.id)],
            )
            .await?;

        let rescheduled = timeout(RESCHEDULE_TIMEOUT, reschedule_queue_receiver.recv())
            .await
            .expect("the outstanding assignment should be rescheduled before the timeout")
            .expect("the reschedule queue should remain open");
        assert_eq!(rescheduled.id, assignment_c.id);
        assert!(reschedule_queue_receiver.try_recv().is_err());
        Ok(())
    }

    fn last_open(num_requests: u64) -> RequestNumbers {
        RequestNumbers {
            num_requests,
            open_requests: vec![num_requests],
        }
    }

    #[tokio::test]
    async fn an_answer_that_never_arrived_is_given_out_again() -> anyhow::Result<()> {
        let (service, mut reschedule_queue_receiver, _cancellation_token) = build_service(4);
        let em_id = ExecutionManagerId::from(EM_ID);
        let mut progress = RequestProgress::default();
        let next = async |is_ahead: bool, progress: &RequestProgress| {
            service
                .next_task(
                    em_id,
                    None,
                    1,
                    Duration::ZERO,
                    progress.clone(),
                    is_ahead,
                    false,
                )
                .await
                .map(|assignment| assignment.map(|assignment| assignment.id))
        };

        progress.requests = last_open(1);
        let consumed = next(false, &progress).await?.expect("a task");
        progress.requests = last_open(2);
        progress.prev_assignments = vec![
            record(consumed),
            TaskAssignmentRecord::new(consumed, SchedulerId::from(SCHEDULER_ID + 1)),
        ];
        let lost = next(false, &progress).await?.expect("a task");
        assert!(reschedule_queue_receiver.try_recv().is_err());

        // The next request or heartbeat, whichever comes first, tells that the answer was lost.
        progress.requests = last_open(3);
        let lost_too = next(false, &progress).await?.expect("a task");
        assert_eq!(reschedule_queue_receiver.try_recv()?.id, lost);
        progress.requests.open_requests.clear();
        service.heartbeat(em_id, 1, progress.clone(), false).await?;
        assert_eq!(reschedule_queue_receiver.try_recv()?.id, lost_too);

        // This request is from before the heartbeat.
        progress.requests = last_open(3);
        assert_eq!(next(false, &progress).await?, None);
        assert!(reschedule_queue_receiver.try_recv().is_ok());
        assert!(reschedule_queue_receiver.try_recv().is_err());
        Ok(())
    }
}
