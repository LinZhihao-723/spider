//! Single-lock round-robin scheduler.
//!
//! Everything that is ready is kept behind one lock, and its order across resource groups and jobs
//! is decided when a task is requested.

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use tokio::select;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::task::JoinSet;
use tokio::task::yield_now;
use tokio_util::sync::CancellationToken;

use super::adaptive_round_robin::job_table::Phase;
use super::adaptive_round_robin::job_table::TaskIndexSet;
use super::adaptive_round_robin::job_table::Tombstones;
use crate::core::SchedulerCore;
use crate::core::TaskAssignmentIdIssuer;
use crate::dispatch_queue::DispatchQueueHandle;
use crate::dispatch_queue::SharedDispatchQueueHandle;
use crate::error::SchedulerError;
use crate::inbound_link::InboundLink;
use crate::inbound_link::InboundTransport;
use crate::storage_client::SchedulerStorageClient;
use crate::types::InboundUpdate;
use crate::types::TaskAssignment;

/// The configuration of the single-lock round-robin scheduler core.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SingleLockRoundRobinConfig {
    /// The number of regular tasks the scheduler buffers before it stops requesting more.
    pub ready_task_capacity: NonZeroUsize,

    /// The longest time (in milliseconds) that a poll waits on the storage side for an entry.
    pub storage_poll_timeout_ms: NonZeroU64,

    /// The time (in seconds) for which the scheduler remembers that a job is finalizing or
    /// terminated.
    pub finalizing_job_expiration_timeout_sec: u64,

    /// How ready tasks are read from the storage service.
    pub inbound_transport: InboundTransport,
}

impl SingleLockRoundRobinConfig {
    /// Creates a ready-to-run scheduler core from the configuration.
    ///
    /// # Type Parameters
    ///
    /// * `SchedulerStorageClientType` - The storage client used to poll the inbound queue.
    ///
    /// # Returns
    ///
    /// A newly created single-lock round-robin scheduler core.
    #[must_use]
    pub fn make_core<SchedulerStorageClientType: SchedulerStorageClient + 'static>(
        self,
    ) -> SingleLockRoundRobinCore<SchedulerStorageClientType> {
        SingleLockRoundRobinCore {
            core: SingleLockRoundRobin::new(self),
            _marker: std::marker::PhantomData,
        }
    }
}

impl Default for SingleLockRoundRobinConfig {
    fn default() -> Self {
        Self {
            ready_task_capacity: NonZeroUsize::new(1_048_576)
                .expect("default value must be positive"),
            storage_poll_timeout_ms: NonZeroU64::new(1000).expect("default value must be positive"),
            finalizing_job_expiration_timeout_sec: 300,
            inbound_transport: InboundTransport::default(),
        }
    }
}

/// The single-lock round-robin implementation of [`SchedulerCore`], created from
/// [`SingleLockRoundRobinConfig::make_core`].
///
/// # Type Parameters
///
/// * `SchedulerStorageClientType` - The storage client used to poll the inbound queue.
pub struct SingleLockRoundRobinCore<SchedulerStorageClientType: SchedulerStorageClient + 'static> {
    core: SingleLockRoundRobin,
    _marker: std::marker::PhantomData<SchedulerStorageClientType>,
}

#[async_trait]
impl<SchedulerStorageClientType: SchedulerStorageClient + 'static> SchedulerCore
    for SingleLockRoundRobinCore<SchedulerStorageClientType>
{
    type StorageClient = SchedulerStorageClientType;

    fn get_dispatch_queue_handle(&self) -> SharedDispatchQueueHandle {
        Arc::new(self.core.queue.clone())
    }

    async fn run(
        self: Box<Self>,
        storage_client: Self::StorageClient,
        reschedule_queue_reader: mpsc::UnboundedReceiver<TaskAssignment>,
        id_issuer: TaskAssignmentIdIssuer,
        cancellation_token: CancellationToken,
    ) -> Result<(), SchedulerError> {
        let core = self.core;
        tracing::info!(config = ? core.config, "Single-lock round-robin scheduler started.");
        core.queue.lock().id_issuer = id_issuer;

        let (inbound_sender, inbound_receiver) = mpsc::channel(INBOUND_CHANNEL_CAPACITY);
        let inbound_link = InboundLink {
            storage_client,
            transport: core.config.inbound_transport,
            poll_timeout: Duration::from_millis(core.config.storage_poll_timeout_ms.get()),
            ready_task_capacity: core.config.ready_task_capacity.get(),
            num_buffered: Arc::clone(&core.queue.lock().num_buffered),
            num_polls: Arc::default(),
            sender: inbound_sender,
        };
        let mut inbound_link_tasks = JoinSet::new();
        inbound_link_tasks.spawn(inbound_link.run());
        core.run(
            inbound_receiver,
            reschedule_queue_reader,
            cancellation_token,
        )
        .await
        .inspect_err(|error| {
            tracing::error!(
                error = % error,
                "Single-lock round-robin scheduler exits on error."
            );
        })
    }
}

/// The number of inbound updates that may wait for the core.
const INBOUND_CHANNEL_CAPACITY: usize = 2;

/// The largest number of jobs that memory is reserved for in advance.
const MAX_RESERVED_JOBS: usize = 1 << 20;

/// The number of tasks added each time the lock is taken.
const MAX_TASKS_PER_LOCK: usize = 512;

/// The number of entries of an update applied before the core yields.
const NUM_ENTRIES_PER_YIELD: usize = 256;

/// The longest time between two checks for expired tombstones.
const EXPIRY_CHECK_INTERVAL: Duration = Duration::from_secs(1);

struct SingleLockRoundRobin {
    config: SingleLockRoundRobinConfig,
    queue: Queue,
    returned_receiver: mpsc::UnboundedReceiver<TaskAssignment>,
    tombstones: Tombstones,
}

impl SingleLockRoundRobin {
    fn new(config: SingleLockRoundRobinConfig) -> Self {
        let (returned_sender, returned_receiver) = mpsc::unbounded_channel();
        let num_reserved_jobs = config.ready_task_capacity.get().min(MAX_RESERVED_JOBS);
        Self {
            config,
            queue: Queue {
                state: Arc::new(Mutex::new(State {
                    backlog: Backlog::new(num_reserved_jobs),
                    ..State::default()
                })),
                returned_sender,
            },
            returned_receiver,
            tombstones: Tombstones::default(),
        }
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`SchedulerError::Internal`] if the inbound link is gone.
    ///
    /// ## Forwarded from values
    ///
    /// * The error the inbound link stopped on.
    async fn run(
        mut self,
        mut inbound_receiver: mpsc::Receiver<Result<InboundUpdate, SchedulerError>>,
        mut reschedule_queue_reader: mpsc::UnboundedReceiver<TaskAssignment>,
        cancellation_token: CancellationToken,
    ) -> Result<(), SchedulerError> {
        let tombstone_timeout =
            Duration::from_secs(self.config.finalizing_job_expiration_timeout_sec);
        loop {
            select! {
                biased;
                () = cancellation_token.cancelled() => {
                    tracing::info!("Single-lock round-robin scheduler cancelled. Shutting down.");
                    return Ok(());
                }
                Some(assignment) = reschedule_queue_reader.recv() => self.reschedule(assignment),
                Some(assignment) = self.returned_receiver.recv() => self.reschedule(assignment),
                received = inbound_receiver.recv() => {
                    let Some(received) = received else {
                        return Err(SchedulerError::Internal(
                            "the inbound link stopped unexpectedly".to_owned(),
                        ));
                    };
                    // yscope-linter: allow(errors-doc-opaque): the error the link stopped on
                    let update = received?;
                    self.apply(update).await;
                }
                () = tokio::time::sleep(EXPIRY_CHECK_INTERVAL) => {}
            }
            self.tombstones.expire(tombstone_timeout);
        }
    }

    async fn apply(&mut self, update: InboundUpdate) {
        let current_session_id = self.queue.lock().session_id;
        if update.session_id < current_session_id {
            return;
        }
        if update.session_id > current_session_id {
            self.start_session(update.session_id);
        }

        let mut num_applied = 0;
        for job_id in update.terminated_job_ids {
            self.close_job(job_id, Phase::Terminated);
            yield_periodically(&mut num_applied).await;
        }

        let mut finalizations = update.finalizations;
        finalizations.sort_by_key(|entry| Phase::of_task(entry.task_id));
        let mut applied = HashSet::new();
        for entry in finalizations {
            if applied.insert((entry.job_id, entry.task_id)) {
                self.finalize_job(entry.resource_group_id, entry.job_id, entry.task_id);
            }
            yield_periodically(&mut num_applied).await;
        }

        for batch in update.ready {
            self.buffer_tasks(batch.resource_group_id, batch.job_id, &batch.task_indices);
            yield_periodically(&mut num_applied).await;
        }
    }

    fn reschedule(&mut self, assignment: TaskAssignment) {
        if assignment.session_id != self.queue.lock().session_id {
            return;
        }
        let (rg_id, job_id) = (assignment.resource_group_id, assignment.job_id);
        match assignment.task_id {
            TaskId::Index(task_index) => self.buffer_tasks(rg_id, job_id, &[task_index]),
            task_id => self.finalize_job(rg_id, job_id, task_id),
        }
    }

    fn start_session(&mut self, session_id: SessionId) {
        let backlog = Backlog::new(self.config.ready_task_capacity.get().min(MAX_RESERVED_JOBS));
        let mut state = self.queue.lock();
        let previous_session_id = std::mem::replace(&mut state.session_id, session_id);
        state.num_buffered.store(0, Ordering::Relaxed);
        let discarded = std::mem::replace(&mut state.backlog, backlog);
        drop(state);
        drop(discarded);
        self.tombstones.clear();
        tracing::info!(
            from = previous_session_id,
            to = session_id,
            "Storage session bumped."
        );
    }

    fn close_job(&mut self, job_id: JobId, phase: Phase) {
        self.tombstones.raise(job_id, phase);
        let closed = self.queue.lock().remove_job(job_id);
        drop(closed);
    }

    fn finalize_job(&mut self, rg_id: ResourceGroupId, job_id: JobId, task_id: TaskId) {
        let Some(phase) = Phase::of_task(task_id) else {
            return;
        };
        if Some(phase) < self.tombstones.hit(job_id) {
            return;
        }
        self.close_job(job_id, phase);
        let mut state = self.queue.lock();
        state
            .backlog
            .list_group(rg_id)
            .finalizations
            .push_back((job_id, task_id));
        state.serve_waiting(rg_id);
    }

    fn buffer_tasks(&mut self, rg_id: ResourceGroupId, job_id: JobId, task_indices: &[TaskIndex]) {
        if self.tombstones.hit(job_id).is_some() {
            return;
        }
        for chunk in task_indices.chunks(MAX_TASKS_PER_LOCK) {
            let mut state = self.queue.lock();
            state.buffer_tasks(rg_id, job_id, chunk);
            state.serve_waiting(rg_id);
        }
    }
}

#[derive(Clone)]
struct Queue {
    state: Arc<Mutex<State>>,
    returned_sender: mpsc::UnboundedSender<TaskAssignment>,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl DispatchQueueHandle for Queue {
    async fn dequeue(
        &self,
        resource_group_id: Option<ResourceGroupId>,
        wait_time: Duration,
    ) -> Result<Option<TaskAssignment>, SchedulerError> {
        let mut request = {
            let mut state = self.lock();
            let assignment = match resource_group_id {
                Some(rg_id) => state.take(rg_id),
                None => state.take_any(),
            };
            if assignment.is_some() || wait_time.is_zero() {
                return Ok(assignment);
            }
            let (sender, receiver) = oneshot::channel();
            let ticket = state.add_waiting(resource_group_id, sender);
            drop(state);
            WaitingRequest {
                queue: self,
                rg_id: resource_group_id,
                ticket,
                receiver,
            }
        };
        let received = tokio::time::timeout(wait_time, &mut request.receiver).await;
        Ok(received.ok().and_then(Result::ok))
    }
}

struct WaitingRequest<'queue> {
    queue: &'queue Queue,
    rg_id: Option<ResourceGroupId>,
    ticket: u64,
    receiver: oneshot::Receiver<TaskAssignment>,
}

impl Drop for WaitingRequest<'_> {
    fn drop(&mut self) {
        if self.receiver.is_terminated() {
            return;
        }
        self.queue.lock().remove_waiting(self.rg_id, self.ticket);
        if let Ok(assignment) = self.receiver.try_recv() {
            // The core has already exited if it does not take the assignment.
            let _ = self.queue.returned_sender.send(assignment);
        }
    }
}

#[derive(Default)]
struct State {
    backlog: Backlog,
    session_id: SessionId,
    id_issuer: TaskAssignmentIdIssuer,
    num_buffered: Arc<AtomicUsize>,
    waiting: HashMap<Option<ResourceGroupId>, BTreeMap<u64, oneshot::Sender<TaskAssignment>>>,
    next_ticket: u64,
}

impl State {
    fn take(&mut self, rg_id: ResourceGroupId) -> Option<TaskAssignment> {
        let group = self.backlog.groups.get_mut(&rg_id)?;
        let (job_id, task_id) = if let Some(finalization) = group.finalizations.pop_front() {
            finalization
        } else {
            let (job_id, task_index) = group.take_task(&mut self.backlog.jobs)?;
            self.num_buffered.fetch_sub(1, Ordering::Relaxed);
            (job_id, TaskId::Index(task_index))
        };
        Some(TaskAssignment {
            id: self.id_issuer.next(),
            resource_group_id: rg_id,
            job_id,
            task_id,
            session_id: self.session_id,
        })
    }

    fn take_any(&mut self) -> Option<TaskAssignment> {
        while let Some(rg_id) = self.backlog.group_ring.pop_front() {
            if let Some(assignment) = self.take(rg_id) {
                self.backlog.group_ring.push_back(rg_id);
                return Some(assignment);
            }
            if let Some(group) = self.backlog.groups.get_mut(&rg_id) {
                group.is_listed = false;
            }
        }
        None
    }

    fn serve_waiting(&mut self, rg_id: ResourceGroupId) {
        while let Some(key) = [Some(rg_id), None]
            .into_iter()
            .find(|key| self.waiting.contains_key(key))
            && let Some(assignment) = self.take(rg_id)
        {
            let ticket = *self.waiting[&key]
                .first_key_value()
                .expect("a listed set of requests should not be empty")
                .0;
            self.remove_waiting(key, ticket)
                .expect("a listed request should have a sender")
                .send(assignment)
                .expect("a listed request should still be waiting");
        }
    }

    fn add_waiting(
        &mut self,
        key: Option<ResourceGroupId>,
        sender: oneshot::Sender<TaskAssignment>,
    ) -> u64 {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.waiting.entry(key).or_default().insert(ticket, sender);
        ticket
    }

    fn remove_waiting(
        &mut self,
        key: Option<ResourceGroupId>,
        ticket: u64,
    ) -> Option<oneshot::Sender<TaskAssignment>> {
        let Entry::Occupied(mut requests) = self.waiting.entry(key) else {
            return None;
        };
        let sender = requests.get_mut().remove(&ticket);
        if requests.get().is_empty() {
            requests.remove();
        }
        sender
    }

    fn buffer_tasks(&mut self, rg_id: ResourceGroupId, job_id: JobId, task_indices: &[TaskIndex]) {
        let is_new = !self.backlog.jobs.contains_key(&job_id);
        let group = self.backlog.list_group(rg_id);
        if is_new {
            group.job_ring.push_back(job_id);
        }
        let job = self.backlog.jobs.entry(job_id).or_default();
        let num_buffered = job.tasks.len();
        for task_index in task_indices {
            if job.buffered.insert(*task_index) {
                job.tasks.push_back(*task_index);
            }
        }
        self.num_buffered
            .fetch_add(job.tasks.len() - num_buffered, Ordering::Relaxed);
    }

    fn remove_job(&mut self, job_id: JobId) -> Option<Job> {
        let job = self.backlog.jobs.remove(&job_id)?;
        self.num_buffered
            .fetch_sub(job.tasks.len(), Ordering::Relaxed);
        Some(job)
    }
}

#[derive(Default)]
struct Backlog {
    groups: HashMap<ResourceGroupId, Group>,
    group_ring: VecDeque<ResourceGroupId>,
    jobs: HashMap<JobId, Job>,
}

impl Backlog {
    fn new(num_reserved_jobs: usize) -> Self {
        Self {
            jobs: HashMap::with_capacity(num_reserved_jobs),
            ..Self::default()
        }
    }

    fn list_group(&mut self, rg_id: ResourceGroupId) -> &mut Group {
        let group = self.groups.entry(rg_id).or_default();
        if !group.is_listed {
            group.is_listed = true;
            self.group_ring.push_back(rg_id);
        }
        group
    }
}

#[derive(Default)]
struct Group {
    finalizations: VecDeque<(JobId, TaskId)>,
    job_ring: VecDeque<JobId>,
    is_listed: bool,
}

impl Group {
    fn take_task(&mut self, jobs: &mut HashMap<JobId, Job>) -> Option<(JobId, TaskIndex)> {
        loop {
            let job_id = self.job_ring.pop_front()?;
            let Entry::Occupied(mut job) = jobs.entry(job_id) else {
                continue;
            };
            let task_index = job
                .get_mut()
                .tasks
                .pop_front()
                .expect("a buffered job should have a task");
            job.get_mut().buffered.remove(task_index);
            if job.get().tasks.is_empty() {
                job.remove();
            } else {
                self.job_ring.push_back(job_id);
            }
            return Some((job_id, task_index));
        }
    }
}

#[derive(Default)]
struct Job {
    tasks: VecDeque<TaskIndex>,
    buffered: TaskIndexSet,
}

async fn yield_periodically(num_applied: &mut usize) {
    *num_applied += 1;
    if num_applied.is_multiple_of(NUM_ENTRIES_PER_YIELD) {
        yield_now().await;
    }
}
