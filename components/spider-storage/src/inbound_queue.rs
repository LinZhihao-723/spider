//! In-memory inbound queue for schedulable tasks.
//!
//! The queue is a set of five independent MPMC async channels — unbounded ones for regular tasks,
//! control tasks, commit tasks, and cleanup tasks, and a bounded one for the IDs of terminated
//! jobs. Each task channel carries an [`InboundQueueEntry`] parameterized by the lane-specific task
//! kind: [`TaskIndex`] for the regular and the control lane, [`CommitTaskMarker`] for the commit
//! lane, and [`CleanupTaskMarker`] for the cleanup lane.
//!
//! [`InboundQueueSender`] routes each send to the matching channel, and
//! [`InboundQueueReceiverHandle`] exposes three `recv_*` methods that each read from one task
//! channel with a `(max_items, wait_duration)` signature, where the control tasks count as regular
//! ones, and a `try_drain` method that reads from all channels without waiting.

use std::sync::Arc;
use std::time::Duration;

use async_channel::Receiver;
use async_channel::Sender;
use async_channel::TryRecvError;
use async_trait::async_trait;
use futures_util::future::select_all;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use tokio::sync::Notify;

use crate::cache::error::InternalError;

/// Marker type for commit-task inbound-queue entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommitTaskMarker;

/// Marker type for cleanup-task inbound-queue entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CleanupTaskMarker;

/// An inbound queue entry.
///
/// # Type Parameters
///
/// * `TaskKind` - The per-lane task specifier:
///   * [`TaskIndex`] for regular tasks,
///   * [`CommitTaskMarker`] for commit tasks, and
///   * [`CleanupTaskMarker`] for cleanup tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InboundQueueEntry<TaskKind> {
    /// The owning resource group for the ready job.
    pub resource_group_id: ResourceGroupId,
    /// The job that became schedulable.
    pub job_id: JobId,
    /// The per-lane task specifier.
    pub task_kind: TaskKind,
}

impl<TaskKind> InboundQueueEntry<TaskKind> {
    const fn with_task_id(&self, task_id: TaskId) -> InboundQueueEntry<TaskId> {
        InboundQueueEntry {
            resource_group_id: self.resource_group_id,
            job_id: self.job_id,
            task_kind: task_id,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InboundBatch {
    pub seq: u64,
    pub terminated_job_ids: Vec<JobId>,
    pub control_tasks: Vec<InboundQueueEntry<TaskIndex>>,
    pub tasks: Vec<InboundQueueEntry<TaskId>>,
}

impl InboundBatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.terminated_job_ids.is_empty() && self.control_tasks.is_empty() && self.tasks.is_empty()
    }
}

/// Connector for publishing task execution events to the inbound queue.
///
/// This trait is invoked by the cache layer to enqueue tasks that are ready for scheduling.
#[async_trait]
pub trait InboundQueueSender: Clone + Send + Sync {
    /// Enqueues a batch of tasks for the specified job which are ready to be scheduled. Each task
    /// index becomes one entry on the task lane.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The owning resource group ID.
    /// * `job_id` - The job ID.
    /// * `task_indices` - The indices of the tasks that are ready.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError`] if enqueuing fails.
    async fn send_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError>;

    /// Like [`Self::send_task_ready`], for tasks of the class
    /// [`TaskClass::Control`](spider_core::task::TaskClass::Control).
    async fn send_control_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        self.send_task_ready(resource_group_id, job_id, task_indices)
            .await
    }

    /// Enqueues a signal indicating that the commit task of the given job is ready to be scheduled.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The owning resource group ID.
    /// * `job_id` - The job ID.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError`] if enqueuing fails.
    async fn send_commit_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError>;

    /// Enqueues a signal indicating that the cleanup task of the given job is ready to be
    /// scheduled.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The owning resource group ID.
    /// * `job_id` - The job ID.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError`] if enqueuing fails.
    async fn send_cleanup_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError>;

    /// Enqueues a signal indicating that the given job has failed or has been cancelled.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The job ID.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError`] if enqueuing fails.
    async fn send_job_terminated(&self, _job_id: JobId) -> Result<(), InternalError> {
        Ok(())
    }
}

/// A shareable inbound-queue sender backed by five MPMC channels.
#[derive(Clone)]
pub struct InboundQueueSenderHandle {
    task: Sender<InboundQueueEntry<TaskIndex>>,
    control: Sender<InboundQueueEntry<TaskIndex>>,
    commit: Sender<InboundQueueEntry<CommitTaskMarker>>,
    cleanup: Sender<InboundQueueEntry<CleanupTaskMarker>>,
    terminated: Sender<JobId>,
    arrival: Arc<Notify>,
}

#[async_trait]
impl InboundQueueSender for InboundQueueSenderHandle {
    async fn send_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        self.send_tasks(&self.task, resource_group_id, job_id, task_indices)
    }

    async fn send_control_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        self.send_tasks(&self.control, resource_group_id, job_id, task_indices)
    }

    async fn send_commit_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError> {
        let entry = InboundQueueEntry {
            resource_group_id,
            job_id,
            task_kind: CommitTaskMarker,
        };
        self.commit
            .try_send(entry)
            .map_err(|_| InternalError::InboundQueueChannelClosed)?;
        self.arrival.notify_waiters();
        Ok(())
    }

    async fn send_cleanup_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError> {
        let entry = InboundQueueEntry {
            resource_group_id,
            job_id,
            task_kind: CleanupTaskMarker,
        };
        self.cleanup
            .try_send(entry)
            .map_err(|_| InternalError::InboundQueueChannelClosed)?;
        self.arrival.notify_waiters();
        Ok(())
    }

    async fn send_job_terminated(&self, job_id: JobId) -> Result<(), InternalError> {
        self.terminated
            .force_send(job_id)
            .map_err(|_| InternalError::InboundQueueChannelClosed)?;
        self.arrival.notify_waiters();
        Ok(())
    }
}

impl InboundQueueSenderHandle {
    fn send_tasks(
        &self,
        lane: &Sender<InboundQueueEntry<TaskIndex>>,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        for task_index in task_indices {
            lane.try_send(InboundQueueEntry {
                resource_group_id,
                job_id,
                task_kind: task_index,
            })
            .map_err(|_| InternalError::InboundQueueChannelClosed)?;
        }
        self.arrival.notify_waiters();
        Ok(())
    }
}

/// A cloneable inbound-queue receiver that reads from all five lanes.
///
/// Multiple consumers can clone this handle and concurrently receive from any lane; each entry is
/// delivered to exactly one consumer.
#[derive(Clone)]
pub struct InboundQueueReceiverHandle {
    task: Receiver<InboundQueueEntry<TaskIndex>>,
    control: Receiver<InboundQueueEntry<TaskIndex>>,
    commit: Receiver<InboundQueueEntry<CommitTaskMarker>>,
    cleanup: Receiver<InboundQueueEntry<CleanupTaskMarker>>,
    terminated: Receiver<JobId>,
    arrival: Arc<Notify>,
}

impl InboundQueueReceiverHandle {
    /// Receives up to `max_items` regular task entries, those of control tasks first, within a
    /// total time interval specified by `wait`.
    ///
    /// # Returns
    ///
    /// The inbound queue entries received from the inbound queue, up to `max_items`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`recv_batch`]'s errors.
    pub async fn recv_tasks(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<TaskIndex>>, InternalError> {
        recv_batch([&self.control, &self.task], max_items, wait).await
    }

    /// Receives up to `max_items` commit task entries within a total time interval specified by
    /// `wait`.
    ///
    /// # Returns
    ///
    /// The inbound queue entries received from the inbound queue, up to `max_items`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`recv_batch`]'s errors.
    pub async fn recv_commits(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<CommitTaskMarker>>, InternalError> {
        recv_batch([&self.commit], max_items, wait).await
    }

    /// Receives up to `max_items` cleanup task entries within a total time interval specified by
    /// `wait`.
    ///
    /// # Returns
    ///
    /// The inbound queue entries received from the inbound queue, up to `max_items`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`recv_batch`]'s errors.
    pub async fn recv_cleanups(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<CleanupTaskMarker>>, InternalError> {
        recv_batch([&self.cleanup], max_items, wait).await
    }

    /// Receives the queued entries of all lanes without waiting.
    ///
    /// # Returns
    ///
    /// Up to `max_terminations` terminated jobs and `max_entries` tasks, of which up to `max_ready`
    /// are regular tasks that aren't control tasks, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`drain_lane`]'s errors.
    pub fn try_drain(
        &self,
        max_ready: usize,
        max_entries: usize,
        max_terminations: usize,
    ) -> Result<InboundBatch, InternalError> {
        let terminated_job_ids = drain_lane(&self.terminated, max_terminations)?;
        let mut tasks: Vec<_> = drain_lane(&self.cleanup, max_entries)?
            .into_iter()
            .map(|entry| entry.with_task_id(TaskId::Cleanup))
            .collect();
        tasks.extend(
            drain_lane(&self.commit, max_entries - tasks.len())?
                .into_iter()
                .map(|entry| entry.with_task_id(TaskId::Commit)),
        );
        let control_tasks = drain_lane(&self.control, max_entries - tasks.len())?;
        let max_ready = max_ready.min(max_entries - tasks.len() - control_tasks.len());
        tasks.extend(
            drain_lane(&self.task, max_ready)?
                .into_iter()
                .map(|entry| entry.with_task_id(TaskId::Index(entry.task_kind))),
        );
        Ok(InboundBatch {
            seq: 0,
            terminated_job_ids,
            control_tasks,
            tasks,
        })
    }

    #[must_use]
    pub fn arrival(&self) -> &Notify {
        &self.arrival
    }
}

/// Factory function.
///
/// Creates an inbound queue and returns its paired sender and receiver handles.
///
/// # Returns
///
/// A tuple containing:
///
/// * The sender handle of the inbound queue.
/// * The receiver handle of the inbound queue.
#[must_use]
pub fn create_inbound_queue() -> (InboundQueueSenderHandle, InboundQueueReceiverHandle) {
    let (task_tx, task_rx) = async_channel::unbounded();
    let (control_tx, control_rx) = async_channel::unbounded();
    let (commit_tx, commit_rx) = async_channel::unbounded();
    let (cleanup_tx, cleanup_rx) = async_channel::unbounded();
    let (terminated_tx, terminated_rx) = async_channel::bounded(TERMINATION_LANE_CAPACITY);
    let arrival = Arc::new(Notify::new());

    let sender = InboundQueueSenderHandle {
        task: task_tx,
        control: control_tx,
        commit: commit_tx,
        cleanup: cleanup_tx,
        terminated: terminated_tx,
        arrival: arrival.clone(),
    };
    let receiver = InboundQueueReceiverHandle {
        task: task_rx,
        control: control_rx,
        commit: commit_rx,
        cleanup: cleanup_rx,
        terminated: terminated_rx,
        arrival,
    };
    (sender, receiver)
}

const TERMINATION_LANE_CAPACITY: usize = 65_536;

/// Receives up to `max_items` entries from `lanes` within a total time interval specified by
/// `wait`. An entry of an earlier lane goes before those of later ones.
///
/// The call collects entries until either `max_items` have been received or the `wait` budget
/// elapses — whichever happens first. The budget is shared across all receives, not reset per
/// entry.
///
/// # Type Parameters
///
/// * `TaskKind` - The task type specifier.
///
/// # Returns
///
/// The inbound queue entries received from the lanes, up to `max_items`.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`InternalError::InboundQueueChannelClosed`] if a channel is closed and all are empty. In a
///   healthy storage service, the channel should only be closed when the service is shutting down.
async fn recv_batch<TaskKind, const NUM_LANES: usize>(
    lanes: [&Receiver<InboundQueueEntry<TaskKind>>; NUM_LANES],
    max_items: usize,
    wait: Duration,
) -> Result<Vec<InboundQueueEntry<TaskKind>>, InternalError> {
    if max_items == 0 {
        return Ok(Vec::new());
    }

    let deadline = tokio::time::Instant::now() + wait;
    let mut entries = Vec::with_capacity(max_items);
    while entries.len() < max_items {
        let received = select_all(lanes.map(|lane| Box::pin(lane.recv())));
        if let Ok((result, ..)) = tokio::time::timeout_at(deadline, received).await {
            let entry = result
                .ok()
                .or_else(|| lanes.iter().find_map(|lane| lane.try_recv().ok()))
                .ok_or(InternalError::InboundQueueChannelClosed)?;
            entries.push(entry);
        } else {
            // Timeout
            break;
        }
    }
    Ok(entries)
}

/// Receives up to `max_items` entries from a lane without waiting.
///
/// # Type Parameters
///
/// * `EntryType` - The type of the lane's entries.
///
/// # Returns
///
/// The received entries on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`InternalError::InboundQueueChannelClosed`] if the channel is closed.
fn drain_lane<EntryType>(
    receiver: &Receiver<EntryType>,
    max_items: usize,
) -> Result<Vec<EntryType>, InternalError> {
    let mut entries = Vec::with_capacity(max_items.min(receiver.len()));
    while entries.len() < max_items {
        match receiver.try_recv() {
            Ok(entry) => entries.push(entry),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Closed) => return Err(InternalError::InboundQueueChannelClosed),
        }
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn recv_returns_early_when_max_items_reached() -> anyhow::Result<()> {
        let (sender, receiver) = create_inbound_queue();

        let resource_group_id = ResourceGroupId::default();
        let job_id = JobId::default();
        let task_indices: Vec<TaskIndex> = vec![1, 2, 3, 4];

        let send_handle = tokio::spawn({
            let task_indices = task_indices.clone();
            async move {
                sender
                    .send_task_ready(resource_group_id, job_id, task_indices)
                    .await
            }
        });

        let long_wait = Duration::from_secs(10);
        let start = std::time::Instant::now();
        let entries = receiver.recv_tasks(task_indices.len(), long_wait).await?;
        let elapsed = start.elapsed();

        assert_eq!(entries.len(), task_indices.len());
        assert!(
            elapsed < long_wait,
            "recv should return as soon as max_items is reached",
        );

        send_handle.await??;

        let received_indices: Vec<TaskIndex> = entries
            .iter()
            .map(|entry| {
                assert_eq!(entry.resource_group_id, resource_group_id);
                assert_eq!(entry.job_id, job_id);
                entry.task_kind
            })
            .collect();
        assert_eq!(received_indices, task_indices);
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn recv_returns_empty_when_wait_elapses() -> anyhow::Result<()> {
        let (_sender, receiver) = create_inbound_queue();

        let wait = Duration::from_millis(50);
        let start = std::time::Instant::now();
        let entries = receiver.recv_tasks(5, wait).await?;
        let elapsed = start.elapsed();

        assert_eq!(entries, [] as [InboundQueueEntry<TaskIndex>; 0]);
        assert!(
            elapsed >= wait,
            "recv should block for the full wait duration when no entries arrive",
        );
        Ok(())
    }

    #[tokio::test]
    async fn sends_never_wait_for_a_lane_that_nobody_polls() -> anyhow::Result<()> {
        const NUM_ENTRIES_PER_LANE: usize = 100_000;

        let (sender, receiver) = create_inbound_queue();
        let resource_group_id = ResourceGroupId::default();
        let job_id = JobId::default();
        tokio::time::timeout(Duration::from_secs(10), async {
            sender
                .send_task_ready(
                    resource_group_id,
                    job_id,
                    (0..NUM_ENTRIES_PER_LANE).collect(),
                )
                .await?;
            for _ in 0..NUM_ENTRIES_PER_LANE {
                sender.send_commit_ready(resource_group_id, job_id).await?;
                sender.send_cleanup_ready(resource_group_id, job_id).await?;
            }
            anyhow::Ok(())
        })
        .await??;

        let wait = Duration::from_secs(1);
        let task_indices: Vec<TaskIndex> = receiver
            .recv_tasks(NUM_ENTRIES_PER_LANE, wait)
            .await?
            .into_iter()
            .map(|entry| entry.task_kind)
            .collect();
        assert_eq!(task_indices, (0..NUM_ENTRIES_PER_LANE).collect::<Vec<_>>());
        assert_eq!(
            receiver
                .recv_commits(NUM_ENTRIES_PER_LANE, wait)
                .await?
                .len(),
            NUM_ENTRIES_PER_LANE
        );
        assert_eq!(
            receiver
                .recv_cleanups(NUM_ENTRIES_PER_LANE, wait)
                .await?
                .len(),
            NUM_ENTRIES_PER_LANE
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_send_after_the_receiver_is_dropped_fails_with_a_closed_lane() -> anyhow::Result<()> {
        let (sender, receiver) = create_inbound_queue();
        drop(receiver);
        let resource_group_id = ResourceGroupId::default();
        let job_id = JobId::default();
        for result in [
            sender
                .send_task_ready(resource_group_id, job_id, vec![0])
                .await,
            sender.send_commit_ready(resource_group_id, job_id).await,
            sender.send_cleanup_ready(resource_group_id, job_id).await,
            sender.send_job_terminated(job_id).await,
        ] {
            assert!(
                matches!(result, Err(InternalError::InboundQueueChannelClosed)),
                "a send into a closed lane should fail, got {result:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn try_drain_limits_all_tasks_and_takes_regular_tasks_last() -> anyhow::Result<()> {
        let (sender, receiver) = create_inbound_queue();
        let resource_group_id = ResourceGroupId::default();
        let job_id = JobId::default();
        sender
            .send_task_ready(resource_group_id, job_id, (0..4).collect())
            .await?;
        for _ in 0..2 {
            sender.send_commit_ready(resource_group_id, job_id).await?;
            sender.send_cleanup_ready(resource_group_id, job_id).await?;
            sender.send_job_terminated(job_id).await?;
        }

        let drain = |max_ready, max_entries, max_terminations| -> anyhow::Result<_> {
            let batch = receiver.try_drain(max_ready, max_entries, max_terminations)?;
            let task_ids: Vec<_> = batch.tasks.iter().map(|entry| entry.task_kind).collect();
            Ok((batch.terminated_job_ids.len(), task_ids))
        };
        assert_eq!(
            drain(4, 3, 1)?,
            (1, vec![TaskId::Cleanup, TaskId::Cleanup, TaskId::Commit])
        );
        assert_eq!(
            drain(4, 3, 1)?,
            (1, vec![TaskId::Commit, TaskId::Index(0), TaskId::Index(1)])
        );
        assert_eq!(drain(1, 3, 1)?, (0, vec![TaskId::Index(2)]));
        assert_eq!(drain(4, 3, 1)?, (0, vec![TaskId::Index(3)]));
        assert_eq!(drain(4, 3, 1)?, (0, vec![]));
        Ok(())
    }

    #[tokio::test]
    async fn control_tasks_go_before_regular_ones_and_ignore_their_limit() -> anyhow::Result<()> {
        let (sender, receiver) = create_inbound_queue();
        let resource_group_id = ResourceGroupId::default();
        let job_id = JobId::default();
        let wait = Duration::from_millis(50);
        let indices = |entries: &[InboundQueueEntry<TaskIndex>]| -> Vec<TaskIndex> {
            entries.iter().map(|entry| entry.task_kind).collect()
        };
        for is_legacy in [true, false] {
            sender
                .send_task_ready(resource_group_id, job_id, (0..4).collect())
                .await?;
            sender
                .send_control_task_ready(resource_group_id, job_id, vec![7, 8])
                .await?;
            if is_legacy {
                assert_eq!(indices(&receiver.recv_tasks(3, wait).await?), [7, 8, 0]);
                assert_eq!(indices(&receiver.recv_tasks(9, wait).await?), [1, 2, 3]);
                continue;
            }
            let batch = receiver.try_drain(0, 9, 0)?;
            assert_eq!(indices(&batch.control_tasks), [7, 8]);
            assert!(batch.tasks.is_empty() && !batch.is_empty());
            assert_eq!(receiver.try_drain(9, 9, 0)?.tasks.len(), 4);
        }

        let waiting = tokio::spawn({
            let receiver = receiver.clone();
            async move { receiver.recv_tasks(1, Duration::from_secs(5)).await }
        });
        tokio::time::sleep(wait).await;
        sender
            .send_control_task_ready(resource_group_id, job_id, vec![9])
            .await?;
        assert_eq!(indices(&waiting.await??), [9]);
        Ok(())
    }

    #[tokio::test]
    async fn a_full_termination_lane_drops_its_oldest_entries_without_waiting() -> anyhow::Result<()>
    {
        const NUM_DROPPED: usize = 10;
        const NUM_SENT: usize = TERMINATION_LANE_CAPACITY + NUM_DROPPED;

        let (sender, receiver) = create_inbound_queue();
        let job_ids: Vec<JobId> = (0..NUM_SENT as u64).map(JobId::from).collect();
        tokio::time::timeout(Duration::from_secs(10), async {
            for job_id in &job_ids {
                sender.send_job_terminated(*job_id).await?;
            }
            anyhow::Ok(())
        })
        .await??;

        let batch = receiver.try_drain(0, 0, NUM_SENT)?;
        assert_eq!(batch.terminated_job_ids, job_ids[NUM_DROPPED..]);
        Ok(())
    }
}
