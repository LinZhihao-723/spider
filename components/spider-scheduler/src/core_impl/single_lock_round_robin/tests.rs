//! Unit tests for the single-lock round-robin scheduler core.

use std::collections::HashMap;
use std::collections::HashSet;
use std::future::Future;
use std::ops::Range;
use std::pin::pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;
use std::time::Duration;

use rand::Rng;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

use super::Queue;
use super::SingleLockRoundRobin;
use super::SingleLockRoundRobinConfig;
use crate::core::SchedulerCore;
use crate::core::TaskAssignmentIdIssuer;
use crate::core_impl::inbound_queue_reader::test_harness::DEFAULT_SESSION_ID;
use crate::core_impl::inbound_queue_reader::test_harness::MockStorageClient;
use crate::core_impl::inbound_queue_reader::test_harness::make_entry;
use crate::dispatch_queue::DispatchQueueHandle;
use crate::error::SchedulerError;
use crate::types::InboundEntry;
use crate::types::InboundUpdate;
use crate::types::ReadyJobBatch;
use crate::types::TaskAssignment;

const RG_A: ResourceGroupId = ResourceGroupId::from(0);
const RG_B: ResourceGroupId = ResourceGroupId::from(1);

const JOB_A: JobId = JobId::from(100);
const JOB_B: JobId = JobId::from(101);
const JOB_C: JobId = JobId::from(102);
const LATE_JOB: JobId = JobId::from(999_999);

/// How long a request waits that is expected to be served.
const SERVED_WAIT: Duration = Duration::from_secs(3);

/// How long a state is awaited.
const STATE_TIMEOUT: Duration = Duration::from_secs(3);

/// The number of seconds the stress test runs unless [`STRESS_DURATION_ENV`] names another one.
const DEFAULT_STRESS_DURATION_SEC: u64 = 5;

const STRESS_DURATION_ENV: &str = "SPIDER_SCHEDULER_STRESS_SEC";

/// A core that only runs when a test calls [`Self::apply`].
struct ManualCore {
    core: SingleLockRoundRobin,
    queue: Queue,
}

impl ManualCore {
    fn new() -> Self {
        let core = SingleLockRoundRobin::new(SingleLockRoundRobinConfig::default());
        let queue = core.queue.clone();
        Self { core, queue }
    }

    fn apply(&mut self, update: InboundUpdate) {
        poll_to_end(self.core.apply(update));
    }

    async fn poll(&self, rg_id: Option<ResourceGroupId>) -> Option<TaskAssignment> {
        poll(&self.queue, rg_id).await
    }

    fn start(self) -> RunningCore {
        let (inbound_sender, inbound_receiver) = mpsc::channel(2);
        let (reschedule_queue_sender, reschedule_queue_reader) = mpsc::unbounded_channel();
        let cancellation_token = CancellationToken::new();
        RunningCore {
            queue: self.queue,
            inbound_sender,
            reschedule_queue_sender,
            cancellation_token: cancellation_token.clone(),
            join_handle: tokio::spawn(self.core.run(
                inbound_receiver,
                reschedule_queue_reader,
                cancellation_token,
            )),
        }
    }
}

struct RunningCore {
    queue: Queue,
    inbound_sender: mpsc::Sender<Result<InboundUpdate, SchedulerError>>,
    reschedule_queue_sender: mpsc::UnboundedSender<TaskAssignment>,
    cancellation_token: CancellationToken,
    join_handle: JoinHandle<Result<(), SchedulerError>>,
}

impl RunningCore {
    async fn send(&self, update: InboundUpdate) {
        self.inbound_sender
            .send(Ok(update))
            .await
            .expect("the core should be running");
    }

    async fn stop(self) -> anyhow::Result<()> {
        self.cancellation_token.cancel();
        self.join_handle.await??;
        Ok(())
    }
}

impl Queue {
    fn num_buffered(&self) -> usize {
        self.lock().num_buffered.load(Ordering::Relaxed)
    }

    fn num_waiting(&self, rg_id: Option<ResourceGroupId>) -> usize {
        self.lock()
            .waiting
            .get(&rg_id)
            .map_or(0, std::collections::BTreeMap::len)
    }

    /// Asserts that nothing is buffered and that no request is waiting.
    fn assert_is_empty(&self) {
        let state = self.lock();
        assert!(state.waiting.is_empty());
        assert!(state.backlog.jobs.is_empty());
        assert!(
            state
                .backlog
                .groups
                .values()
                .all(|group| group.finalizations.is_empty())
        );
        assert_eq!(state.num_buffered.load(Ordering::Relaxed), 0);
    }
}

/// A task as the stress test tracks it.
type StressTask = (SessionId, JobId, TaskId);

/// One random run of a core against random requests.
struct StressRound {
    num_general: usize,
    num_pinned: Vec<usize>,
    is_cancelling: bool,
}

impl StressRound {
    const NUM_JOBS: u64 = 40;

    async fn run(&self) -> anyhow::Result<()> {
        let rg_ids: Vec<ResourceGroupId> = (0..self.num_pinned.len())
            .map(|group| ResourceGroupId::from(u64::try_from(group).expect("small value")))
            .collect();
        let core = ManualCore::new().start();
        let delivered: Arc<Mutex<HashMap<StressTask, usize>>> = Arc::default();
        let is_stopped = Arc::new(AtomicBool::new(false));
        let num_misrouted = Arc::new(AtomicUsize::new(0));
        let consumers: Vec<_> = std::iter::repeat_n(None, self.num_general)
            .chain(
                rg_ids
                    .iter()
                    .zip(&self.num_pinned)
                    .flat_map(|(rg_id, num_pinned)| std::iter::repeat_n(Some(*rg_id), *num_pinned)),
            )
            .map(|rg_id| {
                let consumer = StressConsumer {
                    queue: core.queue.clone(),
                    reschedule_queue_sender: core.reschedule_queue_sender.clone(),
                    rg_id,
                    is_cancelling: self.is_cancelling,
                    delivered: Arc::clone(&delivered),
                    num_misrouted: Arc::clone(&num_misrouted),
                    is_stopped: Arc::clone(&is_stopped),
                };
                tokio::spawn(consumer.run())
            })
            .collect();

        let expected = self.produce(&core, &rg_ids).await;
        let is_complete = || {
            let delivered = delivered.lock().expect("lock should not be poisoned");
            expected.iter().all(|task| delivered.contains_key(task))
        };
        let deadline = Instant::now() + STATE_TIMEOUT;
        while !is_complete() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        is_stopped.store(true, Ordering::Relaxed);
        for consumer in consumers {
            consumer.await?;
        }
        let queue = core.queue.clone();
        core.stop().await?;

        let delivered = delivered.lock().expect("lock should not be poisoned");
        let num_missing = expected
            .iter()
            .filter(|task| !delivered.contains_key(task))
            .count();
        assert_eq!(num_missing, 0, "of {} live tasks", expected.len());
        assert!(delivered.values().all(|count| *count == 1));
        drop(delivered);
        assert_eq!(num_misrouted.load(Ordering::Relaxed), 0);
        queue.assert_is_empty();
        Ok(())
    }

    /// # Returns
    ///
    /// The tasks that have to be delivered: those of the last session, without the regular tasks of
    /// jobs that were closed.
    async fn produce(&self, core: &RunningCore, rg_ids: &[ResourceGroupId]) -> Vec<StressTask> {
        let mut session_id = DEFAULT_SESSION_ID;
        let mut expected = Vec::new();
        for job_index in 0..Self::NUM_JOBS {
            let job_id = JobId::from(job_index);
            // The last job shows that everything before it was applied.
            let is_last = job_index == Self::NUM_JOBS - 1;
            if rand::rng().random_bool(0.02) {
                session_id += 1;
                expected.clear();
            }
            let group = loop {
                let group = rand::rng().random_range(0..rg_ids.len());
                if self.num_general > 0 || self.num_pinned[group] > 0 {
                    break group;
                }
            };
            let num_tasks = if rand::rng().random_bool(0.1) {
                3_000
            } else {
                rand::rng().random_range(1..40)
            };
            core.send(InboundUpdate {
                session_id,
                ..ready(rg_ids[group], job_id, 0..num_tasks)
            })
            .await;
            let fate = rand::rng().random_range(0..10);
            if !is_last && fate == 0 {
                Self::random_pause().await;
                core.send(InboundUpdate {
                    session_id,
                    ..terminated(job_id)
                })
                .await;
            } else if !is_last && fate == 1 {
                Self::random_pause().await;
                core.send(InboundUpdate {
                    session_id,
                    ..finalizing(vec![make_entry(rg_ids[group], job_id, TaskId::Commit)])
                })
                .await;
                expected.push((session_id, job_id, TaskId::Commit));
            } else {
                expected.extend(
                    (0..num_tasks)
                        .map(|task_index| (session_id, job_id, TaskId::Index(task_index))),
                );
            }
            if rand::rng().random_bool(0.3) {
                Self::random_pause().await;
            }
        }
        expected
    }

    async fn random_pause() {
        let pause = rand::rng().random_range(0..1_500);
        tokio::time::sleep(Duration::from_micros(pause)).await;
    }
}

struct StressConsumer {
    queue: Queue,
    reschedule_queue_sender: mpsc::UnboundedSender<TaskAssignment>,
    rg_id: Option<ResourceGroupId>,
    is_cancelling: bool,
    delivered: Arc<Mutex<HashMap<StressTask, usize>>>,
    num_misrouted: Arc<AtomicUsize>,
    is_stopped: Arc<AtomicBool>,
}

impl StressConsumer {
    async fn run(self) {
        /// Longer than a round, so that a stranded assignment is not found by a new request.
        const WAIT: Duration = Duration::from_secs(60);
        while !self.is_stopped.load(Ordering::Relaxed) {
            let request = dequeue(&self.queue, self.rg_id, WAIT);
            let assignment = if self.is_cancelling && rand::rng().random_bool(0.5) {
                let cancelled_after = Duration::from_micros(rand::rng().random_range(0..3_000));
                timeout(cancelled_after, request).await.ok().flatten()
            } else {
                tokio::select! {
                    assignment = request => assignment,
                    () = self.stopped() => None,
                }
            };
            let Some(assignment) = assignment else {
                tokio::task::yield_now().await;
                continue;
            };
            if self
                .rg_id
                .is_some_and(|rg_id| rg_id != assignment.resource_group_id)
            {
                self.num_misrouted.fetch_add(1, Ordering::Relaxed);
            }
            if rand::rng().random_bool(0.05) {
                self.reschedule_queue_sender
                    .send(assignment)
                    .expect("the core should be running");
                continue;
            }
            *self
                .delivered
                .lock()
                .expect("lock should not be poisoned")
                .entry((assignment.session_id, assignment.job_id, assignment.task_id))
                .or_default() += 1;
            if rand::rng().random_bool(0.1) {
                let busy_for = rand::rng().random_range(0..500);
                tokio::time::sleep(Duration::from_micros(busy_for)).await;
            }
        }
    }

    async fn stopped(&self) {
        while !self.is_stopped.load(Ordering::Relaxed) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

async fn dequeue(
    queue: &Queue,
    rg_id: Option<ResourceGroupId>,
    wait: Duration,
) -> Option<TaskAssignment> {
    queue
        .dequeue(rg_id, wait)
        .await
        .expect("a dequeue should not fail")
}

async fn poll(queue: &Queue, rg_id: Option<ResourceGroupId>) -> Option<TaskAssignment> {
    dequeue(queue, rg_id, Duration::ZERO).await
}

fn spawn_request(
    queue: &Queue,
    rg_id: Option<ResourceGroupId>,
) -> JoinHandle<Option<TaskAssignment>> {
    let queue = queue.clone();
    tokio::spawn(async move { dequeue(&queue, rg_id, SERVED_WAIT).await })
}

async fn count_dispatches_until(
    core: &ManualCore,
    rg_id: Option<ResourceGroupId>,
    job_id: JobId,
    max_dispatches: usize,
) {
    for _ in 0..max_dispatches {
        let assignment = core.poll(rg_id).await.expect("the queue should be filled");
        if assignment.job_id == job_id {
            return;
        }
    }
    panic!("{job_id} is not among {max_dispatches} dispatches");
}

fn ready(rg_id: ResourceGroupId, job_id: JobId, task_indices: Range<TaskIndex>) -> InboundUpdate {
    ready_jobs([(rg_id, job_id, task_indices)])
}

fn ready_jobs<Jobs: IntoIterator<Item = (ResourceGroupId, JobId, Range<TaskIndex>)>>(
    jobs: Jobs,
) -> InboundUpdate {
    InboundUpdate {
        ready: jobs
            .into_iter()
            .map(|(resource_group_id, job_id, task_indices)| ReadyJobBatch {
                resource_group_id,
                job_id,
                task_indices: task_indices.collect(),
            })
            .collect(),
        ..InboundUpdate::default()
    }
}

fn terminated(job_id: JobId) -> InboundUpdate {
    InboundUpdate {
        terminated_job_ids: vec![job_id],
        ..InboundUpdate::default()
    }
}

fn finalizing(entries: Vec<InboundEntry>) -> InboundUpdate {
    InboundUpdate {
        finalizations: entries,
        ..InboundUpdate::default()
    }
}

/// Runs a future that never waits for anything but its next turn.
///
/// # Type Parameters
///
/// * `FutureType` - The type of the future.
///
/// # Returns
///
/// The output of the future.
fn poll_to_end<FutureType: Future>(future: FutureType) -> FutureType::Output {
    let mut future = pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
    }
}

async fn wait_until<Condition: Fn() -> bool + Send + Sync>(
    condition: Condition,
) -> anyhow::Result<()> {
    timeout(STATE_TIMEOUT, async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await?;
    Ok(())
}

/// Waits until a running core has nothing left to do.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(20)).await;
}

#[tokio::test]
async fn finished_job_gives_no_turn_to_its_neighbour() {
    let mut core = ManualCore::new();
    core.apply(ready_jobs([
        (RG_A, JOB_A, 0..100),
        (RG_A, JOB_B, 0..2),
        (RG_A, JOB_C, 0..100),
    ]));
    let mut job_ids = Vec::new();
    for _ in 0..16 {
        let assignment = core.poll(None).await.expect("the queue should be filled");
        job_ids.push(assignment.job_id);
    }
    assert_eq!(&job_ids[..6], [JOB_A, JOB_B, JOB_C, JOB_A, JOB_B, JOB_C]);
    for (job_id, next_job_id) in job_ids[5..].iter().zip(&job_ids[6..]) {
        assert_ne!(job_id, next_job_id, "in {job_ids:?}");
    }
}

#[tokio::test]
async fn small_job_is_served_among_large_ones() {
    const NUM_GENERAL: usize = 64;
    const NUM_TASKS: usize = 10;
    let updates = [
        (ready(RG_A, JOB_A, 0..NUM_TASKS), NUM_TASKS),
        (finalizing(vec![make_entry(RG_A, JOB_A, TaskId::Commit)]), 1),
    ];
    for (update, num_entries) in updates {
        let mut core = ManualCore::new();
        core.apply(ready(RG_B, JOB_B, 0..100_000));
        core.apply(update);
        let mut num_dispatched = 0;
        for _ in 0..NUM_GENERAL {
            let assignment = core.poll(None).await.expect("the queue should be filled");
            num_dispatched += usize::from(assignment.job_id == JOB_A);
        }
        assert_eq!(num_dispatched, num_entries);
    }
}

#[tokio::test]
async fn finalization_closes_the_job_and_goes_first() {
    let commit = make_entry(RG_A, JOB_A, TaskId::Commit);
    let cleanup = make_entry(RG_A, JOB_A, TaskId::Cleanup);
    let mut core = ManualCore::new();
    core.apply(ready(RG_A, JOB_A, 0..100));
    core.apply(ready(RG_A, JOB_B, 0..100));
    core.apply(finalizing(vec![cleanup, commit, commit]));
    for task_id in [TaskId::Commit, TaskId::Cleanup] {
        assert_eq!(
            core.poll(None)
                .await
                .map(|assignment| (assignment.job_id, assignment.task_id)),
            Some((JOB_A, task_id))
        );
    }

    core.apply(finalizing(vec![commit]));
    core.apply(ready(RG_A, JOB_A, 0..100));
    while let Some(assignment) = core.poll(None).await {
        assert_eq!(assignment.job_id, JOB_B);
    }
    core.queue.assert_is_empty();
}

#[tokio::test]
async fn storage_without_long_polls_is_served_by_legacy_polls() -> anyhow::Result<()> {
    let storage_client = MockStorageClient::new();
    storage_client.push_ready_batch(
        DEFAULT_SESSION_ID,
        vec![make_entry(RG_A, JOB_A, TaskId::Index(7))],
    );
    let core = Box::new(SingleLockRoundRobinConfig::default().make_core::<MockStorageClient>());
    let queue = core.get_dispatch_queue_handle();
    let (_reschedule_queue_sender, reschedule_queue_reader) = mpsc::unbounded_channel();
    let cancellation_token = CancellationToken::new();
    let join_handle = tokio::spawn(core.run(
        storage_client.clone(),
        reschedule_queue_reader,
        TaskAssignmentIdIssuer::new(),
        cancellation_token.clone(),
    ));
    let mut task_ids = vec![
        queue
            .dequeue(None, SERVED_WAIT)
            .await?
            .map(|assignment| assignment.task_id),
    ];
    storage_client.push_commit_ready_batch(
        DEFAULT_SESSION_ID,
        vec![make_entry(RG_A, JOB_A, TaskId::Commit)],
    );
    task_ids.push(
        queue
            .dequeue(Some(RG_A), SERVED_WAIT)
            .await?
            .map(|assignment| assignment.task_id),
    );
    assert_eq!(task_ids, [Some(TaskId::Index(7)), Some(TaskId::Commit)]);
    cancellation_token.cancel();
    join_handle.await??;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn waiting_request_is_served_whichever_group_it_asks_for() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 5;
    for rg_id in [None, Some(RG_A)] {
        let core = ManualCore::new().start();
        let request = spawn_request(&core.queue, rg_id);
        wait_until(|| core.queue.num_waiting(rg_id) == 1).await?;
        core.send(ready(RG_A, JOB_A, 0..NUM_TASKS)).await;
        assert_eq!(
            request.await?.map(|assignment| assignment.task_id),
            Some(TaskId::Index(0))
        );
        for task_index in 1..NUM_TASKS {
            let assignment = dequeue(&core.queue, rg_id, SERVED_WAIT).await;
            assert_eq!(
                assignment.map(|assignment| assignment.task_id),
                Some(TaskId::Index(task_index))
            );
        }
        core.queue.assert_is_empty();
        core.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn pinned_request_never_gets_a_task_of_another_group() -> anyhow::Result<()> {
    let mut core = ManualCore::new();
    let request = spawn_request(&core.queue, Some(RG_A));
    wait_until(|| core.queue.num_waiting(Some(RG_A)) == 1).await?;
    core.apply(ready(RG_B, JOB_B, 0..10));
    assert_eq!(core.queue.num_waiting(Some(RG_A)), 1);
    assert_eq!(core.poll(Some(RG_A)).await, None);
    core.apply(ready(RG_A, JOB_A, 0..1));
    assert_eq!(
        request.await?.map(|assignment| assignment.job_id),
        Some(JOB_A)
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn general_requests_never_starve_pinned_ones() -> anyhow::Result<()> {
    const NUM_GENERAL: usize = 64;
    let mut core = ManualCore::new();
    core.apply(ready(RG_A, JOB_A, 0..500_000));
    let is_stopped = Arc::new(AtomicBool::new(false));
    let consumers: Vec<_> = (0..NUM_GENERAL)
        .map(|_| {
            let queue = core.queue.clone();
            let is_stopped = Arc::clone(&is_stopped);
            tokio::spawn(async move {
                while !is_stopped.load(Ordering::Relaxed) {
                    dequeue(&queue, None, Duration::from_millis(50)).await;
                    tokio::task::yield_now().await;
                }
            })
        })
        .collect();
    let mut num_unserved = 0;
    for _ in 0..500 {
        num_unserved += usize::from(core.poll(Some(RG_A)).await.is_none());
    }
    is_stopped.store(true, Ordering::Relaxed);
    for consumer in consumers {
        consumer.await?;
    }
    assert_eq!(num_unserved, 0);
    Ok(())
}

#[tokio::test]
async fn terminated_job_leaves_the_queue_at_once() {
    let mut core = ManualCore::new();
    core.apply(ready(RG_A, JOB_A, 0..10_000));
    core.apply(ready(RG_A, JOB_B, 0..10_000));
    core.apply(terminated(JOB_A));
    core.apply(ready(RG_A, JOB_A, 20_000..20_100));
    assert_eq!(core.queue.num_buffered(), 10_000);
    for _ in 0..10_000 {
        assert_eq!(
            core.poll(None).await.map(|assignment| assignment.job_id),
            Some(JOB_B)
        );
    }
    assert_eq!(core.poll(None).await, None);
    core.queue.assert_is_empty();
}

#[tokio::test]
#[ignore = "a task handed to a waiting request is dispatched even if its job closes first"]
async fn assignment_handed_over_while_its_job_closes_is_dropped() -> anyhow::Result<()> {
    let mut core = ManualCore::new();
    let request = spawn_request(&core.queue, None);
    wait_until(|| core.queue.num_waiting(None) == 1).await?;
    core.apply(ready(RG_A, JOB_A, 0..1));
    core.apply(terminated(JOB_A));
    core.apply(ready(RG_A, JOB_B, 0..1));
    assert_eq!(
        request.await?.map(|assignment| assignment.job_id),
        Some(JOB_B)
    );
    Ok(())
}

#[tokio::test]
#[ignore = "a task handed to a waiting request is dispatched even if its session ends first"]
async fn assignment_handed_over_while_its_session_ends_is_dropped() -> anyhow::Result<()> {
    let mut core = ManualCore::new();
    let request = spawn_request(&core.queue, None);
    wait_until(|| core.queue.num_waiting(None) == 1).await?;
    core.apply(ready(RG_A, JOB_A, 0..1));
    core.apply(InboundUpdate {
        session_id: DEFAULT_SESSION_ID + 1,
        ..ready(RG_A, JOB_B, 0..1)
    });
    assert_eq!(
        request.await?.map(|assignment| assignment.job_id),
        Some(JOB_B)
    );
    Ok(())
}

#[tokio::test]
async fn late_job_is_served_within_one_rotation() {
    for (late_rg_id, max_dispatches) in
        [(RG_A, 2 * 3), (RG_B, 2 * 3), (ResourceGroupId::from(9), 3)]
    {
        let mut core = ManualCore::new();
        for (rg_id, first_job_id) in [(RG_A, 10), (RG_B, 20)] {
            for job_id in first_job_id..first_job_id + 2 {
                core.apply(ready(rg_id, JobId::from(job_id), 0..1_000));
            }
        }
        core.apply(ready(late_rg_id, LATE_JOB, 0..1_000));
        count_dispatches_until(&core, None, LATE_JOB, max_dispatches).await;
    }
}

#[tokio::test]
async fn late_job_among_small_jobs_is_served_within_one_rotation() {
    let groups = |num_groups: u64| (0..num_groups).map(ResourceGroupId::from);
    for (num_groups, num_small_groups, num_small_jobs, num_tasks_per_small_job) in [
        (2, 1, 100, 8),
        (8, 1, 100, 8),
        (16, 1, 20, 8),
        (16, 1, 200, 8),
        (64, 1, 5, 8),
        (128, 1, 100, 8),
        (2, 2, 100, 8),
        (16, 16, 20, 8),
        (16, 16, 60, 8),
        (64, 64, 10, 8),
        (16, 16, 50, 4),
        (200, 200, 200, 100),
    ] {
        let mut core = ManualCore::new();
        core.apply(ready_jobs(
            groups(num_groups).map(|rg_id| (rg_id, JobId::from(1_000 + rg_id.get()), 0..50_000)),
        ));
        core.apply(ready_jobs((0..num_small_jobs).flat_map(|index| {
            groups(num_small_groups).map(move |rg_id| {
                let job_id = JobId::from(100_000 + index * num_small_groups + rg_id.get());
                (rg_id, job_id, 0..num_tasks_per_small_job)
            })
        })));
        core.apply(ready(RG_A, LATE_JOB, 0..10_000));
        let max_dispatches =
            usize::try_from(num_groups * (num_small_jobs + 2)).expect("the bound should be small");
        count_dispatches_until(&core, None, LATE_JOB, max_dispatches).await;
    }
}

#[tokio::test]
async fn late_job_does_not_wait_for_the_last_tasks_of_a_pinned_group() {
    const TAIL_JOB: JobId = JobId::from(999_998);
    for num_groups in [1, 16, 256] {
        let mut core = ManualCore::new();
        core.apply(ready_jobs(
            (0..num_groups)
                .map(|group| {
                    (
                        ResourceGroupId::from(group),
                        JobId::from(1_000 + group),
                        0..10_000,
                    )
                })
                .chain([(RG_A, TAIL_JOB, 0..80)]),
        ));
        core.apply(ready(RG_A, LATE_JOB, 0..10_000));
        count_dispatches_until(&core, Some(RG_A), LATE_JOB, 3).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bursts_against_small_jobs_are_served_at_once() -> anyhow::Result<()> {
    const NUM_REQUESTS: usize = 1536;
    const NUM_BURSTS: usize = 12;
    let core = ManualCore::new().start();
    core.send(ready_jobs(
        (0..40_000).map(|job_id| (RG_A, JobId::from(job_id), 0..1)),
    ))
    .await;
    for _ in 0..NUM_BURSTS {
        wait_until(|| NUM_REQUESTS <= core.queue.num_buffered()).await?;
        let requests: Vec<_> = (0..NUM_REQUESTS)
            .map(|_| {
                let queue = core.queue.clone();
                tokio::spawn(async move { poll(&queue, None).await })
            })
            .collect();
        for request in requests {
            assert!(request.await?.is_some());
        }
    }
    core.stop().await
}

#[tokio::test]
async fn requests_are_served_while_an_update_is_applied() {
    const NUM_REQUESTS: usize = 64;
    const NUM_BUFFERED: usize = 1_000_000;
    const MIN_ROUNDS: usize = 5;
    let small_jobs = || -> InboundUpdate {
        ready_jobs((1_000..66_536).map(|job_id| (RG_B, JobId::from(job_id), 0..1)))
    };
    let terminations = InboundUpdate {
        terminated_job_ids: (1_000..501_000).map(JobId::from).collect(),
        ..InboundUpdate::default()
    };
    let cases = [
        (small_jobs(), NUM_BUFFERED, None),
        (terminations, NUM_BUFFERED, None),
        (small_jobs(), 0, None),
        (small_jobs(), NUM_BUFFERED, Some(RG_B)),
    ];
    for (update, num_buffered, polled_rg_id) in cases {
        let mut core = ManualCore::new();
        core.apply(ready(RG_A, JOB_A, 0..num_buffered));
        let queue = core.queue.clone();
        let is_applied = Arc::new(AtomicBool::new(false));
        let core_thread = std::thread::spawn({
            let is_applied = Arc::clone(&is_applied);
            move || {
                core.apply(update);
                is_applied.store(true, Ordering::SeqCst);
            }
        });
        let mut num_served = 0;
        while !is_applied.load(Ordering::SeqCst) {
            num_served += usize::from(poll(&queue, polled_rg_id).await.is_some());
        }
        core_thread.join().expect("the update should be applied");
        assert!(
            MIN_ROUNDS * NUM_REQUESTS <= num_served,
            "{num_served} requests served with {num_buffered} tasks buffered before"
        );
    }
}

#[tokio::test]
async fn waiting_requests_run_while_an_update_is_applied() {
    const NUM_ENTRIES: u64 = 65_536;
    let small_jobs = ready_jobs((0..NUM_ENTRIES).map(|job_id| (RG_A, JobId::from(job_id), 0..1)));
    let commits = finalizing(
        (0..NUM_ENTRIES)
            .map(|job_id| make_entry(RG_A, JobId::from(job_id), TaskId::Commit))
            .collect(),
    );
    for update in [small_jobs, commits] {
        for rg_id in [None, Some(RG_A)] {
            let mut core = ManualCore::new();
            let update = update.clone();
            let queue = core.queue.clone();
            let mut context = Context::from_waker(Waker::noop());
            let mut requests: Vec<_> = (0..8)
                .map(|_| Box::pin(dequeue(&queue, rg_id, SERVED_WAIT)))
                .collect();
            for request in &mut requests {
                assert!(request.as_mut().poll(&mut context).is_pending());
            }
            let mut application = pin!(core.core.apply(update));
            while !requests.is_empty() {
                assert!(
                    application.as_mut().poll(&mut context).is_pending(),
                    "requests of {rg_id:?} should be served before the update is applied"
                );
                requests.retain_mut(|request| request.as_mut().poll(&mut context).is_pending());
            }
        }
    }
}

#[tokio::test]
async fn cancelled_pinned_request_leaves_its_task_to_a_general_one() -> anyhow::Result<()> {
    for task_id in [TaskId::Index(0), TaskId::Commit] {
        let core = ManualCore::new().start();
        let mut pinned_request = Box::pin(dequeue(&core.queue, Some(RG_A), SERVED_WAIT));
        let mut context = Context::from_waker(Waker::noop());
        assert!(pinned_request.as_mut().poll(&mut context).is_pending());
        let general_request = spawn_request(&core.queue, None);
        wait_until(|| core.queue.num_waiting(None) == 1).await?;
        core.send(if task_id == TaskId::Commit {
            finalizing(vec![make_entry(RG_A, JOB_A, task_id)])
        } else {
            ready(RG_A, JOB_A, 0..1)
        })
        .await;
        settle().await;
        assert!(!general_request.is_finished());

        drop(pinned_request);
        assert_eq!(
            general_request.await?.map(|assignment| assignment.task_id),
            Some(task_id)
        );
        core.queue.assert_is_empty();
        core.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn task_of_a_cancelled_request_does_not_outlive_its_job_or_session() -> anyhow::Result<()> {
    let session_bump = InboundUpdate {
        session_id: DEFAULT_SESSION_ID + 1,
        ..InboundUpdate::default()
    };
    for update in [terminated(JOB_A), session_bump] {
        let core = ManualCore::new().start();
        let mut request = Box::pin(dequeue(&core.queue, None, SERVED_WAIT));
        let mut context = Context::from_waker(Waker::noop());
        assert!(request.as_mut().poll(&mut context).is_pending());
        core.send(ready(RG_A, JOB_A, 0..1)).await;
        core.send(update).await;
        settle().await;
        drop(request);
        settle().await;
        core.queue.assert_is_empty();
        core.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn requests_that_time_out_or_are_cancelled_leave_nothing_behind() {
    const NUM_REQUESTS: usize = 1_000;
    let core = ManualCore::new();
    for rg_id in [None, Some(RG_A)] {
        let mut context = Context::from_waker(Waker::noop());
        let mut requests: Vec<_> = (0..NUM_REQUESTS)
            .map(|_| Box::pin(dequeue(&core.queue, rg_id, SERVED_WAIT)))
            .collect();
        for request in &mut requests {
            assert!(request.as_mut().poll(&mut context).is_pending());
        }
        assert_eq!(core.queue.num_waiting(rg_id), NUM_REQUESTS);
        drop(requests);
        core.queue.assert_is_empty();

        assert_eq!(
            dequeue(&core.queue, rg_id, Duration::from_millis(1)).await,
            None
        );
        core.queue.assert_is_empty();
    }
}

#[tokio::test]
async fn session_bump_discards_the_backlog_but_not_the_requests() -> anyhow::Result<()> {
    const NEXT_SESSION_ID: SessionId = DEFAULT_SESSION_ID + 1;
    let mut core = ManualCore::new();
    core.apply(ready(RG_A, JOB_A, 0..1_000));
    core.apply(finalizing(vec![make_entry(RG_A, JOB_C, TaskId::Commit)]));
    let requests = [None, Some(RG_B)].map(|rg_id| spawn_request(&core.queue, rg_id));
    assert!(core.poll(None).await.is_some());

    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID,
        ..InboundUpdate::default()
    });
    core.queue.assert_is_empty();
    wait_until(|| core.queue.num_waiting(None) + core.queue.num_waiting(Some(RG_B)) == 2).await?;
    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID + 1,
        ..InboundUpdate::default()
    });
    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID + 1,
        ..ready(RG_B, JOB_B, 0..2)
    });
    for request in requests {
        let assignment = request.await?.expect("the request should be served");
        assert_eq!(
            (assignment.job_id, assignment.session_id),
            (JOB_B, NEXT_SESSION_ID + 1)
        );
    }

    core.apply(ready(RG_B, JOB_C, 0..1));
    assert_eq!(core.poll(None).await, None);
    core.queue.assert_is_empty();
    Ok(())
}

#[tokio::test]
async fn rescheduled_assignments_are_dispatched_again() -> anyhow::Result<()> {
    let core = ManualCore::new().start();
    core.send(ready(RG_A, JOB_A, 0..1)).await;
    let assignment = dequeue(&core.queue, None, SERVED_WAIT)
        .await
        .expect("the task should be dispatched");

    core.reschedule_queue_sender.send(TaskAssignment {
        session_id: DEFAULT_SESSION_ID + 1,
        ..assignment
    })?;
    core.reschedule_queue_sender.send(assignment)?;
    let rescheduled = dequeue(&core.queue, None, SERVED_WAIT)
        .await
        .expect("the task should be dispatched again");
    assert_ne!(rescheduled.id, assignment.id);
    assert_eq!(
        TaskAssignment {
            id: assignment.id,
            ..rescheduled
        },
        assignment
    );
    settle().await;
    assert_eq!(poll(&core.queue, None).await, None);

    core.send(terminated(JOB_A)).await;
    settle().await;
    core.reschedule_queue_sender.send(rescheduled)?;
    settle().await;
    assert_eq!(poll(&core.queue, None).await, None);
    core.stop().await
}

#[tokio::test]
async fn buffered_duplicates_are_ignored() {
    let mut core = ManualCore::new();
    core.apply(ready(RG_A, JOB_A, 0..10));
    core.apply(ready(RG_A, JOB_A, 2..12));
    let mut task_ids = HashSet::new();
    while let Some(assignment) = core.poll(None).await {
        assert!(task_ids.insert(assignment.task_id));
    }
    assert_eq!(task_ids.len(), 12);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn every_live_task_is_delivered_exactly_once_under_stress() -> anyhow::Result<()> {
    let duration_sec = std::env::var(STRESS_DURATION_ENV)
        .ok()
        .map_or(Ok(DEFAULT_STRESS_DURATION_SEC), |value| value.parse())?;
    let shapes = [
        (16, vec![0, 0]),
        (8, vec![8, 0, 3]),
        (0, vec![4, 4]),
        (1, vec![1]),
        (2, vec![60, 0]),
        (200, vec![20, 1, 0, 5]),
        (900, vec![60, 60]),
    ];
    let deadline = Instant::now() + Duration::from_secs(duration_sec);
    let mut num_rounds = 0;
    while Instant::now() < deadline {
        for (num_general, num_pinned) in &shapes {
            for is_cancelling in [false, true] {
                StressRound {
                    num_general: *num_general,
                    num_pinned: num_pinned.clone(),
                    is_cancelling,
                }
                .run()
                .await?;
                num_rounds += 1;
            }
        }
    }
    println!("{num_rounds} stress rounds passed");
    Ok(())
}
