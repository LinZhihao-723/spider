//! Unit tests for the adaptive round-robin scheduler core.
//!
//! No test relies on the fallback tick of the core: a lost wakeup shows as a request that is never
//! served.

use std::collections::HashMap;
use std::collections::HashSet;
use std::future::Future;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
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
use spider_core::session::SessionTracker;
use spider_core::task::TaskClass;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

use super::AblationConfig;
use super::AdaptiveRoundRobinConfig;
use super::core::AdaptiveRoundRobin;
use super::core::Event;
use super::dispatch_queue::DispatchQueue;
use super::dispatch_queue::MAX_TURNS_TAKEN;
use super::job_table::Phase;
use super::levels::Level;
use crate::core::SchedulerCore;
use crate::core::TaskAssignmentIdIssuer;
use crate::core_impl::inbound_queue_reader::test_harness::DEFAULT_SESSION_ID;
use crate::core_impl::inbound_queue_reader::test_harness::MockStorageClient;
use crate::core_impl::inbound_queue_reader::test_harness::make_entry;
use crate::dispatch_queue::DispatchQueueHandle;
use crate::error::SchedulerError;
use crate::fleet::CoreSignal;
use crate::fleet::FleetTracker;
use crate::types::InboundEntry;
use crate::types::InboundUpdate;
use crate::types::ReadyJobBatch;
use crate::types::TaskAssignment;

const RG_A: ResourceGroupId = ResourceGroupId::from(0);
const RG_B: ResourceGroupId = ResourceGroupId::from(1);

const JOB_A: JobId = JobId::from(100);
const JOB_B: JobId = JobId::from(101);
const JOB_C: JobId = JobId::from(102);

/// How long a request waits that is expected to be served.
const SERVED_WAIT: Duration = Duration::from_secs(3);

/// How long a state is awaited.
const STATE_TIMEOUT: Duration = Duration::from_secs(3);

/// The number of seconds the stress test runs unless [`STRESS_DURATION_ENV`] names another one.
const DEFAULT_STRESS_DURATION_SEC: u64 = 5;

const STRESS_DURATION_ENV: &str = "SPIDER_SCHEDULER_STRESS_SEC";

/// A core that only runs when a test calls [`AdaptiveRoundRobin::pass`].
struct ManualCore {
    core: AdaptiveRoundRobin,
    queue: DispatchQueue,
    fleet: FleetTracker,
    session_tracker: SessionTracker,
}

impl ManualCore {
    fn new(config: AdaptiveRoundRobinConfig) -> Self {
        let session_tracker = SessionTracker::new(DEFAULT_SESSION_ID);
        let signal = CoreSignal::default();
        let queue = DispatchQueue::new(session_tracker.clone(), signal.clone());
        let fleet = FleetTracker::new(signal);
        Self {
            core: AdaptiveRoundRobin::new(
                config,
                queue.clone(),
                fleet.clone(),
                session_tracker.clone(),
                TaskAssignmentIdIssuer::new(),
            ),
            queue,
            fleet,
            session_tracker,
        }
    }

    fn with_fleet(num_general: usize, num_pinned: &[(ResourceGroupId, usize)]) -> Self {
        let core = Self::new(AdaptiveRoundRobinConfig::default());
        set_fleet(&core.fleet, num_general, num_pinned);
        core
    }

    fn run_pass(&mut self) {
        poll_to_end(self.core.pass(Vec::new())).expect("a pass without events should not fail");
    }

    fn apply(&mut self, update: InboundUpdate) {
        poll_to_end(self.core.pass(vec![Event::Inbound(update)]))
            .expect("the update should be applied");
    }

    async fn poll(&self, rg_id: Option<ResourceGroupId>) -> Option<TaskAssignment> {
        poll(&self.queue, rg_id).await
    }

    fn num_shared_in(&self, rg_id: ResourceGroupId) -> usize {
        self.queue.group(rg_id).num_shared.load(Ordering::SeqCst)
    }

    fn num_reserved_in(&self, rg_id: ResourceGroupId) -> usize {
        self.queue.group(rg_id).reserved.available_permits()
    }

    /// Starts the core loop without a fallback tick.
    fn start(self) -> RunningCore {
        let (inbound_sender, inbound_receiver) = mpsc::channel(2);
        let (reschedule_queue_sender, reschedule_queue_reader) = mpsc::unbounded_channel();
        let cancellation_token = CancellationToken::new();
        RunningCore {
            queue: self.queue,
            fleet: self.fleet,
            inbound_sender,
            reschedule_queue_sender,
            cancellation_token: cancellation_token.clone(),
            join_handle: tokio::spawn(self.core.run(
                inbound_receiver,
                reschedule_queue_reader,
                cancellation_token,
                None,
            )),
        }
    }
}

struct RunningCore {
    queue: DispatchQueue,
    fleet: FleetTracker,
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

/// Makes the fleet consist of the given number of executors, with one execution manager per kind.
fn set_fleet(fleet: &FleetTracker, num_general: usize, num_pinned: &[(ResourceGroupId, usize)]) {
    let general_em_id = ExecutionManagerId::from(1);
    if num_general > 0 {
        fleet.heartbeat(general_em_id, num_general);
    } else {
        fleet.remove(general_em_id);
    }
    for (rg_id, num_executors) in num_pinned {
        let em_id = ExecutionManagerId::from(1000 + rg_id.get());
        if *num_executors > 0 {
            fleet.track(em_id, Some(*rg_id), *num_executors);
        } else {
            fleet.remove(em_id);
        }
    }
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

fn control(rg_id: ResourceGroupId, job_id: JobId, task_indices: Range<TaskIndex>) -> InboundUpdate {
    InboundUpdate {
        control: control_entries(rg_id, job_id, task_indices),
        ..InboundUpdate::default()
    }
}

fn control_entries(
    rg_id: ResourceGroupId,
    job_id: JobId,
    task_indices: Range<TaskIndex>,
) -> Vec<InboundEntry> {
    task_indices
        .map(|task_index| InboundEntry {
            class: TaskClass::Control,
            ..make_entry(rg_id, job_id, TaskId::Index(task_index))
        })
        .collect()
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
fn poll_to_end<FutureType: Future>(future: FutureType) -> FutureType::Output {
    let mut future = pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
    }
}

async fn dequeue(
    queue: &DispatchQueue,
    rg_id: Option<ResourceGroupId>,
    wait: Duration,
) -> Option<TaskAssignment> {
    queue
        .dequeue(rg_id, wait)
        .await
        .expect("a dequeue should not fail")
}

async fn dequeue_control(
    queue: &DispatchQueue,
    rg_id: Option<ResourceGroupId>,
    wait: Duration,
) -> Option<TaskAssignment> {
    queue
        .dequeue_control(rg_id, wait)
        .await
        .expect("a dequeue should not fail")
}

async fn poll_control(
    queue: &DispatchQueue,
    rg_id: Option<ResourceGroupId>,
) -> Option<TaskAssignment> {
    dequeue_control(queue, rg_id, Duration::ZERO).await
}

async fn poll(queue: &DispatchQueue, rg_id: Option<ResourceGroupId>) -> Option<TaskAssignment> {
    dequeue(queue, rg_id, Duration::ZERO).await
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

const fn nonzero(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).expect("the value should be positive")
}

fn level(num_executors: usize) -> Level {
    Level::new(num_executors, 1.5)
}

/// Asserts the invariants of a queue that neither the core nor any request is using.
fn assert_idle_queue_is_consistent(queue: &DispatchQueue, rg_ids: &[ResourceGroupId]) {
    let mut num_shared = 0;
    for rg_id in rg_ids {
        let group = queue.group(*rg_id);
        assert_eq!(group.num_items(), group.num_claims(), "group {rg_id}");
        assert_eq!(
            group.num_control_items(),
            group.num_control(),
            "group {rg_id}"
        );
        assert_eq!(group.num_pinned_waiting.load(Ordering::SeqCst), 0);
        num_shared += group.num_shared.load(Ordering::SeqCst);
    }
    assert_eq!(queue.num_shared(), num_shared);
    assert_eq!(queue.num_general_waiting(), 0);
    assert_eq!(queue.num_living_hints(), queue.num_available_hints());
    assert!(num_shared <= queue.num_living_hints());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parked_request_of_an_unknown_fleet_is_served() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 5;
    // Without a lane per job, nothing is queued for an empty fleet, so that every request parks.
    for reorderable_queue in [true, false] {
        for rg_id in [None, Some(RG_A)] {
            let core = ManualCore::new(AdaptiveRoundRobinConfig {
                ablation: AblationConfig {
                    reorderable_queue,
                    ..AblationConfig::default()
                },
                ..AdaptiveRoundRobinConfig::default()
            })
            .start();
            core.send(ready(RG_A, JOB_A, 0..NUM_TASKS)).await;
            settle().await;
            for task_index in 0..NUM_TASKS {
                let assignment = dequeue(&core.queue, rg_id, SERVED_WAIT).await;
                assert_eq!(
                    assignment.map(|assignment| assignment.task_id),
                    Some(TaskId::Index(task_index)),
                    "request of {rg_id:?} with reorderable_queue set to {reorderable_queue}"
                );
            }
            core.stop().await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn general_request_gets_what_is_reserved_for_busy_pinned_executors() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 3;
    let core = ManualCore::with_fleet(0, &[(RG_A, 4)]).start();
    core.send(ready(RG_A, JOB_A, 0..NUM_TASKS)).await;
    let group = core.queue.group(RG_A);
    wait_until(|| group.reserved.available_permits() == NUM_TASKS).await?;
    settle().await;
    for _ in 0..NUM_TASKS {
        assert!(dequeue(&core.queue, None, SERVED_WAIT).await.is_some());
    }
    core.stop().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parked_general_request_gets_a_single_arriving_task() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(8, &[]).start();
    let queue = core.queue.clone();
    let request = tokio::spawn(async move { dequeue(&queue, None, SERVED_WAIT).await });
    wait_until(|| core.queue.num_general_waiting() == 1).await?;
    settle().await;
    core.send(ready(RG_A, JOB_A, 0..1)).await;
    assert!(request.await?.is_some());
    core.stop().await
}

#[tokio::test]
async fn parked_pinned_request_gets_a_shared_assignment() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 2;
    let core = ManualCore::with_fleet(8, &[]).start();
    core.send(ready(RG_A, JOB_A, 0..NUM_TASKS)).await;
    wait_until(|| core.queue.num_shared() == NUM_TASKS).await?;
    settle().await;

    // A pinned request that found the shared part empty just before the tasks were queued.
    let group = core.queue.group(RG_A);
    group.num_pinned_waiting.fetch_add(1, Ordering::SeqCst);
    core.queue.signal().raise_if_work();
    timeout(SERVED_WAIT, group.reserved.acquire())
        .await??
        .forget();
    core.stop().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn general_requests_never_starve_pinned_ones() -> anyhow::Result<()> {
    const NUM_GENERAL: usize = 64;
    const NUM_PINNED: usize = 16;
    let core = ManualCore::with_fleet(NUM_GENERAL, &[(RG_A, NUM_PINNED)]).start();
    core.send(ready(RG_A, JOB_A, 0..500_000)).await;
    let group = core.queue.group(RG_A);
    wait_until(|| group.reserved.available_permits() == level(NUM_PINNED).target).await?;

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
    for _ in 0..20 {
        for _ in 0..level(NUM_PINNED).floor {
            num_unserved += usize::from(poll(&core.queue, Some(RG_A)).await.is_none());
        }
        wait_until(|| level(NUM_PINNED).trigger <= group.reserved.available_permits()).await?;
    }
    is_stopped.store(true, Ordering::Relaxed);
    for consumer in consumers {
        consumer.await?;
    }
    assert_eq!(num_unserved, 0);
    core.stop().await
}

#[tokio::test]
async fn terminated_job_leaves_the_queue_which_is_refilled_at_once() {
    const NUM_EXECUTORS: usize = 256;
    let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[]);
    core.apply(ready(RG_A, JOB_A, 0..10_000));
    core.apply(ready(RG_A, JOB_B, 0..10_000));
    assert!(level(NUM_EXECUTORS).target <= core.queue.num_shared());

    core.apply(terminated(JOB_A));
    assert!(level(NUM_EXECUTORS).floor <= core.queue.num_shared());
    assert_eq!(core.queue.group(RG_A).num_items(), core.queue.num_shared());
    for _ in 0..level(NUM_EXECUTORS).floor {
        assert_eq!(
            core.poll(None).await.map(|assignment| assignment.job_id),
            Some(JOB_B)
        );
    }
    assert_eq!(core.queue.num_dead_skipped(), 0);

    core.apply(ready(RG_A, JOB_A, 20_000..20_100));
    while let Some(assignment) = core.poll(None).await {
        assert_eq!(assignment.job_id, JOB_B);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn assignment_popped_while_its_job_closes_is_dropped() -> anyhow::Result<()> {
    let mut core = ManualCore::with_fleet(1, &[]);
    core.apply(ready(RG_A, JOB_A, 0..10));

    let (popped_sender, popped_receiver) = std::sync::mpsc::channel();
    let (resume_sender, resume_receiver) = std::sync::mpsc::channel::<()>();
    let resume_receiver = Mutex::new(Some(resume_receiver));
    core.queue.set_after_pop_hook(Box::new(move || {
        let resume_receiver = resume_receiver
            .lock()
            .expect("lock should not be poisoned")
            .take();
        if let Some(resume_receiver) = resume_receiver {
            popped_sender.send(()).expect("the test should be running");
            resume_receiver.recv().expect("the test should be running");
        }
    }));
    let queue = core.queue.clone();
    let request = tokio::spawn(async move { dequeue(&queue, None, SERVED_WAIT).await });
    popped_receiver.recv_timeout(STATE_TIMEOUT)?;
    core.core.close_job(JOB_A, Phase::Terminated);
    resume_sender.send(())?;

    wait_until(|| core.queue.num_general_waiting() == 1).await?;
    assert_eq!(core.queue.num_dead_skipped(), 1);
    core.apply(ready(RG_A, JOB_B, 0..1));
    assert_eq!(
        request.await?.map(|assignment| assignment.job_id),
        Some(JOB_B)
    );
    Ok(())
}

#[tokio::test]
async fn an_empty_lane_gives_no_turn_to_its_neighbour() {
    let mut core = ManualCore::with_fleet(8, &[]);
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
async fn late_job_is_served_within_one_rotation_of_a_full_queue() {
    const LATE_JOB: JobId = JobId::from(999);
    for (late_rg_id, max_dispatches) in
        [(RG_A, 2 * 3), (RG_B, 2 * 3), (ResourceGroupId::from(9), 3)]
    {
        let mut core = ManualCore::with_fleet(64, &[]);
        for (rg_id, first_job_id) in [(RG_A, 10), (RG_B, 20)] {
            for job_id in first_job_id..first_job_id + 2 {
                core.apply(ready(rg_id, JobId::from(job_id), 0..1_000));
            }
        }
        assert!(level(64).target <= core.queue.num_shared());

        core.apply(ready(late_rg_id, LATE_JOB, 0..1_000));
        let mut num_dispatches = 0;
        loop {
            num_dispatches += 1;
            let assignment = core.poll(None).await.expect("the queue should be filled");
            if assignment.job_id == LATE_JOB {
                break;
            }
        }
        assert!(
            num_dispatches <= max_dispatches,
            "{num_dispatches} dispatches in group {late_rg_id}"
        );
    }
}

/// # Returns
///
/// The number of assignments dispatched to requests of `rg_id` until the first one of `job_id`. The
/// core runs whenever it is woken.
async fn count_dispatches_until(
    core: &mut ManualCore,
    rg_id: Option<ResourceGroupId>,
    job_id: JobId,
    max_dispatches: usize,
) -> usize {
    for num_dispatches in 1..=max_dispatches {
        while !core.queue.signal().is_armed() {
            core.run_pass();
        }
        let assignment = core.poll(rg_id).await.expect("the queue should be filled");
        if assignment.job_id == job_id {
            return num_dispatches;
        }
    }
    panic!("{job_id} is not among {max_dispatches} dispatches");
}

#[tokio::test]
async fn late_job_among_small_jobs_is_served_within_one_rotation() {
    const LATE_JOB: JobId = JobId::from(999_999);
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
    ] {
        for is_one_update in [true, false] {
            let mut core = ManualCore::with_fleet(1024, &[]);
            core.apply(ready_jobs(
                groups(num_groups)
                    .map(|rg_id| (rg_id, JobId::from(1_000 + rg_id.get()), 0..50_000)),
            ));
            let mut small_jobs: Vec<_> = (0..num_small_jobs)
                .flat_map(|index| {
                    groups(num_small_groups).map(move |rg_id| {
                        let job_id = JobId::from(100_000 + index * num_small_groups + rg_id.get());
                        (rg_id, job_id, 0..num_tasks_per_small_job)
                    })
                })
                .collect();
            if !is_one_update {
                for job in std::mem::take(&mut small_jobs) {
                    core.apply(ready_jobs([job]));
                }
            }
            core.apply(ready_jobs(small_jobs));
            core.apply(ready(RG_A, LATE_JOB, 0..10_000));
            let num_jobs = num_small_jobs + 2;
            let max_dispatches =
                usize::try_from(num_groups * num_jobs).expect("the bound should be small");
            count_dispatches_until(&mut core, None, LATE_JOB, max_dispatches).await;
        }
    }
}

#[tokio::test]
async fn late_job_does_not_wait_for_the_last_tasks_of_a_pinned_group() {
    const TAIL_JOB: JobId = JobId::from(999_998);
    const LATE_JOB: JobId = JobId::from(999_999);
    const NUM_PINNED: usize = 64;
    for num_groups in [1, 16, 256] {
        let mut core = ManualCore::with_fleet(0, &[(RG_A, NUM_PINNED)]);
        core.apply(ready_jobs(
            (0..num_groups)
                .map(|group| {
                    (
                        ResourceGroupId::from(group),
                        JobId::from(1_000 + group),
                        0..10_000,
                    )
                })
                .chain([(RG_A, TAIL_JOB, 0..level(NUM_PINNED).target / 2)]),
        ));
        core.apply(ready(RG_A, LATE_JOB, 0..10_000));
        count_dispatches_until(&mut core, Some(RG_A), LATE_JOB, 3).await;
    }
}

#[tokio::test]
async fn queue_follows_the_fleet() {
    let mut core = ManualCore::with_fleet(16, &[(RG_A, 16)]);
    core.apply(ready(RG_A, JOB_A, 0..100_000));
    assert_eq!(core.num_reserved_in(RG_A), level(16).target);
    assert_eq!(core.num_shared_in(RG_A), level(16).target);

    set_fleet(&core.fleet, 16, &[(RG_A, 4)]);
    core.run_pass();
    assert_eq!(core.num_reserved_in(RG_A), level(4).target);
    assert_eq!(
        core.num_shared_in(RG_A),
        2 * level(16).target - level(4).target
    );

    set_fleet(&core.fleet, 1024, &[(RG_A, 64)]);
    core.run_pass();
    assert_eq!(core.num_reserved_in(RG_A), level(64).target);
    assert_eq!(core.num_shared_in(RG_A), level(1024).target);
    assert_eq!(
        core.queue.group(RG_A).num_items(),
        level(64).target + level(1024).target
    );
}

#[tokio::test]
async fn fleet_growth_alone_wakes_the_core() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(1, &[]).start();
    core.send(ready(RG_A, JOB_A, 0..10_000)).await;
    wait_until(|| core.queue.num_shared() == level(1).target).await?;
    settle().await;
    set_fleet(&core.fleet, 1024, &[]);
    wait_until(|| core.queue.num_shared() == level(1024).target).await?;
    core.stop().await
}

#[tokio::test]
async fn dequeues_alone_wake_the_core_below_the_trigger() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 64;
    // A single lane has no level of its own that could wake the core instead.
    let core = ManualCore::new(AdaptiveRoundRobinConfig {
        ablation: AblationConfig {
            reorderable_queue: false,
            ..AblationConfig::default()
        },
        ..AdaptiveRoundRobinConfig::default()
    });
    set_fleet(&core.fleet, NUM_EXECUTORS, &[(RG_A, NUM_EXECUTORS)]);
    let core = core.start();
    core.send(ready(RG_A, JOB_A, 0..10_000)).await;
    let level = level(NUM_EXECUTORS);
    let group = core.queue.group(RG_A);
    let is_full = || {
        core.queue.num_shared() == level.target
            && group.reserved.available_permits() == level.target
    };
    wait_until(is_full).await?;
    settle().await;

    let num_wakeups = core.queue.signal().num_wakeups();
    for rg_id in [None, Some(RG_A)] {
        for _ in 0..level.target - level.trigger {
            assert!(poll(&core.queue, rg_id).await.is_some());
        }
        settle().await;
        assert!(!is_full(), "the core should not run above the trigger");
        assert!(poll(&core.queue, rg_id).await.is_some());
        wait_until(is_full).await?;
        settle().await;
    }
    assert_eq!(core.queue.signal().num_wakeups(), num_wakeups + 2);
    core.stop().await
}

#[tokio::test]
async fn a_lane_running_low_wakes_the_core() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 64;
    let core = ManualCore::with_fleet(NUM_EXECUTORS, &[]).start();
    core.send(ready(RG_A, JOB_A, 0..10_000)).await;
    core.send(ready(RG_B, JOB_B, 0..10_000)).await;
    let group = core.queue.group(RG_B);
    let lane_share = level(NUM_EXECUTORS).target / 2;
    wait_until(|| group.num_items() == lane_share).await?;
    settle().await;
    // The older job still holds more than its share, so that the depth stays above the trigger.
    let num_polls = lane_share.div_ceil(2) + 1;
    assert!(level(NUM_EXECUTORS).trigger <= core.queue.num_shared() - num_polls);
    for _ in 0..num_polls {
        assert!(poll(&core.queue, Some(RG_B)).await.is_some());
    }
    wait_until(|| group.num_items() == lane_share).await?;
    core.stop().await
}

#[tokio::test]
async fn unfilled_reserve_is_queued_for_general_executors() {
    const NUM_GENERAL: usize = 1;
    const NUM_PINNED: usize = 64;
    let floor = level(NUM_GENERAL).floor + level(NUM_PINNED).floor;
    let mut core = ManualCore::with_fleet(NUM_GENERAL, &[(RG_A, NUM_PINNED)]);
    core.apply(ready(RG_A, JOB_A, 0..3));
    core.apply(ready(RG_B, JOB_B, 0..10_000));
    for _ in 0..1_000 {
        let depth = core.queue.num_shared() + core.num_reserved_in(RG_A);
        assert!(floor <= depth, "depth {depth} is below {floor}");
        assert!(core.poll(None).await.is_some());
        if core.queue.num_shared() + core.num_reserved_in(RG_A) < floor + NUM_PINNED {
            core.run_pass();
        }
    }

    let num_wakeups = core.queue.signal().num_wakeups();
    while floor + NUM_PINNED <= core.queue.num_shared() + core.num_reserved_in(RG_A) {
        assert!(core.poll(None).await.is_some());
    }
    assert_eq!(core.queue.signal().num_wakeups(), num_wakeups + 1);
}

#[tokio::test]
async fn whole_fleet_is_served_at_once_from_the_queue() {
    const NUM_GENERAL: usize = 96;
    const NUM_PINNED: usize = 32;
    let mut core = ManualCore::with_fleet(0, &[]);
    core.apply(ready_jobs([
        (RG_A, JOB_A, 0..10_000),
        (RG_B, JOB_B, 0..10_000),
    ]));
    // One refill fills the queue from both groups.
    set_fleet(
        &core.fleet,
        NUM_GENERAL,
        &[(RG_A, NUM_PINNED), (RG_B, NUM_PINNED)],
    );
    core.run_pass();
    // Lowers every level to where the next poll would start a refill.
    for _ in 0..level(NUM_GENERAL).target - level(NUM_GENERAL).trigger {
        assert!(core.poll(None).await.is_some());
    }
    for rg_id in [RG_A, RG_B] {
        for _ in 0..level(NUM_PINNED).target - level(NUM_PINNED).trigger {
            assert!(core.poll(Some(rg_id)).await.is_some());
        }
    }
    for _ in 0..NUM_GENERAL {
        assert!(core.poll(None).await.is_some());
    }
    assert_eq!(core.queue.num_shared(), level(NUM_GENERAL).floor);
    for rg_id in [RG_A, RG_B] {
        for _ in 0..NUM_PINNED {
            assert!(core.poll(Some(rg_id)).await.is_some());
        }
        assert_eq!(core.num_reserved_in(rg_id), level(NUM_PINNED).floor);
    }
}

#[tokio::test]
async fn small_job_is_not_held_for_busy_pinned_executors() {
    const NUM_GENERAL: usize = 64;
    const NUM_PINNED: usize = 64;
    const NUM_TASKS: usize = 10;
    let updates = [
        (ready(RG_A, JOB_A, 0..NUM_TASKS), NUM_TASKS),
        (finalizing(vec![make_entry(RG_A, JOB_A, TaskId::Commit)]), 1),
    ];
    for (update, num_entries) in updates {
        let mut core = ManualCore::with_fleet(NUM_GENERAL, &[(RG_A, NUM_PINNED)]);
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
async fn whole_fleet_is_served_at_once_from_small_jobs() {
    const NUM_EXECUTORS: usize = 1024;
    const NUM_TASKS: usize = 40_000;
    for num_groups in [1, 3] {
        for num_tasks_per_job in [1, 2, 4, 8] {
            let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[(RG_A, NUM_EXECUTORS)]);
            let num_jobs = u64::try_from(NUM_TASKS / num_tasks_per_job).expect("small value");
            core.apply(ready_jobs((0..num_jobs).map(|job_id| {
                (
                    ResourceGroupId::from(job_id % num_groups),
                    JobId::from(job_id),
                    0..num_tasks_per_job,
                )
            })));
            for _ in 0..3 {
                assert!(level(NUM_EXECUTORS).target <= core.queue.num_shared());
                assert_eq!(core.num_reserved_in(RG_A), level(NUM_EXECUTORS).target);
                for _ in 0..NUM_EXECUTORS {
                    assert!(core.poll(None).await.is_some());
                    assert!(core.poll(Some(RG_A)).await.is_some());
                }
                core.run_pass();
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bursts_against_small_jobs_find_a_running_core_ready() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 1024;
    let core = ManualCore::with_fleet(NUM_EXECUTORS, &[]).start();
    core.send(ready_jobs(
        (0..40_000).map(|job_id| (RG_A, JobId::from(job_id), 0..1)),
    ))
    .await;
    for _ in 0..12 {
        wait_until(|| level(NUM_EXECUTORS).trigger <= core.queue.num_shared()).await?;
        let requests: Vec<_> = (0..level(NUM_EXECUTORS).floor)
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
async fn small_jobs_do_not_grow_a_full_queue() {
    const NUM_EXECUTORS: usize = 64;
    const NUM_JOBS: u64 = 10_000;
    let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[]);
    core.apply(ready_jobs(
        (0..NUM_JOBS).map(|job_id| (RG_A, JobId::from(job_id), 0..1)),
    ));
    for _ in 0..3 {
        core.run_pass();
    }
    let depth = core.queue.num_shared();
    for _ in 0..20 {
        core.run_pass();
    }
    assert_eq!(core.queue.num_shared(), depth);
    assert!(
        depth
            <= 2 * AdaptiveRoundRobinConfig::default()
                .active_job_list_capacity
                .get()
    );
}

#[tokio::test]
async fn small_jobs_of_many_groups_do_not_flood_the_queue() {
    const NUM_EXECUTORS: usize = 64;
    const NUM_GROUPS: u64 = 100;
    const NUM_JOBS: u64 = 20_000;
    let capacity = AdaptiveRoundRobinConfig::default()
        .active_job_list_capacity
        .get();
    for num_tasks_per_job in [1, 2] {
        let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[]);
        core.apply(ready_jobs((0..NUM_JOBS).map(|job_id| {
            (
                ResourceGroupId::from(job_id % NUM_GROUPS),
                JobId::from(job_id),
                0..num_tasks_per_job,
            )
        })));
        for _ in 0..20 {
            let depth = core.queue.num_shared();
            assert!(level(NUM_EXECUTORS).target <= depth, "depth {depth}");
            assert!(depth <= 4 * num_tasks_per_job * capacity, "depth {depth}");
            for _ in 0..NUM_EXECUTORS {
                assert!(core.poll(None).await.is_some());
            }
            core.run_pass();
        }
    }
}

#[tokio::test]
async fn small_jobs_are_only_held_back_by_other_small_jobs() {
    const NUM_GROUPS: u64 = 200;
    const NUM_JOBS: u64 = 40_000;
    let late_job_id = |group: u64| -> JobId { JobId::from(999_000 + group) };
    for (num_tasks_per_job, max_depth) in [(4, 40_000), (100, usize::MAX)] {
        let mut core = ManualCore::with_fleet(64, &[]);
        core.apply(ready_jobs((0..NUM_JOBS).map(|job_id| {
            (
                ResourceGroupId::from(job_id % NUM_GROUPS),
                JobId::from(job_id),
                0..num_tasks_per_job,
            )
        })));
        for _ in 0..NUM_JOBS / NUM_GROUPS {
            core.run_pass();
        }
        let depth = core.queue.num_shared();
        assert!(depth <= max_depth, "depth {depth}");
        if num_tasks_per_job == 100 {
            core.apply(ready_jobs((0..NUM_GROUPS).map(|group| {
                (ResourceGroupId::from(group), late_job_id(group), 0..1)
            })));
            let max_dispatches = usize::try_from(NUM_JOBS + 2 * NUM_GROUPS).expect("small value");
            count_dispatches_until(&mut core, None, late_job_id(0), max_dispatches).await;
        }
    }
}

#[tokio::test]
async fn queue_is_refilled_while_an_update_is_applied() {
    const NUM_EXECUTORS: usize = 64;
    const NUM_BUFFERED: usize = 1_000_000;
    const MIN_REFILLS: usize = 5;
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
        // Nothing is left buffered when the update arrives.
        (small_jobs(), level(NUM_EXECUTORS).target, None),
        // The group of the polled reserve has nothing queued when the update arrives.
        (small_jobs(), NUM_BUFFERED, Some(RG_B)),
    ];
    for (update, num_buffered, polled_rg_id) in cases {
        let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[(RG_B, NUM_EXECUTORS)]);
        if polled_rg_id.is_none() {
            set_fleet(&core.fleet, NUM_EXECUTORS, &[(RG_B, 0)]);
        }
        core.apply(ready(RG_A, JOB_A, 0..num_buffered));
        let queue = core.queue.clone();
        let is_applied = Arc::new(AtomicBool::new(false));
        let core_thread = std::thread::spawn({
            let is_applied = Arc::clone(&is_applied);
            move || {
                core.apply(update);
                is_applied.store(true, Ordering::SeqCst);
                core
            }
        });
        let is_ready_for_the_fleet = || {
            let depth = polled_rg_id.map_or_else(
                || queue.num_shared().min(queue.num_available_hints()),
                |rg_id| queue.group(rg_id).reserved.available_permits(),
            );
            level(NUM_EXECUTORS).trigger <= depth
        };
        let mut num_refills = 0;
        while !is_applied.load(Ordering::SeqCst) {
            if is_ready_for_the_fleet() {
                for _ in 0..NUM_EXECUTORS {
                    assert!(poll(&queue, polled_rg_id).await.is_some());
                }
                num_refills += usize::from(!is_applied.load(Ordering::SeqCst));
            }
            std::thread::yield_now();
        }
        let core = core_thread.join().expect("the update should be applied");
        assert!(
            MIN_REFILLS <= num_refills,
            "{num_refills} refills with {num_buffered} tasks buffered before"
        );
        // A queue that was empty for lack of tasks is no reason to make it deeper.
        let depth = core.queue.num_shared();
        assert!(depth <= 512, "depth {depth}");
    }
}

#[tokio::test]
async fn parked_requests_are_served_while_an_update_is_applied() {
    const NUM_ENTRIES: u64 = 65_536;
    let small_jobs = ready_jobs((0..NUM_ENTRIES).map(|job_id| (RG_A, JobId::from(job_id), 0..1)));
    let commits = finalizing(
        (0..NUM_ENTRIES)
            .map(|job_id| make_entry(RG_A, JobId::from(job_id), TaskId::Commit))
            .collect(),
    );
    for update in [small_jobs, commits] {
        for rg_id in [None, Some(RG_A)] {
            let mut core = ManualCore::with_fleet(8, &[(RG_A, 8)]);
            let update = update.clone();
            let queue = core.queue.clone();
            let mut context = Context::from_waker(Waker::noop());
            let mut requests: Vec<_> = (0..8)
                .map(|_| Box::pin(dequeue(&queue, rg_id, SERVED_WAIT)))
                .collect();
            for request in &mut requests {
                assert!(request.as_mut().poll(&mut context).is_pending());
            }
            let mut pass = pin!(core.core.pass(vec![Event::Inbound(update)]));
            while !requests.is_empty() {
                assert!(
                    pass.as_mut().poll(&mut context).is_pending(),
                    "requests of {rg_id:?} should be served before the update is applied"
                );
                requests.retain_mut(|request| request.as_mut().poll(&mut context).is_pending());
            }
        }
    }
}

#[tokio::test]
async fn margin_shows_every_floor_that_is_broken() {
    const NUM_GENERAL: usize = 960;
    const NUM_PINNED: usize = 64;
    let to_margin = |value: usize| -> i64 { i64::try_from(value).expect("small value") };
    let create_core = || -> ManualCore {
        let mut core = ManualCore::with_fleet(NUM_GENERAL, &[(RG_A, NUM_PINNED)]);
        core.apply(ready(RG_A, JOB_A, 0..500_000));
        core
    };

    let mut core = create_core();
    core.run_pass();
    let margin = &core.core.stats.margin;
    assert_eq!(
        margin.min_margin,
        Some(to_margin(
            level(NUM_PINNED).target - level(NUM_PINNED).floor
        ))
    );
    assert_eq!((margin.num_samples, margin.num_skipped), (1, 1));

    while core.num_reserved_in(RG_A) > 0 {
        assert!(core.poll(Some(RG_A)).await.is_some());
    }
    core.run_pass();
    assert_eq!(
        core.core.stats.margin.min_margin,
        Some(-to_margin(level(NUM_PINNED).floor))
    );

    let mut core = create_core();
    while core.poll(None).await.is_some() {}
    core.run_pass();
    assert_eq!(
        core.core.stats.margin.min_margin,
        Some(-to_margin(level(NUM_GENERAL).floor))
    );
}

#[tokio::test]
async fn cancelled_pinned_request_leaves_its_task_to_a_general_one() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(8, &[(RG_A, 1)]).start();
    let mut pinned_request = Box::pin(dequeue(&core.queue, Some(RG_A), SERVED_WAIT));
    let mut context = Context::from_waker(Waker::noop());
    assert!(pinned_request.as_mut().poll(&mut context).is_pending());
    let queue = core.queue.clone();
    let general_request = tokio::spawn(async move { dequeue(&queue, None, SERVED_WAIT).await });
    wait_until(|| core.queue.num_general_waiting() == 1).await?;
    core.send(ready(RG_A, JOB_A, 0..1)).await;
    settle().await;
    assert!(!general_request.is_finished());

    drop(pinned_request);
    assert!(general_request.await?.is_some());
    core.stop().await
}

#[tokio::test]
async fn session_bump_discards_the_queue_but_not_general_requests() -> anyhow::Result<()> {
    const NEXT_SESSION_ID: SessionId = DEFAULT_SESSION_ID + 1;
    let mut core = ManualCore::with_fleet(8, &[(RG_A, 4)]);
    core.apply(ready(RG_A, JOB_A, 0..1_000));
    assert_eq!(core.num_reserved_in(RG_A), level(4).target);
    assert_eq!(core.queue.num_shared(), level(8).target);
    let old_group = core.queue.group(RG_A);

    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID,
        ..InboundUpdate::default()
    });
    assert!(old_group.reserved.is_closed());
    assert_eq!(old_group.num_shared.load(Ordering::SeqCst), 0);
    assert_eq!(core.queue.num_shared(), 0);
    assert_eq!(core.queue.num_living_hints(), 0);
    assert_eq!(core.poll(None).await, None);
    assert_eq!(core.poll(Some(RG_A)).await, None);
    assert_idle_queue_is_consistent(&core.queue, &[RG_A]);

    let requests = [None, Some(RG_B)].map(|rg_id| {
        let queue = core.queue.clone();
        tokio::spawn(async move { dequeue(&queue, rg_id, SERVED_WAIT).await })
    });
    let group = core.queue.group(RG_B);
    wait_until(|| {
        core.queue.num_general_waiting() == 1
            && group.num_pinned_waiting.load(Ordering::SeqCst) == 1
    })
    .await?;
    let bumped_at = Instant::now();
    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID + 1,
        ..InboundUpdate::default()
    });
    let [general_request, pinned_request] = requests;
    assert_eq!(pinned_request.await?, None);
    assert!(bumped_at.elapsed() < SERVED_WAIT / 2);
    assert_eq!(core.queue.num_general_waiting(), 1);
    core.apply(InboundUpdate {
        session_id: NEXT_SESSION_ID + 1,
        ..ready(RG_B, JOB_B, 0..1)
    });
    let assignment = general_request
        .await?
        .expect("the general request should be served");
    assert_eq!(
        (assignment.job_id, assignment.session_id),
        (JOB_B, NEXT_SESSION_ID + 1)
    );

    core.apply(ready(RG_B, JOB_C, 0..1));
    assert_eq!(core.poll(None).await, None);
    assert_idle_queue_is_consistent(&core.queue, &[RG_A, RG_B]);
    Ok(())
}

#[tokio::test]
async fn assignments_of_an_older_session_are_skipped() {
    let mut core = ManualCore::with_fleet(2, &[]);
    core.apply(ready(RG_A, JOB_A, 0..3));
    assert!(core.poll(Some(RG_A)).await.is_some());
    assert!(core.session_tracker.try_advance(DEFAULT_SESSION_ID + 1));
    assert_eq!(core.poll(None).await, None);
    assert_eq!(core.queue.num_dead_skipped(), 2);
}

#[tokio::test]
async fn last_of_257_jobs_is_promoted_once_another_runs_dry() {
    const NUM_JOBS: u64 = 257;
    const LAST_JOB: JobId = JobId::from(NUM_JOBS - 1);
    let mut core = ManualCore::with_fleet(1, &[]);
    core.apply(ready_jobs(
        (0..NUM_JOBS).map(|job_id| (RG_A, JobId::from(job_id), 0..3)),
    ));
    core.run_pass();
    let is_active = |core: &ManualCore| {
        core.core.groups[0]
            .active
            .iter()
            .any(|key| core.core.jobs[*key].id == LAST_JOB)
    };
    assert!(!is_active(&core));

    assert_eq!(
        core.poll(None).await.map(|assignment| assignment.job_id),
        Some(JobId::from(0))
    );
    core.run_pass();
    core.run_pass();
    assert!(is_active(&core));
    let mut job_ids = HashSet::new();
    for _ in 0..NUM_JOBS {
        job_ids.insert(core.poll(None).await.map(|assignment| assignment.job_id));
    }
    assert!(job_ids.contains(&Some(LAST_JOB)));
}

#[tokio::test]
async fn finalization_closes_the_job_and_goes_first() {
    let commit = make_entry(RG_A, JOB_A, TaskId::Commit);
    let cleanup = make_entry(RG_A, JOB_A, TaskId::Cleanup);
    let mut core = ManualCore::with_fleet(4, &[]);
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
        core.run_pass();
    }
    assert_idle_queue_is_consistent(&core.queue, &[RG_A]);
}

#[tokio::test]
async fn rescheduled_assignments_are_dispatched_again() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(1, &[]).start();
    core.send(ready(RG_A, JOB_A, 0..1)).await;
    let assignment = dequeue(&core.queue, None, SERVED_WAIT)
        .await
        .expect("the task should be dispatched");
    settle().await;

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
    core.reschedule_queue_sender.send(rescheduled)?;
    settle().await;
    assert_eq!(poll(&core.queue, None).await, None);
    core.stop().await
}

#[tokio::test]
async fn buffered_duplicates_are_ignored() {
    let mut core = ManualCore::with_fleet(0, &[]);
    core.apply(ready(RG_A, JOB_A, 0..10));
    // The first two tasks are already queued, and thus no longer known to the core.
    core.apply(ready(RG_A, JOB_A, 2..12));
    set_fleet(&core.fleet, 64, &[]);
    core.run_pass();
    assert_eq!(core.queue.num_shared(), 12);
}

#[tokio::test]
async fn fixed_capacity_ignores_the_fleet() {
    const CAPACITY: usize = 32;
    let mut core = ManualCore::new(AdaptiveRoundRobinConfig {
        ablation: AblationConfig {
            fixed_queue_capacity: Some(nonzero(CAPACITY)),
            ..AblationConfig::default()
        },
        ..AdaptiveRoundRobinConfig::default()
    });
    set_fleet(&core.fleet, 1024, &[(RG_A, 64)]);
    core.apply(ready(RG_A, JOB_A, 0..10_000));
    assert_eq!(core.queue.num_shared(), CAPACITY);
    assert_eq!(core.num_reserved_in(RG_A), 0);
}

#[tokio::test]
async fn late_refills_make_the_queue_deeper() {
    const NUM_GENERAL: usize = 8;
    const NUM_PINNED: usize = 4;

    for adaptive_headroom in [true, false] {
        let mut core = ManualCore::new(AdaptiveRoundRobinConfig {
            ablation: AblationConfig {
                adaptive_headroom,
                ..AblationConfig::default()
            },
            ..AdaptiveRoundRobinConfig::default()
        });
        set_fleet(&core.fleet, NUM_GENERAL, &[(RG_A, NUM_PINNED)]);
        core.apply(ready(RG_A, JOB_A, 0..1_000));
        assert_eq!(core.queue.num_shared(), level(NUM_GENERAL).target);
        assert_eq!(core.num_reserved_in(RG_A), level(NUM_PINNED).target);

        while core.poll(Some(RG_A)).await.is_some() {}
        core.run_pass();
        assert_eq!(
            level(NUM_GENERAL).target < core.queue.num_shared(),
            adaptive_headroom
        );
        assert_eq!(
            level(NUM_PINNED).target < core.num_reserved_in(RG_A),
            adaptive_headroom
        );
    }
}

#[tokio::test]
async fn departed_pinned_executors_leave_no_reserve() {
    const NUM_EXECUTORS: usize = 64;

    let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[(RG_A, NUM_EXECUTORS)]);
    core.apply(ready(RG_A, JOB_A, 0..10_000));
    while core.poll(Some(RG_A)).await.is_some() {}
    core.run_pass();
    assert!(level(NUM_EXECUTORS).target < core.num_reserved_in(RG_A));

    set_fleet(&core.fleet, NUM_EXECUTORS, &[(RG_A, 0)]);
    core.run_pass();
    assert_eq!(core.num_reserved_in(RG_A), 0);
}

#[tokio::test]
async fn departed_general_executors_leave_no_deeper_shared_part() {
    const NUM_EXECUTORS: usize = 64;

    let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[(RG_A, NUM_EXECUTORS)]);
    core.apply(ready(RG_A, JOB_A, 0..10_000));
    while core.poll(Some(RG_A)).await.is_some() {}
    core.run_pass();
    assert!(level(NUM_EXECUTORS).target < core.queue.num_shared());

    set_fleet(&core.fleet, 0, &[]);
    core.run_pass();
    while core.poll(Some(RG_A)).await.is_some() {}
    core.run_pass();

    let mut new_core = ManualCore::with_fleet(0, &[(RG_A, NUM_EXECUTORS)]);
    new_core.apply(ready(RG_A, JOB_A, 0..10_000));
    assert_eq!(core.queue.num_shared(), new_core.queue.num_shared());
}

#[tokio::test]
async fn ticking_core_serves_parked_requests() -> anyhow::Result<()> {
    let core = ManualCore::new(AdaptiveRoundRobinConfig {
        ablation: AblationConfig {
            event_driven_refill: false,
            tick_interval_ms: NonZeroU64::new(2).expect("2 is positive"),
            reserve_for_pinned: false,
            ..AblationConfig::default()
        },
        ..AdaptiveRoundRobinConfig::default()
    });
    set_fleet(&core.fleet, 0, &[(RG_A, 1)]);
    let core = core.start();
    core.send(ready(RG_A, JOB_A, 0..10)).await;
    for rg_id in [None, Some(RG_A)] {
        for _ in 0..5 {
            assert!(dequeue(&core.queue, rg_id, SERVED_WAIT).await.is_some());
        }
    }
    core.stop().await
}

#[tokio::test]
async fn storage_without_long_polls_is_served_by_legacy_polls() -> anyhow::Result<()> {
    let storage_client = MockStorageClient::new();
    storage_client.push_ready_batch(
        DEFAULT_SESSION_ID,
        vec![make_entry(RG_A, JOB_A, TaskId::Index(7))],
    );
    let core = Box::new(AdaptiveRoundRobinConfig::default().make_core::<MockStorageClient>());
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

/// A task as the stress test tracks it.
type StressTask = (SessionId, JobId, TaskIndex);

/// One random run of a core against random requests.
struct StressRound {
    num_general: usize,
    num_pinned: Vec<usize>,
    num_control_only: usize,
    is_cancelling: bool,
}

impl StressRound {
    const NUM_JOBS: u64 = 40;

    async fn run(&self) -> anyhow::Result<()> {
        let rg_ids: Vec<ResourceGroupId> = (0..self.num_pinned.len())
            .map(|group| ResourceGroupId::from(u64::try_from(group).expect("small value")))
            .collect();
        let core = ManualCore::new(AdaptiveRoundRobinConfig::default());
        self.set_random_fleet(&core.fleet, &rg_ids);
        let core = core.start();
        let delivered: Arc<Mutex<HashMap<StressTask, usize>>> = Arc::default();
        let is_stopped = Arc::new(AtomicBool::new(false));
        let num_misrouted = Arc::new(AtomicUsize::new(0));
        let control_only = (0..self.num_control_only)
            .map(|index| ((index % 3 == 2).then_some(RG_A), true))
            .collect::<Vec<_>>();
        let consumers: Vec<_> = std::iter::repeat_n(None, self.num_general)
            .chain(
                rg_ids
                    .iter()
                    .zip(&self.num_pinned)
                    .flat_map(|(rg_id, num_pinned)| std::iter::repeat_n(Some(*rg_id), *num_pinned)),
            )
            .map(|rg_id| (rg_id, false))
            .chain(control_only)
            .map(|(rg_id, is_control_only)| {
                let consumer = StressConsumer {
                    queue: core.queue.clone(),
                    rg_id,
                    is_control_only,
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
        assert_idle_queue_is_consistent(&queue, &rg_ids);
        Ok(())
    }

    fn set_random_fleet(&self, fleet: &FleetTracker, rg_ids: &[ResourceGroupId]) {
        let num_pinned: Vec<_> = rg_ids
            .iter()
            .zip(&self.num_pinned)
            .map(|(rg_id, num_pinned)| (*rg_id, rand::rng().random_range(0..=*num_pinned)))
            .collect();
        let num_general = rand::rng().random_range(0..=self.num_general);
        set_fleet(fleet, num_general, &num_pinned);
    }

    /// # Returns
    ///
    /// The tasks that have to be delivered: those of the last session whose job was not
    /// terminated.
    async fn produce(&self, core: &RunningCore, rg_ids: &[ResourceGroupId]) -> Vec<StressTask> {
        let mut session_id = DEFAULT_SESSION_ID;
        let mut expected = Vec::new();
        for job_id in (0..Self::NUM_JOBS).map(JobId::from) {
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
            let num_control_tasks = if rand::rng().random_bool(0.5) {
                rand::rng().random_range(1..4)
            } else {
                0
            };
            let tasks = 0..num_tasks + num_control_tasks;
            core.send(InboundUpdate {
                session_id,
                control: control_entries(rg_ids[group], job_id, num_tasks..tasks.end),
                ..ready(rg_ids[group], job_id, 0..num_tasks)
            })
            .await;
            if rand::rng().random_bool(0.1) {
                self.random_pause().await;
                core.send(InboundUpdate {
                    session_id,
                    ..terminated(job_id)
                })
                .await;
            } else {
                expected.extend(tasks.map(|task_index| (session_id, job_id, task_index)));
            }
            if rand::rng().random_bool(0.1) {
                self.set_random_fleet(&core.fleet, rg_ids);
            }
            if rand::rng().random_bool(0.02) {
                session_id += 1;
                expected.clear();
            }
            if rand::rng().random_bool(0.3) {
                self.random_pause().await;
            }
        }
        expected
    }

    async fn random_pause(&self) {
        let pause = rand::rng().random_range(0..1_500);
        tokio::time::sleep(Duration::from_micros(pause)).await;
    }
}

struct StressConsumer {
    queue: DispatchQueue,
    rg_id: Option<ResourceGroupId>,
    is_control_only: bool,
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
            let request = async {
                if self.is_control_only {
                    dequeue_control(&self.queue, self.rg_id, WAIT).await
                } else {
                    dequeue(&self.queue, self.rg_id, WAIT).await
                }
            };
            let assignment = if !self.is_control_only && rand::rng().random_bool(0.3) {
                let num_executors = rand::rng().random_range(0..20);
                self.queue
                    .dequeue_ahead(self.rg_id, num_executors)
                    .await
                    .expect("a dequeue should not fail")
            } else if self.is_cancelling && rand::rng().random_bool(0.5) {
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
                || (self.is_control_only && assignment.class != TaskClass::Control)
            {
                self.num_misrouted.fetch_add(1, Ordering::Relaxed);
            }
            let TaskId::Index(task_index) = assignment.task_id else {
                panic!("only regular tasks are sent");
            };
            *self
                .delivered
                .lock()
                .expect("lock should not be poisoned")
                .entry((assignment.session_id, assignment.job_id, task_index))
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
                for num_control_only in [0, 1, 6] {
                    StressRound {
                        num_general: *num_general,
                        num_pinned: num_pinned.clone(),
                        num_control_only,
                        is_cancelling,
                    }
                    .run()
                    .await?;
                    num_rounds += 1;
                }
            }
        }
    }
    println!("{num_rounds} stress rounds passed");
    Ok(())
}

async fn poll_ahead(
    queue: &DispatchQueue,
    fleet: &FleetTracker,
    rg_id: Option<ResourceGroupId>,
) -> Option<TaskAssignment> {
    queue
        .dequeue_ahead(rg_id, fleet.num_executors(rg_id))
        .await
        .expect("a dequeue should not fail")
}

#[tokio::test]
async fn a_busy_executor_only_gets_a_task_if_as_many_as_executors_are_left() {
    const NUM_EXECUTORS: usize = 4;
    for (num_pinned, rg_id) in [(vec![], None), (vec![(RG_A, NUM_EXECUTORS)], Some(RG_A))] {
        let num_general = if num_pinned.is_empty() {
            NUM_EXECUTORS
        } else {
            0
        };
        for num_tasks in 0..=NUM_EXECUTORS + 2 {
            let mut core = ManualCore::with_fleet(num_general, &num_pinned);
            core.apply(ready(RG_A, JOB_A, 0..num_tasks));
            let mut num_ahead = 0;
            while poll_ahead(&core.queue, &core.fleet, rg_id).await.is_some() {
                num_ahead += 1;
            }
            assert_eq!(
                num_ahead,
                num_tasks.saturating_sub(NUM_EXECUTORS),
                "{num_tasks} tasks for {rg_id:?}"
            );
            for _ in num_ahead..num_tasks {
                assert!(core.poll(rg_id).await.is_some());
            }
            assert!(core.poll(rg_id).await.is_none());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn busy_executors_that_ask_at_once_leave_a_task_for_each_executor() {
    const NUM_EXECUTORS: usize = 8;
    for _ in 0..200 {
        let mut core = ManualCore::with_fleet(NUM_EXECUTORS, &[]);
        core.apply(ready(RG_A, JOB_A, 0..NUM_EXECUTORS + 3));
        let requests: Vec<_> = (0..NUM_EXECUTORS)
            .map(|_| {
                let (queue, fleet) = (core.queue.clone(), core.fleet.clone());
                tokio::spawn(async move { poll_ahead(&queue, &fleet, None).await.is_some() })
            })
            .collect();
        let mut num_ahead = 0;
        for request in requests {
            num_ahead += usize::from(request.await.expect("a request should not panic"));
        }
        assert!(
            num_ahead <= 3,
            "{num_ahead} tasks were given to busy executors"
        );
        assert_eq!(core.queue.num_shared(), NUM_EXECUTORS + 3 - num_ahead);
    }
}

#[tokio::test]
async fn a_busy_executor_never_gets_a_commit_or_cleanup_task() {
    const NUM_TASKS: usize = 5;
    for (num_general, num_pinned, rg_id) in [(2, vec![], None), (0, vec![(RG_A, 2)], Some(RG_A))] {
        let mut core = ManualCore::with_fleet(num_general, &num_pinned);
        core.apply(ready(RG_A, JOB_A, 0..NUM_TASKS));
        core.apply(finalizing(vec![
            make_entry(RG_A, JOB_B, TaskId::Commit),
            make_entry(RG_A, JOB_C, TaskId::Cleanup),
        ]));
        let empty_fleet = FleetTracker::default();
        for task_index in 0..NUM_TASKS {
            assert_eq!(
                poll_ahead(&core.queue, &empty_fleet, rg_id)
                    .await
                    .map(|assignment| assignment.task_id),
                Some(TaskId::Index(task_index))
            );
        }
        for _ in 0..3 {
            assert_eq!(poll_ahead(&core.queue, &empty_fleet, rg_id).await, None);
        }
        let mut job_ids = Vec::new();
        while let Some(assignment) = core.poll(rg_id).await {
            job_ids.push(assignment.job_id);
        }
        assert_eq!(job_ids, [JOB_B, JOB_C]);
        assert_eq!(core.queue.group(RG_A).num_claims(), 0);
    }
}

#[tokio::test]
async fn requests_of_busy_executors_take_turns_between_jobs_and_groups_as_others_do() {
    const NUM_TASKS: usize = 40;
    let jobs = [(RG_A, JOB_A), (RG_A, JOB_B), (RG_B, JOB_C)];
    let mut orders = Vec::new();
    for ahead_every in [usize::MAX, 2, 1] {
        let mut core = ManualCore::with_fleet(2, &[]);
        core.apply(ready_jobs(
            jobs.map(|(rg_id, job_id)| (rg_id, job_id, 0..NUM_TASKS)),
        ));
        let mut order = Vec::new();
        for index in 0..NUM_TASKS {
            let assignment = if index % ahead_every == ahead_every - 1 {
                poll_ahead(&core.queue, &core.fleet, None).await
            } else {
                core.poll(None).await
            };
            order.push(assignment.map(|assignment| (assignment.job_id, assignment.task_id)));
            core.run_pass();
        }
        assert!(order.iter().all(Option::is_some));
        orders.push(order);
    }
    assert_eq!(orders[0], orders[1]);
    assert_eq!(orders[0], orders[2]);
}

/// # Returns
///
/// The jobs of the next assignments of requests of `rg_id`, with the class of each task.
async fn next_jobs(
    core: &mut ManualCore,
    rg_id: Option<ResourceGroupId>,
    num_requests: usize,
) -> Vec<Option<(JobId, TaskClass)>> {
    let mut jobs = Vec::new();
    for _ in 0..num_requests {
        let assignment = core.poll(rg_id).await;
        jobs.push(assignment.map(|assignment| (assignment.job_id, assignment.class)));
        core.run_pass();
    }
    jobs
}

#[tokio::test]
async fn a_control_task_goes_before_all_queued_tasks_of_all_groups() {
    const NUM_GROUPS: u64 = 50;
    for (num_general, rg_id) in [(16, None), (0, Some(RG_A))] {
        let mut core = ManualCore::with_fleet(num_general, &[(RG_A, 16 - num_general)]);
        core.apply(ready_jobs((0..NUM_GROUPS).map(|group| {
            (ResourceGroupId::from(group), JobId::from(group), 0..1_000)
        })));
        assert!(core.poll(rg_id).await.is_some());
        for (job_id, num_before) in [(JOB_A, 0), (JOB_B, 7)] {
            let _ = next_jobs(&mut core, rg_id, num_before).await;
            core.apply(control(RG_A, job_id, 0..1));
            assert_eq!(
                next_jobs(&mut core, rg_id, 1).await,
                [Some((job_id, TaskClass::Control))]
            );
        }
    }
}

#[tokio::test]
async fn control_tasks_never_take_more_than_the_turns_of_their_group() {
    const NUM_REQUESTS: usize = 1_200;
    const NUM_JOBS: u64 = 1_000;
    let job = |group: u64, index: u64| JobId::from(10_000 * (group + 1) + index);
    for num_groups in [1, 2, 3, 10] {
        let mut core = ManualCore::with_fleet(16, &[]);
        core.apply(ready_jobs((0..num_groups).map(|group| {
            (ResourceGroupId::from(group), job(group, 0), 0..10_000)
        })));
        for index in 1..=NUM_JOBS {
            core.apply(control(RG_A, job(0, index), 0..1));
        }
        let jobs = next_jobs(&mut core, None, NUM_REQUESTS).await;
        let num_regular_of = |group| {
            jobs.iter()
                .filter(|taken| **taken == Some((job(group, 0), TaskClass::Regular)))
                .count()
        };
        let num_per_group = NUM_REQUESTS / usize::try_from(num_groups).expect("small value");
        for group in 1..num_groups {
            assert!(
                num_regular_of(group).abs_diff(num_per_group) <= MAX_TURNS_TAKEN,
                "group {group} of {num_groups} got {}",
                num_regular_of(group)
            );
        }
        if num_groups == 1 {
            assert_eq!(num_regular_of(0), (NUM_REQUESTS - MAX_TURNS_TAKEN) / 2);
        }
    }
}

#[tokio::test]
async fn control_tasks_leave_every_other_turn_of_a_pinned_group_to_regular_ones() {
    let mut core = ManualCore::with_fleet(0, &[(RG_A, 4)]);
    core.apply(ready(RG_A, JOB_A, 0..1_000));
    core.apply(control(RG_A, JOB_B, 0..500));
    let jobs = next_jobs(&mut core, Some(RG_A), 400).await;
    let num_regular = jobs
        .iter()
        .filter(|taken| **taken == Some((JOB_A, TaskClass::Regular)))
        .count();
    assert_eq!(num_regular, (400 - MAX_TURNS_TAKEN) / 2);
    assert!(jobs.iter().all(Option::is_some));
}

#[tokio::test]
async fn control_tasks_of_jobs_and_groups_take_turns() {
    let mut core = ManualCore::with_fleet(16, &[]);
    core.apply(control(RG_A, JOB_A, 0..100));
    core.apply(control(RG_A, JOB_B, 0..1));
    core.apply(control(RG_B, JOB_C, 0..1));
    let mut first_jobs = HashSet::new();
    for _ in 0..4 {
        let assignment = poll_control(&core.queue, None).await;
        first_jobs.extend(assignment.map(|assignment| assignment.job_id));
    }
    assert_eq!(first_jobs, HashSet::from([JOB_A, JOB_B, JOB_C]));
}

#[tokio::test]
async fn a_control_only_request_gets_no_other_task() {
    let mut core = ManualCore::with_fleet(4, &[]);
    core.apply(ready(RG_A, JOB_A, 0..10));
    core.apply(finalizing(vec![make_entry(RG_A, JOB_B, TaskId::Commit)]));
    for rg_id in [None, Some(RG_A)] {
        assert_eq!(poll_control(&core.queue, rg_id).await, None);
        core.apply(control(RG_A, JOB_C, 0..1));
        assert_eq!(
            poll_control(&core.queue, rg_id)
                .await
                .map(|assignment| (assignment.job_id, assignment.class)),
            Some((JOB_C, TaskClass::Control))
        );
        core.apply(control(RG_B, JOB_C, 0..1));
        assert_eq!(poll_control(&core.queue, Some(RG_A)).await, None);
        assert!(poll_control(&core.queue, None).await.is_some());
    }
}

#[tokio::test]
async fn control_tasks_of_an_ended_job_or_session_are_dropped() {
    let mut core = ManualCore::with_fleet(4, &[]);
    core.apply(control(RG_A, JOB_A, 0..3));
    core.apply(control(RG_A, JOB_B, 0..1));
    core.apply(terminated(JOB_A));
    core.apply(control(RG_A, JOB_A, 3..4));
    assert_eq!(
        next_jobs(&mut core, None, 2).await,
        [Some((JOB_B, TaskClass::Control)), None]
    );

    core.apply(control(RG_A, JOB_B, 1..3));
    core.apply(InboundUpdate {
        session_id: DEFAULT_SESSION_ID + 1,
        ..control(RG_A, JOB_C, 0..1)
    });
    assert_eq!(
        next_jobs(&mut core, None, 2).await,
        [Some((JOB_C, TaskClass::Control)), None]
    );
    core.run_pass();
    assert_idle_queue_is_consistent(&core.queue, &[RG_A, RG_B]);
}

#[tokio::test]
async fn a_rescheduled_control_task_is_a_control_task_again() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(4, &[]).start();
    core.send(ready(RG_A, JOB_A, 0..100)).await;
    core.send(control(RG_A, JOB_B, 0..1)).await;
    let assignment = dequeue_control(&core.queue, None, SERVED_WAIT)
        .await
        .expect("the control task should be dispatched");
    core.reschedule_queue_sender.send(assignment)?;
    let again = dequeue_control(&core.queue, None, SERVED_WAIT).await;
    assert_eq!(
        again.map(|again| TaskAssignment {
            id: assignment.id,
            ..again
        }),
        Some(assignment)
    );
    core.stop().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_waiting_control_only_request_goes_before_waiting_general_ones() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(4, &[]).start();
    let queue = core.queue.clone();
    let general = tokio::spawn(async move { dequeue(&queue, None, SERVED_WAIT).await });
    wait_until(|| core.queue.num_general_waiting() == 1).await?;
    for task_index in 0..20 {
        let queue = core.queue.clone();
        let control_only =
            tokio::spawn(async move { dequeue_control(&queue, None, SERVED_WAIT).await });
        wait_until(|| core.queue.num_control_waiting() == 1).await?;
        core.send(control(RG_A, JOB_A, task_index..task_index + 1))
            .await;
        assert!(control_only.await?.is_some());
        assert_eq!(core.queue.num_general_waiting(), 1);
    }
    core.send(control(RG_A, JOB_A, 20..21)).await;
    assert!(general.await?.is_some());
    core.stop().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn waiting_pinned_requests_get_an_arriving_control_task() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(4, &[(RG_A, 1)]).start();
    for is_control_only in [false, true] {
        let queue = core.queue.clone();
        let request = tokio::spawn(async move {
            if is_control_only {
                dequeue_control(&queue, Some(RG_A), SERVED_WAIT).await
            } else {
                dequeue(&queue, Some(RG_A), SERVED_WAIT).await
            }
        });
        settle().await;
        core.send(control(RG_B, JOB_B, 0..1)).await;
        core.send(control(RG_A, JOB_A, 0..1)).await;
        assert_eq!(
            request.await?.map(|assignment| assignment.job_id),
            Some(JOB_A)
        );
    }
    core.stop().await
}

#[tokio::test]
async fn a_control_only_request_that_ends_with_a_task_on_its_way_wakes_the_core() {
    let mut core = ManualCore::with_fleet(4, &[]);
    {
        let queue = core.queue.clone();
        let mut request = pin!(dequeue_control(&queue, None, SERVED_WAIT));
        assert!(
            request
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        core.apply(control(RG_A, JOB_A, 0..1));
        assert_eq!(core.poll(None).await, None);
        assert!(core.queue.signal().is_armed());
    }
    assert!(!core.queue.signal().is_armed());
    core.run_pass();
    assert!(core.poll(None).await.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_control_only_request_leaves_its_task_to_a_general_one() -> anyhow::Result<()> {
    let core = ManualCore::with_fleet(1, &[]).start();
    for task_index in 0..500 {
        let queue = core.queue.clone();
        let general = tokio::spawn(async move { dequeue(&queue, None, SERVED_WAIT).await });
        let queue = core.queue.clone();
        let wait = Duration::from_micros(rand::rng().random_range(1_000..2_000));
        let control_only = tokio::spawn(async move { dequeue_control(&queue, None, wait).await });
        tokio::time::sleep(Duration::from_micros(
            rand::rng().random_range(1_000..2_000),
        ))
        .await;
        core.send(control(RG_A, JOB_A, task_index..task_index + 1))
            .await;
        if control_only.await?.is_some() {
            core.send(control(RG_A, JOB_A, task_index..task_index + 1))
                .await;
        }
        assert!(general.await?.is_some(), "task {task_index} is stranded");
    }
    core.stop().await
}

#[tokio::test]
async fn a_control_job_gets_as_many_turns_as_each_other_job_of_its_group() {
    const NUM_REQUESTS: usize = 1_200;
    const CONTROL_JOB: JobId = JobId::from(1_000);
    const OTHER_JOB: JobId = JobId::from(2_000);
    for (num_siblings, num_groups, rg_id) in [
        (1, 1, None),
        (1, 2, None),
        (9, 1, None),
        (9, 2, None),
        (1, 1, Some(RG_A)),
        (9, 1, Some(RG_A)),
    ] {
        let num_pinned = 16 * usize::from(rg_id.is_some());
        let mut core = ManualCore::with_fleet(16 - num_pinned, &[(RG_A, num_pinned)]);
        core.apply(ready_jobs(
            (0..num_siblings).map(|sibling| (RG_A, JobId::from(sibling), 0..2_000)),
        ));
        if num_groups == 2 {
            core.apply(ready(RG_B, OTHER_JOB, 0..2_000));
        }
        let _ = next_jobs(&mut core, rg_id, 400).await;
        core.apply(control(RG_A, CONTROL_JOB, 0..2_000));
        let jobs = next_jobs(&mut core, rg_id, NUM_REQUESTS).await;
        let num_of = |job_id| {
            jobs.iter()
                .flatten()
                .filter(|(taken, _)| *taken == job_id)
                .count()
        };
        let num_per_group = NUM_REQUESTS / num_groups;
        let num_per_job = num_per_group / usize::try_from(num_siblings + 1).expect("small value");
        for job_id in (0..num_siblings).map(JobId::from).chain([CONTROL_JOB]) {
            assert!(
                num_of(job_id).abs_diff(num_per_job) <= MAX_TURNS_TAKEN,
                "job {job_id} beside {num_siblings} in {num_groups} groups for {rg_id:?} got {} \
                 instead of {num_per_job}",
                num_of(job_id)
            );
        }
        if num_groups == 2 {
            assert!(num_of(OTHER_JOB).abs_diff(num_per_group) <= MAX_TURNS_TAKEN);
        }
    }
}

#[tokio::test]
async fn a_busy_executor_gets_nothing_while_a_control_task_has_its_turn() {
    for rg_id in [None, Some(RG_A)] {
        let num_pinned = 4 * usize::from(rg_id.is_some());
        let mut core = ManualCore::with_fleet(4 - num_pinned, &[(RG_A, num_pinned)]);
        core.apply(ready(RG_A, JOB_A, 0..1_000));
        core.apply(control(RG_A, JOB_B, 0..1));
        for _ in 0..100 {
            assert_eq!(poll_ahead(&core.queue, &core.fleet, rg_id).await, None);
            core.run_pass();
        }
        assert_eq!(
            next_jobs(&mut core, rg_id, 1).await,
            [Some((JOB_B, TaskClass::Control))]
        );
        assert!(
            poll_ahead(&core.queue, &core.fleet, rg_id)
                .await
                .is_some_and(|assignment| assignment.job_id == JOB_A)
        );

        core.apply(control(RG_A, JOB_B, 1..1_000));
        let _ = next_jobs(&mut core, rg_id, 2 * MAX_TURNS_TAKEN).await;
        let mut num_ahead = 0;
        for _ in 0..100 {
            num_ahead += usize::from(
                poll_ahead(&core.queue, &core.fleet, rg_id)
                    .await
                    .is_some_and(|assignment| assignment.job_id == JOB_A),
            );
            let _ = next_jobs(&mut core, rg_id, 1).await;
        }
        assert!(num_ahead >= 99, "{num_ahead} of 100 for {rg_id:?}");
    }
}

#[tokio::test]
async fn a_busy_executor_gets_a_task_if_a_control_only_request_will_take_the_control_task() {
    let mut core = ManualCore::with_fleet(4, &[]);
    core.apply(ready(RG_A, JOB_A, 0..1_000));
    let queue = core.queue.clone();
    let mut request = pin!(dequeue_control(&queue, None, SERVED_WAIT));
    let mut context = Context::from_waker(Waker::noop());
    assert!(request.as_mut().poll(&mut context).is_pending());
    core.apply(control(RG_A, JOB_B, 0..1));
    assert!(poll_ahead(&core.queue, &core.fleet, None).await.is_some());
    assert!(matches!(
        request.as_mut().poll(&mut context),
        Poll::Ready(Some(assignment)) if assignment.job_id == JOB_B
    ));
}

#[tokio::test]
async fn a_regular_task_is_served_at_once_if_a_general_request_takes_the_control_task() {
    let mut core = ManualCore::with_fleet(4, &[]);
    let queue = core.queue.clone();
    let mut context = Context::from_waker(Waker::noop());
    let mut control_only = pin!(dequeue_control(&queue, None, SERVED_WAIT));
    let mut first = pin!(dequeue(&queue, None, SERVED_WAIT));
    let mut second = pin!(dequeue(&queue, None, SERVED_WAIT));
    assert!(control_only.as_mut().poll(&mut context).is_pending());
    assert!(first.as_mut().poll(&mut context).is_pending());
    assert!(second.as_mut().poll(&mut context).is_pending());
    core.apply(InboundUpdate {
        control: control_entries(RG_A, JOB_A, 0..1),
        ..ready(RG_B, JOB_B, 0..1)
    });
    while !queue.signal().is_armed() {
        core.run_pass();
    }
    assert!(matches!(
        first.as_mut().poll(&mut context),
        Poll::Ready(Some(assignment)) if assignment.class == TaskClass::Control
    ));
    assert!(matches!(
        second.as_mut().poll(&mut context),
        Poll::Ready(Some(assignment)) if assignment.job_id == JOB_B
    ));
}

#[tokio::test]
async fn a_control_task_without_a_turn_is_served_if_nothing_else_waits() {
    let mut core = ManualCore::with_fleet(4, &[]);
    core.apply(ready(RG_A, JOB_A, 0..100));
    core.apply(control(RG_A, JOB_B, 0..MAX_TURNS_TAKEN));
    let _ = next_jobs(&mut core, None, MAX_TURNS_TAKEN).await;
    core.apply(terminated(JOB_A));
    core.apply(control(RG_A, JOB_C, 0..1));
    assert_eq!(
        next_jobs(&mut core, None, 1).await,
        [Some((JOB_C, TaskClass::Control))]
    );
}

#[tokio::test]
async fn a_control_task_of_another_job_doesnt_wait_for_one_that_used_its_turns() {
    const NUM_SIBLINGS: u64 = 50;
    for rg_id in [None, Some(RG_A)] {
        let num_pinned = 16 * usize::from(rg_id.is_some());
        let mut core = ManualCore::with_fleet(16 - num_pinned, &[(RG_A, num_pinned)]);
        core.apply(ready_jobs(
            (0..NUM_SIBLINGS).map(|sibling| (RG_A, JobId::from(sibling), 0..1_000)),
        ));
        core.apply(control(RG_A, JobId::from(1_000), 0..1_000));
        let _ = next_jobs(&mut core, rg_id, 4 * MAX_TURNS_TAKEN).await;
        for job_id in (2_000..2_020).map(JobId::from) {
            core.apply(control(RG_A, job_id, 0..1));
            assert_eq!(
                next_jobs(&mut core, rg_id, 1).await,
                [Some((job_id, TaskClass::Control))]
            );
            let _ = next_jobs(&mut core, rg_id, 3).await;
        }
    }
}

#[tokio::test]
async fn a_job_whose_control_tasks_come_one_by_one_gets_no_more_turns() {
    const NUM_SIBLINGS: u64 = 9;
    const NUM_REQUESTS: usize = 1_000;
    for (num_groups, rg_id) in [(1, None), (2, None), (1, Some(RG_A))] {
        let num_pinned = 16 * usize::from(rg_id.is_some());
        let mut core = ManualCore::with_fleet(16 - num_pinned, &[(RG_A, num_pinned)]);
        core.apply(ready_jobs(
            (0..NUM_SIBLINGS).map(|sibling| (RG_A, JobId::from(sibling), 0..2_000)),
        ));
        if num_groups == 2 {
            core.apply(ready(RG_B, JobId::from(2_000), 0..2_000));
        }
        let mut num_control = 0;
        let mut is_queued = false;
        for task_index in 0..NUM_REQUESTS {
            if !is_queued {
                core.apply(control(
                    RG_A,
                    JobId::from(1_000),
                    task_index..task_index + 1,
                ));
            }
            let jobs = next_jobs(&mut core, rg_id, 1).await;
            is_queued = !matches!(jobs[..], [Some((_, TaskClass::Control))]);
            num_control += usize::from(!is_queued);
        }
        assert!(
            num_control.abs_diff(NUM_REQUESTS / num_groups / 10) <= MAX_TURNS_TAKEN,
            "{num_control} control tasks in {num_groups} groups for {rg_id:?}"
        );
    }
}

#[tokio::test]
async fn the_lanes_of_control_jobs_are_dropped_when_their_turns_have_passed() {
    let mut core = ManualCore::with_fleet(4, &[]);
    core.apply(ready(RG_A, JOB_A, 0..1_000));
    for job_id in (1_000..1_100).map(JobId::from) {
        core.apply(control(RG_A, job_id, 0..1));
        let _ = next_jobs(&mut core, None, 2).await;
    }
    assert!(core.queue.group(RG_A).num_control_lanes() <= 2);
}

#[tokio::test]
async fn a_control_task_without_a_turn_needs_no_other_hint_if_nothing_else_waits() {
    for num_regular in 1..=2 {
        let mut core = ManualCore::with_fleet(4, &[]);
        core.apply(ready(RG_B, JOB_B, 0..num_regular));
        core.apply(control(RG_A, JOB_C, 0..MAX_TURNS_TAKEN));
        for _ in 0..MAX_TURNS_TAKEN + num_regular {
            assert!(core.poll(None).await.is_some());
        }
        core.apply(control(RG_A, JOB_C, 0..1));
        assert_eq!(
            core.poll(None).await.map(|assignment| assignment.job_id),
            Some(JOB_C)
        );
    }
}

#[tokio::test]
async fn regular_tasks_keep_every_other_turn_of_their_group_if_more_and_more_control_jobs_come() {
    const NUM_REQUESTS: usize = 800;
    const OTHER_JOB: JobId = JobId::from(20_000);
    for (num_groups, rg_id) in [(1, None), (2, None), (1, Some(RG_A))] {
        let num_pinned = 16 * usize::from(rg_id.is_some());
        let mut core = ManualCore::with_fleet(16 - num_pinned, &[(RG_A, num_pinned)]);
        core.apply(ready(RG_A, JOB_A, 0..2_000));
        if num_groups == 2 {
            core.apply(ready(RG_B, OTHER_JOB, 0..2_000));
        }
        for job_id in (1_000..2_000).map(JobId::from) {
            core.apply(control(RG_A, job_id, 0..1));
        }
        let num_regular = next_jobs(&mut core, rg_id, NUM_REQUESTS)
            .await
            .into_iter()
            .filter(|taken| *taken == Some((JOB_A, TaskClass::Regular)))
            .count();
        assert!(
            num_regular.abs_diff(NUM_REQUESTS / num_groups / 2) <= MAX_TURNS_TAKEN,
            "{num_regular} regular tasks in {num_groups} groups for {rg_id:?}"
        );
    }
}
