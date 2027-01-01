//! The mock storage service: the ready lanes, the job ledger, and the transports that serve them.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;
use std::sync::RwLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use async_channel::Receiver;
use async_channel::Sender;
use async_trait::async_trait;
use clap::ValueEnum;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;
use spider_proto_rust::common;
use spider_proto_rust::storage;
use spider_proto_rust::storage::InboundQueueService;
use spider_proto_rust::storage::InboundQueueServiceServer;
use spider_proto_rust::storage::SchedulerRegistrationService;
use spider_proto_rust::storage::SchedulerRegistrationServiceServer;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::sync::mpsc;
use tokio::sync::mpsc::UnboundedSender;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::Streaming;
use tonic::codegen::BoxStream;
use tonic::codegen::tokio_stream::Stream;
use tonic::codegen::tokio_stream::StreamExt;
use tonic::codegen::tokio_stream::wrappers::ReceiverStream;
use tonic::codegen::tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

pub const STORAGE_THREAD_NAME: &str = "mock-storage";

/// The kind of a task within its job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaskKey {
    Index(u64),
    Commit,
    Cleanup,
}

impl TaskKey {
    pub fn from_proto(task_id: Option<common::TaskId>) -> Option<Self> {
        Some(match task_id?.kind? {
            common::task_id::Kind::Index(index) => Self::Index(index),
            common::task_id::Kind::Commit(_) => Self::Commit,
            common::task_id::Kind::Cleanup(_) => Self::Cleanup,
        })
    }

    const fn to_proto(self) -> common::TaskId {
        let kind = match self {
            Self::Index(index) => common::task_id::Kind::Index(index),
            Self::Commit => common::task_id::Kind::Commit(common::Void {}),
            Self::Cleanup => common::task_id::Kind::Cleanup(common::Void {}),
        };
        common::TaskId { kind: Some(kind) }
    }
}

/// A job and its live counters.
pub struct Job {
    pub id: u64,
    pub rg: u64,
    pub num_ready: AtomicU64,
    pub num_dispatched: AtomicU64,
    pub has_commit: AtomicBool,
    pub has_cleanup: AtomicBool,
    pub terminated_at: OnceLock<Instant>,
    pub finished_sender: Option<UnboundedSender<()>>,
}

impl Job {
    pub fn num_outstanding(&self) -> u64 {
        let num_dispatched = self.num_dispatched.load(Ordering::Acquire);
        self.num_ready
            .load(Ordering::Acquire)
            .saturating_sub(num_dispatched)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
pub enum InboundRpc {
    PollInbound,
    StreamInbound,
}

/// Everything a scheduler can learn from storage, independent of the transport that carries it.
#[derive(Clone)]
pub struct MockStorage {
    inner: Arc<Inner>,
}

impl MockStorage {
    pub fn new(rtt: Duration, refused_rpcs: Vec<InboundRpc>) -> Self {
        let (termination_sender, termination_receiver) =
            async_channel::bounded(TERMINATION_LANE_CAPACITY);
        Self {
            inner: Arc::new(Inner {
                lanes: [Lane::new(), Lane::new(), Lane::new()],
                jobs: RwLock::new(Vec::new()),
                num_terminations: AtomicU64::new(0),
                termination_sender,
                termination_receiver,
                registrations: Mutex::new(0),
                arrival: Notify::new(),
                slot: Mutex::new(InboundSlot::default()),
                inbound_stats: Mutex::new(InboundStats::default()),
                one_way_delay: rtt / 2,
                refused_rpcs,
            }),
        }
    }

    pub fn create_job(&self, rg: u64, finished_sender: Option<UnboundedSender<()>>) -> Arc<Job> {
        let mut jobs = self.inner.jobs.write().expect("job table poisoned");
        let job = Arc::new(Job {
            id: jobs.len() as u64 + 1,
            rg,
            num_ready: AtomicU64::new(0),
            num_dispatched: AtomicU64::new(0),
            has_commit: AtomicBool::new(false),
            has_cleanup: AtomicBool::new(false),
            terminated_at: OnceLock::new(),
            finished_sender,
        });
        jobs.push(job.clone());
        job
    }

    pub fn job(&self, job_id: u64) -> Option<Arc<Job>> {
        let index = usize::try_from(job_id.checked_sub(1)?).ok()?;
        self.inner
            .jobs
            .read()
            .expect("job table poisoned")
            .get(index)
            .cloned()
    }

    pub fn jobs(&self) -> Vec<Arc<Job>> {
        self.inner.jobs.read().expect("job table poisoned").clone()
    }

    /// Makes the next `count` tasks of `job` ready.
    ///
    /// # Returns
    ///
    /// The time the first of them became ready.
    pub fn push_ready(&self, job: &Job, count: u64) -> Instant {
        let ready_at = Instant::now();
        let first = job.num_ready.fetch_add(count, Ordering::AcqRel);
        for index in first..first + count {
            self.inner.lanes[LANE_READY].push(job, TaskKey::Index(index));
        }
        self.inner.arrival.notify_waiters();
        ready_at
    }

    pub fn push_commit(&self, job: &Job) {
        job.has_commit.store(true, Ordering::Release);
        job.num_ready.fetch_add(1, Ordering::AcqRel);
        self.inner.lanes[LANE_COMMIT].push(job, TaskKey::Commit);
        self.inner.arrival.notify_waiters();
    }

    /// Terminates `job`. As in the real storage service, entries already in a lane stay there, and
    /// only the inbound poll and the stream report the termination.
    pub fn terminate(&self, job: &Job, with_cleanup: bool) -> Instant {
        *job.terminated_at.get_or_init(|| {
            self.inner.num_terminations.fetch_add(1, Ordering::Relaxed);
            let terminated_at = Instant::now();
            if with_cleanup {
                job.has_cleanup.store(true, Ordering::Release);
                job.num_ready.fetch_add(1, Ordering::AcqRel);
                self.inner.lanes[LANE_CLEANUP].push(job, TaskKey::Cleanup);
                self.inner.arrival.notify_waiters();
            } else {
                self.push_termination(job);
            }
            terminated_at
        })
    }

    pub fn push_termination(&self, job: &Job) {
        self.inner
            .termination_sender
            .force_send(job.id)
            .expect("the termination lane is never closed");
        self.inner.arrival.notify_waiters();
    }

    /// # Returns
    ///
    /// The cumulative transport counters.
    pub fn stats(&self) -> StorageStats {
        StorageStats {
            lanes: std::array::from_fn(|lane| self.inner.lanes[lane].stats().clone()),
            inbound: self.inner.inbound_stats().clone(),
            num_terminations: self.inner.num_terminations.load(Ordering::Relaxed),
        }
    }

    pub async fn serve(self, listener: TcpListener) -> Result<(), tonic::transport::Error> {
        Server::builder()
            .add_service(InboundQueueServiceServer::new(self.clone()))
            .add_service(SchedulerRegistrationServiceServer::new(self))
            .serve_with_incoming(TcpIncoming::from(listener).with_nodelay(Some(true)))
            .await
    }

    async fn poll(
        &self,
        lane: usize,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        delay(self.inner.one_way_delay).await;
        let request = request.into_inner();
        let max_items = usize::try_from(request.max_items)
            .map_err(|_| Status::invalid_argument("max_items does not fit in `usize`"))?;
        let lane = &self.inner.lanes[lane];
        let entries = recv_batch(
            &lane.receiver,
            max_items,
            Duration::from_millis(request.wait_ms),
        )
        .await
        .map_err(|()| Status::internal("inbound queue closed"))?;
        lane.stats().record_poll(entries.len());
        delay(self.inner.one_way_delay).await;
        Ok(Response::new(storage::PollReadyTasksResponse {
            tasks: Some(storage::ReadyTasks {
                session_id: SESSION_ID,
                tasks: entries.into_iter().map(Entry::into_proto).collect(),
            }),
        }))
    }

    fn ensure_accepted(&self, rpc: InboundRpc) -> Result<(), Status> {
        if self.inner.refused_rpcs.contains(&rpc) {
            return Err(Status::unimplemented(format!("`{rpc:?}` is refused")));
        }
        Ok(())
    }

    async fn wait_for_batch(
        &self,
        request: storage::PollInboundRequest,
    ) -> Result<storage::InboundBatch, Status> {
        let max_ready = usize::try_from(request.max_ready)
            .map_err(|_| Status::invalid_argument("max_ready does not fit in `usize`"))?;
        let generation = self.inner.claim_slot(request.scheduler_id)?;
        if request.session_id != SESSION_ID {
            return Ok(EMPTY_BATCH);
        }
        let deadline = tokio::time::sleep(Duration::from_millis(request.wait_ms));
        tokio::pin!(deadline);
        loop {
            let arrived = self.inner.arrival.notified();
            tokio::pin!(arrived);
            arrived.as_mut().enable();
            let batch = self
                .inner
                .next_poll_batch(generation, request.acked_seq, max_ready)?;
            if let Some(batch) = batch {
                return Ok(batch);
            }
            tokio::select! {
                () = arrived => {}
                () = &mut deadline => return Ok(EMPTY_BATCH),
            }
        }
    }

    async fn feed_stream(
        &self,
        controls: impl Stream<Item = storage::InboundControl> + Send,
        output: &mpsc::Sender<Delayed<Result<storage::InboundBatch, Status>>>,
    ) -> Result<(), Status> {
        tokio::pin!(controls);
        let Some(mut control) = controls.next().await else {
            return Ok(());
        };
        let generation = self.inner.claim_slot(control.scheduler_id)?;
        let mut is_session_announced = false;
        let mut is_resumed = false;
        loop {
            let arrived = self.inner.arrival.notified();
            tokio::pin!(arrived);
            arrived.as_mut().enable();
            let mut batches = if control.session_id == SESSION_ID {
                let batches = self
                    .inner
                    .next_stream_batches(generation, &control, !is_resumed)?;
                is_resumed = true;
                batches
            } else {
                self.inner.slot().ensure_current(generation)?;
                Vec::new()
            };
            if control.session_id != SESSION_ID && !is_session_announced {
                is_session_announced = true;
                batches.push(EMPTY_BATCH);
            }
            self.inner.inbound_stats().num_stream_batches += batches.len() as u64;
            for batch in batches {
                if output
                    .send(Delayed::new(Ok(batch), self.inner.one_way_delay))
                    .await
                    .is_err()
                {
                    return Ok(());
                }
            }
            tokio::select! {
                () = arrived => {}
                next = controls.next() => match next {
                    Some(next) => control = next,
                    None => return Ok(()),
                },
                () = output.closed() => return Ok(()),
            }
        }
    }
}

#[async_trait]
impl InboundQueueService for MockStorage {
    type StreamInboundStream = BoxStream<storage::InboundBatch>;

    async fn poll_ready_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        self.poll(LANE_READY, request).await
    }

    async fn poll_ready_commit_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        self.poll(LANE_COMMIT, request).await
    }

    async fn poll_ready_cleanup_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        self.poll(LANE_CLEANUP, request).await
    }

    async fn poll_inbound(
        &self,
        request: Request<storage::PollInboundRequest>,
    ) -> Result<Response<storage::InboundBatch>, Status> {
        self.ensure_accepted(InboundRpc::PollInbound)?;
        delay(self.inner.one_way_delay).await;
        let result = self.wait_for_batch(request.into_inner()).await;
        {
            let mut stats = self.inner.inbound_stats();
            stats.num_polls += 1;
            stats.num_empty_polls += u64::from(result.as_ref().is_ok_and(|batch| batch.seq == 0));
        }
        delay(self.inner.one_way_delay).await;
        result.map(Response::new)
    }

    async fn stream_inbound(
        &self,
        request: Request<Streaming<storage::InboundControl>>,
    ) -> Result<Response<Self::StreamInboundStream>, Status> {
        self.ensure_accepted(InboundRpc::StreamInbound)?;
        self.inner.inbound_stats().num_streams += 1;
        let one_way_delay = self.inner.one_way_delay;

        let mut incoming = request.into_inner();
        let (control_sender, control_receiver) = mpsc::unbounded_channel();
        let storage = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    message = incoming.message() => {
                        let Ok(Some(control)) = message else {
                            return;
                        };
                        storage.inner.inbound_stats().num_stream_controls += 1;
                        if control_sender.send(Delayed::new(control, one_way_delay)).is_err() {
                            return;
                        }
                    }
                    () = control_sender.closed() => return,
                }
            }
        });

        let (batch_sender, batch_receiver) = mpsc::channel(MAX_UNACKED_STREAM_BATCHES + 1);
        let storage = self.clone();
        tokio::spawn(async move {
            let controls = UnboundedReceiverStream::new(control_receiver).then(Delayed::into_item);
            if let Err(status) = storage.feed_stream(controls, &batch_sender).await {
                let _ = batch_sender
                    .send(Delayed::new(Err(status), one_way_delay))
                    .await;
            }
        });
        Ok(Response::new(Box::pin(
            ReceiverStream::new(batch_receiver).then(Delayed::into_item),
        )))
    }
}

#[async_trait]
impl SchedulerRegistrationService for MockStorage {
    async fn register_scheduler(
        &self,
        _request: Request<storage::RegisterSchedulerRequest>,
    ) -> Result<Response<storage::RegisterSchedulerResponse>, Status> {
        let scheduler_id = {
            let mut registrations = self
                .inner
                .registrations
                .lock()
                .expect("registrations poisoned");
            *registrations += 1;
            *registrations
        };
        self.inner.slot().hand_over(scheduler_id);
        self.inner.arrival.notify_waiters();
        Ok(Response::new(storage::RegisterSchedulerResponse {
            registration: Some(storage::SchedulerRegistration {
                scheduler_id,
                session_id: SESSION_ID,
            }),
        }))
    }

    async fn get_schedulers(
        &self,
        _request: Request<common::Void>,
    ) -> Result<Response<storage::GetSchedulersResponse>, Status> {
        Err(Status::unimplemented("not used by the scheduler"))
    }
}

/// Counters over every transport call that reached storage, per lane.
#[derive(Clone)]
pub struct StorageStats {
    lanes: [LaneStats; 3],
    inbound: InboundStats,
    num_terminations: u64,
}

impl StorageStats {
    pub fn num_polls(&self) -> u64 {
        self.lanes.iter().map(|lane| lane.num_polls).sum::<u64>()
            + self.inbound.num_polls
            + self.inbound.num_stream_controls
    }

    pub fn to_json(&self) -> Value {
        let lanes: HashMap<&str, Value> = ["ready", "commit", "cleanup"]
            .into_iter()
            .zip(&self.lanes)
            .map(|(name, lane)| {
                let stats = json!({
                    "polls": lane.num_polls,
                    "empty_polls": lane.num_empty_polls,
                    "items": lane.num_items,
                    "max_batch": lane.max_batch,
                });
                (name, stats)
            })
            .collect();
        json!({
            "lanes": lanes,
            "inbound": {
                "polls": self.inbound.num_polls,
                "empty_polls": self.inbound.num_empty_polls,
                "streams": self.inbound.num_streams,
                "stream_controls": self.inbound.num_stream_controls,
                "stream_batches": self.inbound.num_stream_batches,
                "resent_batches": self.inbound.num_resent_batches,
                "items": self.inbound.num_items,
                "max_batch": self.inbound.max_batch,
                "terminations": self.inbound.num_terminations,
            },
            "terminations": self.num_terminations,
        })
    }
}

const SESSION_ID: u64 = 1;
const LANE_READY: usize = 0;
const LANE_COMMIT: usize = 1;
const LANE_CLEANUP: usize = 2;

const TERMINATION_LANE_CAPACITY: usize = 65_536;
const MAX_BATCH_ENTRIES: usize = 8192;
const MAX_BATCH_TERMINATIONS: usize = 4096;
const MAX_UNACKED_STREAM_BATCHES: usize = 4;

const EMPTY_BATCH: storage::InboundBatch = storage::InboundBatch {
    session_id: SESSION_ID,
    seq: 0,
    terminated_job_ids: Vec::new(),
    tasks: Vec::new(),
};

struct Inner {
    lanes: [Lane; 3],
    jobs: RwLock<Vec<Arc<Job>>>,
    num_terminations: AtomicU64,
    termination_sender: Sender<u64>,
    termination_receiver: Receiver<u64>,
    registrations: Mutex<u64>,
    arrival: Notify,
    slot: Mutex<InboundSlot>,
    inbound_stats: Mutex<InboundStats>,
    one_way_delay: Duration,
    refused_rpcs: Vec<InboundRpc>,
}

impl Inner {
    fn slot(&self) -> MutexGuard<'_, InboundSlot> {
        self.slot.lock().expect("inbound slot poisoned")
    }

    fn inbound_stats(&self) -> MutexGuard<'_, InboundStats> {
        self.inbound_stats.lock().expect("inbound stats poisoned")
    }

    fn claim_slot(&self, scheduler_id: u64) -> Result<u64, Status> {
        let generation = {
            let mut slot = self.slot();
            if scheduler_id < slot.owner {
                return Err(Status::failed_precondition(
                    "a newer scheduler has registered",
                ));
            }
            if scheduler_id > slot.owner {
                slot.hand_over(scheduler_id);
            }
            slot.generation += 1;
            slot.generation
        };
        self.arrival.notify_waiters();
        Ok(generation)
    }

    fn next_poll_batch(
        &self,
        generation: u64,
        acked_seq: u64,
        max_ready: usize,
    ) -> Result<Option<storage::InboundBatch>, Status> {
        let mut slot = self.slot();
        slot.ensure_current(generation)?;
        slot.acknowledge(acked_seq);
        if let Some(batch) = slot.unacked.front() {
            self.inbound_stats().num_resent_batches += 1;
            return Ok(Some(batch.clone()));
        }
        let batch = self.take_batch(&mut slot, max_ready);
        drop(slot);
        Ok(batch)
    }

    fn next_stream_batches(
        &self,
        generation: u64,
        control: &storage::InboundControl,
        is_resuming: bool,
    ) -> Result<Vec<storage::InboundBatch>, Status> {
        let mut slot = self.slot();
        slot.ensure_current(generation)?;
        slot.acknowledge(control.acked_seq);
        let mut batches = Vec::new();
        if is_resuming {
            batches.extend(slot.unacked.iter().cloned());
            self.inbound_stats().num_resent_batches += batches.len() as u64;
        }
        while slot.unacked.len() < MAX_UNACKED_STREAM_BATCHES {
            let credit = control.ready_limit.saturating_sub(slot.num_ready_sent);
            let max_ready = usize::try_from(credit).unwrap_or(usize::MAX);
            let Some(batch) = self.take_batch(&mut slot, max_ready) else {
                break;
            };
            batches.push(batch);
        }
        drop(slot);
        Ok(batches)
    }

    fn take_batch(
        &self,
        slot: &mut InboundSlot,
        max_ready: usize,
    ) -> Option<storage::InboundBatch> {
        let terminated_job_ids: Vec<u64> =
            std::iter::from_fn(|| self.termination_receiver.try_recv().ok())
                .take(MAX_BATCH_TERMINATIONS)
                .collect();
        let mut tasks = Vec::new();
        let mut num_ready = 0;
        for (lane, limit) in [
            (LANE_CLEANUP, usize::MAX),
            (LANE_COMMIT, usize::MAX),
            (LANE_READY, max_ready),
        ] {
            let limit = limit.min(MAX_BATCH_ENTRIES - tasks.len());
            let num_tasks_before = tasks.len();
            tasks.extend(
                std::iter::from_fn(|| self.lanes[lane].receiver.try_recv().ok())
                    .take(limit)
                    .map(Entry::into_proto),
            );
            num_ready = tasks.len() - num_tasks_before;
        }
        if terminated_job_ids.is_empty() && tasks.is_empty() {
            return None;
        }

        {
            let mut stats = self.inbound_stats();
            stats.num_items += tasks.len() as u64;
            stats.max_batch = stats.max_batch.max(tasks.len());
            stats.num_terminations += terminated_job_ids.len() as u64;
        }
        slot.seq += 1;
        slot.num_ready_sent += num_ready as u64;
        let batch = storage::InboundBatch {
            session_id: SESSION_ID,
            seq: slot.seq,
            terminated_job_ids,
            tasks,
        };
        slot.unacked.push_back(batch.clone());
        Some(batch)
    }
}

#[derive(Default)]
struct InboundSlot {
    owner: u64,
    generation: u64,
    seq: u64,
    num_ready_sent: u64,
    unacked: VecDeque<storage::InboundBatch>,
}

impl InboundSlot {
    fn hand_over(&mut self, owner: u64) {
        *self = Self {
            owner,
            generation: self.generation,
            ..Self::default()
        };
    }

    fn ensure_current(&self, generation: u64) -> Result<(), Status> {
        if self.generation != generation {
            return Err(Status::aborted("a newer consumer has taken over"));
        }
        Ok(())
    }

    fn acknowledge(&mut self, acked_seq: u64) {
        while self
            .unacked
            .front()
            .is_some_and(|batch| batch.seq <= acked_seq)
        {
            self.unacked.pop_front();
        }
    }
}

#[derive(Clone, Default)]
struct InboundStats {
    num_polls: u64,
    num_empty_polls: u64,
    num_streams: u64,
    num_stream_controls: u64,
    num_stream_batches: u64,
    num_resent_batches: u64,
    num_items: u64,
    max_batch: usize,
    num_terminations: u64,
}

struct Delayed<ItemType> {
    item: ItemType,
    due: Instant,
}

impl<ItemType> Delayed<ItemType> {
    fn new(item: ItemType, by: Duration) -> Self {
        Self {
            item,
            due: Instant::now() + by,
        }
    }

    async fn into_item(self) -> ItemType {
        delay(self.due.saturating_duration_since(Instant::now())).await;
        self.item
    }
}

struct Lane {
    sender: Sender<Entry>,
    receiver: Receiver<Entry>,
    stats: Mutex<LaneStats>,
}

impl Lane {
    fn new() -> Self {
        let (sender, receiver) = async_channel::unbounded();
        Self {
            sender,
            receiver,
            stats: Mutex::new(LaneStats::default()),
        }
    }

    fn push(&self, job: &Job, task: TaskKey) {
        self.sender
            .try_send(Entry {
                rg: job.rg,
                job_id: job.id,
                task,
            })
            .expect("the lane is unbounded and never closed");
    }

    fn stats(&self) -> MutexGuard<'_, LaneStats> {
        self.stats.lock().expect("lane stats poisoned")
    }
}

#[derive(Clone, Copy)]
struct Entry {
    rg: u64,
    job_id: u64,
    task: TaskKey,
}

impl Entry {
    const fn into_proto(self) -> storage::ReadyTask {
        storage::ReadyTask {
            resource_group_id: self.rg,
            job_id: self.job_id,
            task_id: Some(self.task.to_proto()),
            is_control: false,
        }
    }
}

#[derive(Clone, Default)]
struct LaneStats {
    num_polls: u64,
    num_empty_polls: u64,
    num_items: u64,
    max_batch: usize,
}

impl LaneStats {
    fn record_poll(&mut self, num_items: usize) {
        self.num_polls += 1;
        self.num_empty_polls += u64::from(num_items == 0);
        self.num_items += num_items as u64;
        self.max_batch = self.max_batch.max(num_items);
    }
}

/// A copy of `spider_storage::inbound_queue::recv_batch`, so that a change to the real one can't
/// silently change what the baseline is measured against.
async fn recv_batch(
    receiver: &Receiver<Entry>,
    max_items: usize,
    wait: Duration,
) -> Result<Vec<Entry>, ()> {
    if max_items == 0 {
        return Ok(Vec::new());
    }

    let deadline = tokio::time::Instant::now() + wait;
    let mut entries = Vec::with_capacity(max_items);
    while entries.len() < max_items {
        if let Ok(result) = tokio::time::timeout_at(deadline, receiver.recv()).await {
            entries.push(result.map_err(|_| ())?);
        } else {
            break;
        }
    }
    Ok(entries)
}

async fn delay(duration: Duration) {
    if !duration.is_zero() {
        tokio::task::spawn_blocking(move || std::thread::sleep(duration))
            .await
            .expect("a sleeping thread must not panic");
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use std::time::Instant;

    use spider_proto_rust::storage;
    use spider_proto_rust::storage::InboundQueueService;
    use spider_proto_rust::storage::InboundQueueServiceClient;
    use spider_proto_rust::storage::SchedulerRegistrationService;
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio::time::sleep;
    use tokio::time::timeout;
    use tonic::Code;
    use tonic::Request;
    use tonic::Status;
    use tonic::Streaming;
    use tonic::codegen::tokio_stream::wrappers::UnboundedReceiverStream;
    use tonic::transport::Channel;

    use super::EMPTY_BATCH;
    use super::InboundRpc;
    use super::MAX_BATCH_ENTRIES;
    use super::MockStorage;
    use super::SESSION_ID;
    use super::TERMINATION_LANE_CAPACITY;
    use super::TaskKey;

    const LONG_WAIT_MS: u64 = 10_000;
    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    async fn registered_storage(rtt: Duration, refused_rpcs: Vec<InboundRpc>) -> MockStorage {
        let storage = MockStorage::new(rtt, refused_rpcs);
        assert_eq!(register(&storage).await, 1);
        storage
    }

    async fn register(storage: &MockStorage) -> u64 {
        storage
            .register_scheduler(Request::new(storage::RegisterSchedulerRequest {
                host: "127.0.0.1".to_owned(),
                port: 1,
            }))
            .await
            .expect("registration should succeed")
            .into_inner()
            .registration
            .expect("the response should carry a registration")
            .scheduler_id
    }

    const fn poll_request(
        acked_seq: u64,
        max_ready: u64,
        wait_ms: u64,
    ) -> storage::PollInboundRequest {
        storage::PollInboundRequest {
            scheduler_id: 1,
            session_id: SESSION_ID,
            acked_seq,
            max_ready,
            wait_ms,
        }
    }

    async fn poll(
        storage: &MockStorage,
        request: storage::PollInboundRequest,
    ) -> Result<storage::InboundBatch, Status> {
        timeout(TEST_TIMEOUT, storage.poll_inbound(Request::new(request)))
            .await
            .expect("the poll should return early")
            .map(tonic::Response::into_inner)
    }

    fn kinds(batch: &storage::InboundBatch) -> Vec<TaskKey> {
        batch
            .tasks
            .iter()
            .filter_map(|task| TaskKey::from_proto(task.task_id))
            .collect()
    }

    async fn connect(storage: &MockStorage) -> InboundQueueServiceClient<Channel> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("binding should succeed");
        let address = listener.local_addr().expect("the listener has an address");
        tokio::spawn(storage.clone().serve(listener));
        InboundQueueServiceClient::connect(format!("http://{address}"))
            .await
            .expect("connecting should succeed")
    }

    async fn open_stream(
        client: &mut InboundQueueServiceClient<Channel>,
        control: storage::InboundControl,
    ) -> (
        mpsc::UnboundedSender<storage::InboundControl>,
        Streaming<storage::InboundBatch>,
    ) {
        let (sender, receiver) = mpsc::unbounded_channel();
        sender.send(control).expect("the receiver is alive");
        let batches = client
            .stream_inbound(UnboundedReceiverStream::new(receiver))
            .await
            .expect("the stream should open")
            .into_inner();
        (sender, batches)
    }

    async fn next_batch(
        batches: &mut Streaming<storage::InboundBatch>,
    ) -> Result<Option<storage::InboundBatch>, Status> {
        timeout(TEST_TIMEOUT, batches.message())
            .await
            .expect("the stream should make progress")
    }

    const fn control(session_id: u64, acked_seq: u64, ready_limit: u64) -> storage::InboundControl {
        storage::InboundControl {
            scheduler_id: 1,
            session_id,
            acked_seq,
            ready_limit,
        }
    }

    #[tokio::test]
    async fn parked_poll_returns_on_the_first_entry_of_each_lane() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let job = storage.create_job(1, None);
        let doomed = storage.create_job(1, None);
        let cleaned = storage.create_job(1, None);
        for (seq, lane, expected) in [
            (0, "ready", vec![TaskKey::Index(0)]),
            (1, "commit", vec![TaskKey::Commit]),
            (2, "cleanup", vec![TaskKey::Cleanup]),
            (3, "termination", Vec::new()),
        ] {
            let request = poll_request(seq, 100, LONG_WAIT_MS);
            let (batch, ()) = tokio::join!(poll(&storage, request), async {
                sleep(Duration::from_millis(20)).await;
                match lane {
                    "ready" => {
                        storage.push_ready(&job, 1);
                    }
                    "commit" => storage.push_commit(&job),
                    "cleanup" => {
                        storage.terminate(&cleaned, true);
                    }
                    _ => {
                        storage.terminate(&doomed, false);
                    }
                }
            });
            let batch = batch.expect("the poll should succeed");
            assert_eq!(batch.seq, seq + 1, "{lane}");
            assert_eq!(kinds(&batch), expected, "{lane}");
            let expected_terminations = if lane == "termination" {
                vec![doomed.id]
            } else {
                Vec::new()
            };
            assert_eq!(batch.terminated_job_ids, expected_terminations, "{lane}");
        }
    }

    #[tokio::test]
    async fn idle_poll_waits_and_unknown_session_returns_at_once() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let started_at = Instant::now();
        let batch = poll(&storage, poll_request(0, 100, 50)).await;
        assert_eq!(batch.expect("the poll should succeed"), EMPTY_BATCH);
        assert!(started_at.elapsed() >= Duration::from_millis(50));

        let job = storage.create_job(1, None);
        storage.push_ready(&job, 1);
        let request = storage::PollInboundRequest {
            session_id: 0,
            ..poll_request(0, 100, LONG_WAIT_MS)
        };
        let batch = poll(&storage, request).await;
        assert_eq!(batch.expect("the poll should succeed"), EMPTY_BATCH);
    }

    #[tokio::test]
    async fn unacked_batch_is_resent_unchanged() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let job = storage.create_job(1, None);
        storage.push_ready(&job, 3);
        let first = poll(&storage, poll_request(0, 2, 0))
            .await
            .expect("the poll should succeed");
        assert_eq!(first.seq, 1);
        assert_eq!(kinds(&first), [TaskKey::Index(0), TaskKey::Index(1)]);
        storage.push_commit(&job);

        let resent = poll(&storage, poll_request(0, 100, 0)).await;
        assert_eq!(resent.expect("the poll should succeed"), first);

        let second = poll(&storage, poll_request(1, 100, 0))
            .await
            .expect("the poll should succeed");
        assert_eq!(second.seq, 2);
        assert_eq!(kinds(&second), [TaskKey::Commit, TaskKey::Index(2)]);

        let third = poll(&storage, poll_request(2, 100, 0)).await;
        assert_eq!(third.expect("the poll should succeed"), EMPTY_BATCH);
    }

    #[tokio::test]
    async fn abandoned_poll_loses_nothing() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let job = storage.create_job(1, None);
        let abandoned = storage.poll_inbound(Request::new(poll_request(0, 100, LONG_WAIT_MS)));
        assert!(timeout(Duration::from_millis(20), abandoned).await.is_err());
        storage.push_ready(&job, 5);
        let batch = poll(&storage, poll_request(0, 100, 0)).await;
        assert_eq!(batch.expect("the poll should succeed").tasks.len(), 5);
    }

    #[tokio::test]
    async fn newer_consumers_replace_older_ones() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let parked = tokio::spawn({
            let storage = storage.clone();
            async move { poll(&storage, poll_request(0, 100, LONG_WAIT_MS)).await }
        });
        sleep(Duration::from_millis(20)).await;
        let batch = poll(&storage, poll_request(0, 100, 0)).await;
        assert_eq!(batch.expect("the poll should succeed"), EMPTY_BATCH);
        let status = parked
            .await
            .expect("the poll should not panic")
            .expect_err("the older poll should be aborted");
        assert_eq!(status.code(), Code::Aborted);

        assert_eq!(register(&storage).await, 2);
        let status = poll(&storage, poll_request(0, 100, 0))
            .await
            .expect_err("the older scheduler should be rejected");
        assert_eq!(status.code(), Code::FailedPrecondition);
    }

    #[tokio::test]
    async fn batches_are_bounded_and_max_ready_limits_only_regular_tasks() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let job = storage.create_job(1, None);
        let doomed = storage.create_job(1, None);
        storage.push_ready(&job, 20_000);
        storage.push_commit(&job);
        storage.terminate(&doomed, false);
        let batch = poll(&storage, poll_request(0, 0, 0))
            .await
            .expect("the poll should succeed");
        assert_eq!(kinds(&batch), [TaskKey::Commit]);
        assert_eq!(batch.terminated_job_ids, [doomed.id]);

        let mut sizes = Vec::new();
        for acked_seq in 1..=3 {
            let batch = poll(&storage, poll_request(acked_seq, 1 << 20, 0)).await;
            sizes.push(batch.expect("the poll should succeed").tasks.len());
        }
        assert_eq!(
            sizes,
            [
                MAX_BATCH_ENTRIES,
                MAX_BATCH_ENTRIES,
                20_000 - 2 * MAX_BATCH_ENTRIES
            ]
        );
    }

    #[tokio::test]
    async fn full_termination_lane_drops_its_oldest_entry() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        for _ in 0..=TERMINATION_LANE_CAPACITY {
            let job = storage.create_job(1, None);
            storage.terminate(&job, false);
        }
        let batch = poll(&storage, poll_request(0, 0, 0))
            .await
            .expect("the poll should succeed");
        assert_eq!(batch.terminated_job_ids.first(), Some(&2));
        assert_eq!(batch.terminated_job_ids.len(), 4096);
    }

    #[tokio::test]
    async fn refused_rpcs_are_unimplemented() {
        let storage = registered_storage(
            Duration::ZERO,
            vec![InboundRpc::PollInbound, InboundRpc::StreamInbound],
        )
        .await;
        let mut client = connect(&storage).await;
        let status = client
            .poll_inbound(poll_request(0, 1, 0))
            .await
            .expect_err("the poll should be refused");
        assert_eq!(status.code(), Code::Unimplemented);
        let (_sender, receiver) = mpsc::unbounded_channel();
        let status = client
            .stream_inbound(UnboundedReceiverStream::new(receiver))
            .await
            .expect_err("the stream should be refused");
        assert_eq!(status.code(), Code::Unimplemented);
        client
            .poll_ready_tasks(storage::PollReadyTasksRequest {
                max_items: 1,
                wait_ms: 0,
            })
            .await
            .expect("the old polls should still be served");
    }

    #[tokio::test]
    async fn stream_respects_credit_and_the_unacked_limit() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let mut client = connect(&storage).await;
        let job = storage.create_job(1, None);
        storage.push_ready(&job, 50_000);
        let (sender, mut batches) = open_stream(&mut client, control(0, 0, 0)).await;
        assert_eq!(
            next_batch(&mut batches).await.expect("no error"),
            Some(EMPTY_BATCH)
        );

        sender
            .send(control(SESSION_ID, 0, 10))
            .expect("the stream is open");
        let batch = next_batch(&mut batches)
            .await
            .expect("no error")
            .expect("a batch");
        assert_eq!((batch.seq, batch.tasks.len()), (1, 10));
        storage.push_commit(&job);
        let batch = next_batch(&mut batches)
            .await
            .expect("no error")
            .expect("a batch");
        assert_eq!(kinds(&batch), [TaskKey::Commit]);

        sender
            .send(control(SESSION_ID, 0, 1 << 20))
            .expect("the stream is open");
        for seq in [3, 4] {
            let batch = next_batch(&mut batches)
                .await
                .expect("no error")
                .expect("a batch");
            assert_eq!((batch.seq, batch.tasks.len()), (seq, MAX_BATCH_ENTRIES));
        }
        assert!(
            timeout(Duration::from_millis(50), batches.message())
                .await
                .is_err()
        );
        sender
            .send(control(SESSION_ID, 1, 1 << 20))
            .expect("the stream is open");
        let batch = next_batch(&mut batches)
            .await
            .expect("no error")
            .expect("a batch");
        assert_eq!(batch.seq, 5);
    }

    #[tokio::test]
    async fn broken_stream_resumes_with_the_unacked_batches() {
        let storage = registered_storage(Duration::ZERO, Vec::new()).await;
        let job = storage.create_job(1, None);
        let mut client = connect(&storage).await;
        let (sender, mut batches) = open_stream(&mut client, control(SESSION_ID, 0, 1 << 20)).await;
        let mut received = Vec::new();
        for _ in 0..3 {
            storage.push_ready(&job, 1);
            let batch = next_batch(&mut batches).await.expect("no error");
            received.push(batch.expect("a batch"));
        }
        drop((sender, batches, client));

        let mut client = connect(&storage).await;
        let (_sender, mut batches) =
            open_stream(&mut client, control(SESSION_ID, 1, 1 << 20)).await;
        for expected in &received[1..] {
            let batch = next_batch(&mut batches).await.expect("no error");
            assert_eq!(batch.as_ref(), Some(expected));
        }

        let batch = poll(&storage, poll_request(2, 0, 0)).await;
        assert_eq!(batch.expect("the poll should succeed"), received[2]);
        let status = loop {
            match next_batch(&mut batches).await {
                Ok(Some(_)) => {}
                Ok(None) => panic!("the replaced stream should end with a status"),
                Err(status) => break status,
            }
        };
        assert_eq!(status.code(), Code::Aborted);
    }

    #[tokio::test]
    async fn round_trip_is_simulated_without_serializing_the_stream() {
        const RTT: Duration = Duration::from_millis(40);

        let storage = registered_storage(RTT, Vec::new()).await;
        let job = storage.create_job(1, None);
        storage.push_ready(&job, 1);
        let started_at = Instant::now();
        let batch = poll(&storage, poll_request(0, 0, 0)).await;
        assert_eq!(batch.expect("the poll should succeed"), EMPTY_BATCH);
        assert!((RTT..RTT * 3 / 2).contains(&started_at.elapsed()));

        let mut client = connect(&storage).await;
        let (_sender, mut batches) =
            open_stream(&mut client, control(SESSION_ID, 0, 1 << 20)).await;
        next_batch(&mut batches).await.expect("no error");
        let started_at = Instant::now();
        for _ in 0..3 {
            storage.push_ready(&job, 1);
            sleep(Duration::from_millis(5)).await;
        }
        for _ in 0..3 {
            next_batch(&mut batches).await.expect("no error");
        }
        assert!((RTT / 2..RTT).contains(&started_at.elapsed()));
    }
}
