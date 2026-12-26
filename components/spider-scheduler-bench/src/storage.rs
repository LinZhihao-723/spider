//! The mock storage service: the ready lanes, the job ledger, and the transports that serve them.

use std::collections::HashMap;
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
use serde_json::Value;
use serde_json::json;
use spider_proto_rust::common;
use spider_proto_rust::storage;
use spider_proto_rust::storage::InboundQueueService;
use spider_proto_rust::storage::InboundQueueServiceServer;
use spider_proto_rust::storage::SchedulerRegistrationService;
use spider_proto_rust::storage::SchedulerRegistrationServiceServer;
use tokio::net::TcpListener;
use tokio::sync::mpsc::UnboundedSender;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::Streaming;
use tonic::codegen::BoxStream;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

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

/// Everything a scheduler can learn from storage, independent of the transport that carries it.
#[derive(Clone)]
pub struct MockStorage {
    inner: Arc<Inner>,
}

impl MockStorage {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                lanes: [Lane::new(), Lane::new(), Lane::new()],
                jobs: RwLock::new(Vec::new()),
                terminations: Mutex::new(Vec::new()),
                registrations: Mutex::new(0),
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
        ready_at
    }

    pub fn push_commit(&self, job: &Job) {
        job.has_commit.store(true, Ordering::Release);
        job.num_ready.fetch_add(1, Ordering::AcqRel);
        self.inner.lanes[LANE_COMMIT].push(job, TaskKey::Commit);
    }

    pub fn push_cleanup(&self, job: &Job) {
        job.has_cleanup.store(true, Ordering::Release);
        job.num_ready.fetch_add(1, Ordering::AcqRel);
        self.inner.lanes[LANE_CLEANUP].push(job, TaskKey::Cleanup);
    }

    /// Terminates `job`. As in the real storage service, entries already in a lane stay there and
    /// no existing transport reports the termination.
    pub fn terminate(&self, job: &Job) -> Instant {
        *job.terminated_at.get_or_init(|| {
            self.inner
                .terminations
                .lock()
                .expect("termination log poisoned")
                .push(job.id);
            Instant::now()
        })
    }

    /// # Returns
    ///
    /// The cumulative transport counters.
    pub fn stats(&self) -> StorageStats {
        StorageStats {
            lanes: std::array::from_fn(|lane| self.inner.lanes[lane].stats().clone()),
            num_terminations: self
                .inner
                .terminations
                .lock()
                .expect("termination log poisoned")
                .len(),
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
        Ok(Response::new(storage::PollReadyTasksResponse {
            tasks: Some(storage::ReadyTasks {
                session_id: SESSION_ID,
                tasks: entries
                    .into_iter()
                    .map(|entry| storage::ReadyTask {
                        resource_group_id: entry.rg,
                        job_id: entry.job_id,
                        task_id: Some(entry.task.to_proto()),
                    })
                    .collect(),
            }),
        }))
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
        _request: Request<storage::PollInboundRequest>,
    ) -> Result<Response<storage::InboundBatch>, Status> {
        Err(Status::unimplemented("`PollInbound` is not implemented"))
    }

    async fn stream_inbound(
        &self,
        _request: Request<Streaming<storage::InboundControl>>,
    ) -> Result<Response<Self::StreamInboundStream>, Status> {
        Err(Status::unimplemented("`StreamInbound` is not implemented"))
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
    num_terminations: usize,
}

impl StorageStats {
    pub fn num_polls(&self) -> u64 {
        self.lanes.iter().map(|lane| lane.num_polls).sum()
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
        json!({"lanes": lanes, "terminations": self.num_terminations})
    }
}

const SESSION_ID: u64 = 1;
const LANE_READY: usize = 0;
const LANE_COMMIT: usize = 1;
const LANE_CLEANUP: usize = 2;

struct Inner {
    lanes: [Lane; 3],
    jobs: RwLock<Vec<Arc<Job>>>,
    terminations: Mutex<Vec<u64>>,
    registrations: Mutex<u64>,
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
