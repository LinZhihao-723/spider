//! The mock execution managers.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use rand::Rng;
use spider_proto_rust::scheduler;
use spider_proto_rust::scheduler::SchedulerServiceClient;
use spider_proto_rust::scheduler::next_task_response;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::storage::MockStorage;
use crate::storage::TaskKey;

/// One assignment as its execution manager saw it.
#[derive(Clone, Copy)]
pub struct Dispatch {
    pub rg: u64,
    pub job_id: u64,
    pub task: TaskKey,
    pub requested_at: Instant,
    pub received_at: Instant,
    pub finished_at: Instant,
}

/// Everything one execution manager did during a run.
pub struct EmLog {
    pub pinned_rg: Option<u64>,
    pub started_at: Instant,
    pub stopped_at: Instant,
    pub dispatches: Vec<Dispatch>,
    pub num_empty_responses: u64,
    pub rpc_errors: Vec<String>,
}

#[derive(Clone, Copy)]
pub struct Call {
    pub requested_at: Instant,
    pub received_at: Instant,
    pub is_served: bool,
}

pub struct ManualEm {
    pub pinned_rg: Option<u64>,
    id: u64,
    client: Client,
    storage: MockStorage,
    log: Mutex<EmLog>,
    finished: Mutex<Vec<scheduler::TaskAssignmentRecord>>,
    heartbeats: OnceLock<JoinHandle<()>>,
}

impl ManualEm {
    pub fn start_heartbeats(&self) {
        self.heartbeats
            .get_or_init(|| tokio::spawn(send_heartbeats(self.id, self.client.clone())));
    }

    pub async fn call(&self, wait: Duration) -> Call {
        let prev_assignments =
            std::mem::take(&mut *self.finished.lock().expect("finished tasks poisoned"));
        let request = scheduler::NextTaskRequest {
            execution_manager_id: self.id,
            prev_assignments,
            wait_time_ms: u64::try_from(wait.as_millis()).unwrap_or(u64::MAX),
            resource_group_id: self.pinned_rg,
            is_ahead: false,
            is_control_only: false,
            num_requests: 0,
            open_requests: Vec::new(),
            num_executors: None,
        };
        let mut client = self.client.clone();
        let requested_at = Instant::now();
        let response = client.next_task(request).await;
        let received_at = Instant::now();
        let mut log = self.log.lock().expect("EM log poisoned");
        let is_served = match response.map(|response| response.into_inner().result) {
            Ok(Some(next_task_response::Result::Assignment(assignment))) => {
                if let Some(job) = self.storage.job(assignment.job_id) {
                    job.num_dispatched.fetch_add(1, Ordering::AcqRel);
                }
                log.dispatches.push(Dispatch {
                    rg: assignment.resource_group_id,
                    job_id: assignment.job_id,
                    task: TaskKey::from_proto(assignment.task_id)
                        .expect("assignment must carry a task ID"),
                    requested_at,
                    received_at,
                    finished_at: received_at,
                });
                self.finished.lock().expect("finished tasks poisoned").push(
                    scheduler::TaskAssignmentRecord {
                        id: assignment.id,
                        from: assignment.scheduler_id,
                    },
                );
                true
            }
            Ok(_) => {
                log.num_empty_responses += 1;
                false
            }
            Err(status) => {
                log.rpc_errors.push(format!("NextTask: {status:?}"));
                false
            }
        };
        drop(log);
        Call {
            requested_at,
            received_at,
            is_served,
        }
    }

    async fn shut_down(&self) {
        if let Some(heartbeats) = self.heartbeats.get() {
            heartbeats.abort();
        }
        let prev_assignments =
            std::mem::take(&mut *self.finished.lock().expect("finished tasks poisoned"));
        let farewell = self
            .client
            .clone()
            .shutdown(scheduler::ShutdownRequest {
                execution_manager_id: self.id,
                prev_assignments,
            })
            .await;
        let mut log = self.log.lock().expect("EM log poisoned");
        log.stopped_at = Instant::now();
        if let Err(status) = farewell {
            log.rpc_errors.push(format!("Shutdown: {status:?}"));
        }
        drop(log);
    }
}

/// A resizable fleet of execution managers, each on its own connection.
pub struct Fleet {
    storage: MockStorage,
    task_micros: Arc<AtomicU64>,
    is_first_task_shortened: bool,
    idle_clients: Vec<Client>,
    next_em_id: u64,
    running: Vec<RunningEm>,
    stopping: Vec<JoinHandle<EmLog>>,
    dismissed_logs: Vec<EmLog>,
}

impl Fleet {
    /// Connects `capacity` clients up front so that scaling up measures the scheduler rather than
    /// the TCP handshakes.
    pub async fn connect(
        storage: MockStorage,
        scheduler_port: u16,
        capacity: usize,
        task_duration: Duration,
    ) -> anyhow::Result<Self> {
        let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{scheduler_port}"))?;
        let mut idle_clients = Vec::with_capacity(capacity);
        while idle_clients.len() < capacity {
            let mut connecting = JoinSet::new();
            for _ in idle_clients.len()..capacity.min(idle_clients.len() + CONNECT_BATCH) {
                let endpoint = endpoint.clone();
                connecting.spawn(async move { endpoint.connect().await });
            }
            while let Some(channel) = connecting.join_next().await {
                idle_clients.push(SchedulerServiceClient::new(channel??));
            }
            tokio::time::sleep(CONNECT_BATCH_INTERVAL).await;
        }
        Ok(Self {
            storage,
            task_micros: Arc::new(AtomicU64::new(u64::try_from(task_duration.as_micros())?)),
            is_first_task_shortened: false,
            idle_clients,
            next_em_id: 1,
            running: Vec::new(),
            stopping: Vec::new(),
            dismissed_logs: Vec::new(),
        })
    }

    pub fn set_task_duration_zero(&self) {
        self.task_micros.store(0, Ordering::Relaxed);
    }

    /// Makes execution managers started from now on finish their first task at a random time, so
    /// that they do not all work in lockstep.
    pub const fn shorten_first_tasks(&mut self) {
        self.is_first_task_shortened = true;
    }

    pub const fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn serves(&self, rg: u64) -> bool {
        self.running
            .iter()
            .any(|em| em.pinned_rg.is_none_or(|pinned_rg| pinned_rg == rg))
    }

    pub fn start(&mut self, count: usize, pinned_rg: Option<u64>) {
        for _ in 0..count {
            let client = self
                .idle_clients
                .pop()
                .expect("the fleet must not outgrow its capacity");
            let em = ExecutionManager {
                id: self.next_em_id,
                pinned_rg,
                client: client.clone(),
                storage: self.storage.clone(),
                task_micros: self.task_micros.clone(),
                is_first_task_shortened: self.is_first_task_shortened,
                stop: Arc::new(AtomicBool::new(false)),
            };
            self.next_em_id += 1;
            self.running.push(RunningEm {
                pinned_rg,
                stop: em.stop.clone(),
                client,
                handle: tokio::spawn(em.run()),
            });
        }
    }

    /// Asks `count` execution managers to leave once their current request and task are done.
    pub fn stop(&mut self, count: usize) {
        for em in self.running.split_off(self.running.len() - count) {
            em.stop.store(true, Ordering::Relaxed);
            self.idle_clients.push(em.client);
            self.stopping.push(em.handle);
        }
    }

    pub fn enlist_manual(&mut self, count: usize, pinned_rg: Option<u64>) -> Vec<Arc<ManualEm>> {
        (0..count)
            .map(|_| {
                let id = self.next_em_id;
                self.next_em_id += 1;
                Arc::new(ManualEm {
                    pinned_rg,
                    id,
                    client: self
                        .idle_clients
                        .pop()
                        .expect("the fleet must not outgrow its capacity"),
                    storage: self.storage.clone(),
                    log: Mutex::new(EmLog {
                        pinned_rg,
                        started_at: Instant::now(),
                        stopped_at: Instant::now(),
                        dispatches: Vec::new(),
                        num_empty_responses: 0,
                        rpc_errors: Vec::new(),
                    }),
                    finished: Mutex::new(Vec::new()),
                    heartbeats: OnceLock::new(),
                })
            })
            .collect()
    }

    pub async fn dismiss_manual(&mut self, ems: Vec<Arc<ManualEm>>) -> anyhow::Result<()> {
        let mut leaving = JoinSet::new();
        for em in ems {
            leaving.spawn(async move {
                em.shut_down().await;
                em
            });
        }
        while let Some(em) = leaving.join_next().await {
            let em = Arc::into_inner(em?).context("the execution manager is still in use")?;
            self.idle_clients.push(em.client);
            self.dismissed_logs
                .push(em.log.into_inner().expect("EM log poisoned"));
        }
        Ok(())
    }

    pub async fn finish(mut self) -> anyhow::Result<Vec<EmLog>> {
        self.stop(self.running.len());
        let mut logs = self.dismissed_logs;
        for handle in self.stopping {
            logs.push(handle.await?);
        }
        Ok(logs)
    }
}

type Client = SchedulerServiceClient<Channel>;

/// The connects are paced because overflowing the scheduler's listen backlog of 128 makes the
/// kernel reset connections.
const CONNECT_BATCH: usize = 64;
const CONNECT_BATCH_INTERVAL: Duration = Duration::from_millis(25);

const POLL_WAIT_MS: u64 = 1000;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);

struct RunningEm {
    pinned_rg: Option<u64>,
    stop: Arc<AtomicBool>,
    client: Client,
    handle: JoinHandle<EmLog>,
}

struct ExecutionManager {
    id: u64,
    pinned_rg: Option<u64>,
    client: Client,
    storage: MockStorage,
    task_micros: Arc<AtomicU64>,
    is_first_task_shortened: bool,
    stop: Arc<AtomicBool>,
}

impl ExecutionManager {
    async fn run(mut self) -> EmLog {
        let heartbeat = tokio::spawn(send_heartbeats(self.id, self.client.clone()));
        let mut log = EmLog {
            pinned_rg: self.pinned_rg,
            started_at: Instant::now(),
            stopped_at: Instant::now(),
            dispatches: Vec::new(),
            num_empty_responses: 0,
            rpc_errors: Vec::new(),
        };
        let mut prev_assignment = None;
        while !self.stop.load(Ordering::Relaxed) {
            let requested_at = Instant::now();
            let response = self
                .client
                .next_task(scheduler::NextTaskRequest {
                    execution_manager_id: self.id,
                    prev_assignments: prev_assignment.take().into_iter().collect(),
                    wait_time_ms: POLL_WAIT_MS,
                    resource_group_id: self.pinned_rg,
                    is_ahead: false,
                    is_control_only: false,
                    num_requests: 0,
                    open_requests: Vec::new(),
                    num_executors: None,
                })
                .await;
            let received_at = Instant::now();
            let assignment = match response.map(|response| response.into_inner().result) {
                Ok(Some(next_task_response::Result::Assignment(assignment))) => assignment,
                Ok(_) => {
                    log.num_empty_responses += 1;
                    continue;
                }
                Err(status) => {
                    log.rpc_errors.push(format!("NextTask: {status:?}"));
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    continue;
                }
            };
            let task =
                TaskKey::from_proto(assignment.task_id).expect("assignment must carry a task ID");
            let job = self.storage.job(assignment.job_id);
            if let Some(job) = &job {
                job.num_dispatched.fetch_add(1, Ordering::AcqRel);
            }
            let mut task_micros = self.task_micros.load(Ordering::Relaxed);
            if std::mem::take(&mut self.is_first_task_shortened) {
                task_micros = rand::rng().random_range(0..=task_micros);
            }
            if task_micros != 0 {
                tokio::time::sleep(Duration::from_micros(task_micros)).await;
            }
            log.dispatches.push(Dispatch {
                rg: assignment.resource_group_id,
                job_id: assignment.job_id,
                task,
                requested_at,
                received_at,
                finished_at: Instant::now(),
            });
            if let (Some(job), TaskKey::Cleanup) = (&job, task) {
                self.storage.push_termination(job);
            }
            if let Some(sender) = job.as_ref().and_then(|job| job.finished_sender.as_ref()) {
                let _ = sender.send(());
            }
            prev_assignment = Some(scheduler::TaskAssignmentRecord {
                id: assignment.id,
                from: assignment.scheduler_id,
            });
        }
        log.stopped_at = Instant::now();
        heartbeat.abort();
        let farewell = self
            .client
            .shutdown(scheduler::ShutdownRequest {
                execution_manager_id: self.id,
                prev_assignments: prev_assignment.into_iter().collect(),
            })
            .await;
        if let Err(status) = farewell {
            log.rpc_errors.push(format!("Shutdown: {status:?}"));
        }
        log
    }
}

async fn send_heartbeats(execution_manager_id: u64, mut client: Client) {
    let mut interval = tokio::time::interval(HEARTBEAT_INTERVAL);
    loop {
        interval.tick().await;
        let _ = client
            .heartbeat(scheduler::HeartbeatRequest {
                execution_manager_id,
                num_executors: None,
                prev_assignments: Vec::new(),
                is_control_only: false,
                num_requests: 0,
                open_requests: Vec::new(),
            })
            .await;
    }
}
