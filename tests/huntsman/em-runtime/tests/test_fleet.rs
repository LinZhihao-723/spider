//! Integration tests for a real scheduler and several execution managers, each of which runs
//! several executors.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::time::Duration;

use async_trait::async_trait;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use spider_core::job::JobState;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::TaskClass;
use spider_core::task::TaskIndex;
use spider_core::task::TdlContext;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::TaskInput;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::scheduler::RequestProgress;
use spider_execution_manager::client::StorageClient;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::client::TaskHold;
use spider_execution_manager::client::grpc::GrpcSchedulerClient;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_execution_manager::runtime::RuntimeError;
use spider_proto_rust::scheduler::SchedulerServiceServer;
use spider_scheduler::InboundBatch;
use spider_scheduler::InboundEntry;
use spider_scheduler::SchedulerServiceState;
use spider_scheduler::SchedulerStorageClient;
use spider_scheduler::StorageClientError;
use spider_scheduler::grpc::GrpcSchedulerService;
use spider_utils::config::Host;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::MockLiveness;
use test_utils::PACKAGE_NAME;
use test_utils::SignalDir;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

const SESSION_ID: SessionId = 5;
const RG_A: ResourceGroupId = ResourceGroupId::from(1);
const RG_B: ResourceGroupId = ResourceGroupId::from(2);
const REGULAR_JOB: JobId = JobId::from(1);

const NUM_MANAGERS: usize = 4;
const NUM_EXECUTORS: usize = 4;
const NUM_ALL: usize = NUM_MANAGERS * NUM_EXECUTORS;

const MAX_WAIT: Duration = Duration::from_millis(50);

/// After this time, an execution manager fetches and holds nothing for its running tasks any more.
const SETTLE_TIME: Duration = Duration::from_millis(130);

const TIMEOUT: Duration = Duration::from_secs(20);

type TaskKey = (JobId, TaskIndex);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Ready,
    Started(ExecutionManagerId),
    Ended(ExecutionManagerId),
}

struct Event {
    at: Instant,
    task: TaskKey,
    step: Step,
}

/// What a task runs.
struct Call {
    task_func: &'static str,
    serialized_inputs: Vec<u8>,
}

impl Call {
    fn new(task_func: &'static str, inputs: Vec<TaskInput>) -> Self {
        let mut serializer = TaskInputsSerializer::new();
        for input in inputs {
            serializer
                .append(input)
                .expect("input serialization should succeed");
        }
        Self {
            task_func,
            serialized_inputs: serializer.release(),
        }
    }

    fn execution_context(&self) -> ExecutionContext {
        ExecutionContext {
            task_instance_id: 1,
            tdl_context: TdlContext {
                package: PACKAGE_NAME.to_owned(),
                task_func: self.task_func.to_owned(),
            },
            timeout_policy: TimeoutPolicy {
                soft_timeout_ms: 60_000,
                hard_timeout_ms: 60_000,
            },
            serialized_task_io: self.serialized_inputs.clone(),
            num_aggregators: 0,
        }
    }
}

/// Storage as the scheduler and the execution managers see it. A task that is given back is ready
/// again at once.
#[derive(Clone, Default)]
struct FleetStorage {
    inner: Arc<FleetStorageInner>,
}

#[derive(Default)]
struct FleetStorageInner {
    state: Mutex<FleetStorageState>,
    ready: Notify,
}

#[derive(Default)]
struct FleetStorageState {
    tasks: HashMap<TaskKey, (InboundEntry, Call)>,
    pending: VecDeque<InboundEntry>,
    seq: u64,
    acked_seq: u64,
    events: Vec<Event>,
}

impl FleetStorageState {
    fn record(&mut self, task: TaskKey, step: Step) {
        self.events.push(Event {
            at: Instant::now(),
            task,
            step,
        });
    }
}

impl FleetStorage {
    fn lock(&self) -> MutexGuard<'_, FleetStorageState> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn publish(
        &self,
        rg_id: ResourceGroupId,
        class: TaskClass,
        tasks: impl IntoIterator<Item = (TaskKey, Call)>,
    ) {
        let mut state = self.lock();
        for (key, call) in tasks {
            let entry = InboundEntry {
                resource_group_id: rg_id,
                job_id: key.0,
                task_id: TaskId::Index(key.1),
                class,
            };
            state.tasks.insert(key, (entry, call));
            state.pending.push_back(entry);
            state.record(key, Step::Ready);
        }
        drop(state);
        self.inner.ready.notify_one();
    }

    /// Waits until the scheduler has taken over everything that is ready.
    async fn wait_until_scheduled(&self) {
        wait_until("the scheduler has all tasks", || {
            let state = self.lock();
            state.pending.is_empty() && state.acked_seq == state.seq
        })
        .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    fn started(&self) -> Vec<(TaskKey, ExecutionManagerId)> {
        self.lock()
            .events
            .iter()
            .filter_map(|event| match event.step {
                Step::Started(em_id) => Some((event.task, em_id)),
                _ => None,
            })
            .collect()
    }

    fn num_ended(&self) -> usize {
        self.lock()
            .events
            .iter()
            .filter(|event| matches!(event.step, Step::Ended(_)))
            .count()
    }

    fn running(&self) -> Vec<(TaskKey, ExecutionManagerId)> {
        let ended: HashSet<_> = self
            .lock()
            .events
            .iter()
            .filter(|event| matches!(event.step, Step::Ended(_)))
            .map(|event| event.task)
            .collect();
        self.started()
            .into_iter()
            .filter(|(task, _)| !ended.contains(task))
            .collect()
    }

    /// # Returns
    ///
    /// The longest time for which a task was ready while fewer than `num_executors` tasks were
    /// running.
    fn longest_wait_beside_an_idle_executor(&self, num_executors: usize) -> Duration {
        let mut num_waiting: usize = 0;
        let mut num_running: usize = 0;
        let mut since = None;
        let mut longest = Duration::ZERO;
        for event in &self.lock().events {
            match event.step {
                Step::Ready => num_waiting += 1,
                Step::Started(_) => {
                    num_waiting -= 1;
                    num_running += 1;
                }
                Step::Ended(_) => num_running -= 1,
            }
            if let Some(since) = since {
                longest = longest.max(event.at - since);
            }
            if num_waiting == 0 || num_running >= num_executors {
                since = None;
            } else if since.is_none() {
                since = Some(event.at);
            }
        }
        longest
    }
}

#[async_trait]
impl SchedulerStorageClient for FleetStorage {
    async fn register(&self, _host: Host, _port: u16) -> Result<SchedulerId, StorageClientError> {
        Ok(SchedulerId::from(1))
    }

    async fn poll_ready(
        &self,
        _max_items: usize,
        _wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        Err(StorageClientError::Unsupported)
    }

    async fn poll_commit_ready(
        &self,
        _max_items: usize,
        _wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        Err(StorageClientError::Unsupported)
    }

    async fn poll_cleanup_ready(
        &self,
        _max_items: usize,
        _wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        Err(StorageClientError::Unsupported)
    }

    async fn poll_inbound(
        &self,
        _session_id: SessionId,
        acked_seq: u64,
        _max_ready: usize,
        wait: Duration,
    ) -> Result<InboundBatch, StorageClientError> {
        let deadline = Instant::now() + wait;
        loop {
            {
                let mut state = self.lock();
                state.acked_seq = acked_seq;
                if !state.pending.is_empty() {
                    state.seq += 1;
                    return Ok(InboundBatch {
                        session_id: SESSION_ID,
                        seq: state.seq,
                        terminated_job_ids: Vec::new(),
                        entries: state.pending.drain(..).collect(),
                    });
                }
            }
            if tokio::time::timeout_at(deadline, self.inner.ready.notified())
                .await
                .is_err()
            {
                return Ok(InboundBatch {
                    session_id: SESSION_ID,
                    ..InboundBatch::default()
                });
            }
        }
    }

    async fn job_state(&self, _job_id: JobId) -> Result<JobState, StorageClientError> {
        Ok(JobState::Running)
    }
}

#[async_trait]
impl StorageClient for FleetStorage {
    async fn register_task_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
        em_id: ExecutionManagerId,
        _session_id: SessionId,
    ) -> Result<ExecutionContext, StorageResponseError> {
        let key = (job_id, index_of(task_id));
        let mut state = self.lock();
        state.record(key, Step::Started(em_id));
        Ok(state.tasks[&key].1.execution_context())
    }

    async fn hold_task_instance(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        em_id: ExecutionManagerId,
        _session_id: SessionId,
        max_wait: Duration,
    ) -> Result<(ExecutionContext, TaskHold), StorageResponseError> {
        let key = (job_id, task_index);
        let (entry, execution_context) = {
            let state = self.lock();
            let (entry, call) = &state.tasks[&key];
            (*entry, call.execution_context())
        };
        let (hold, revoker, start) = TaskHold::create(Instant::now() + max_wait);
        let storage = self.clone();
        tokio::spawn(async move {
            let has_started = start.await.is_ok();
            drop(revoker);
            let mut state = storage.lock();
            if has_started {
                state.record(key, Step::Started(em_id));
                return;
            }
            state.pending.push_back(entry);
            drop(state);
            storage.inner.ready.notify_one();
        });
        Ok((execution_context, hold))
    }

    async fn report_task_success(
        &self,
        job_id: JobId,
        task_id: TaskId,
        _task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        _session_id: SessionId,
        _outcome: TaskSuccessOutcome,
    ) -> Result<(), StorageResponseError> {
        self.lock()
            .record((job_id, index_of(task_id)), Step::Ended(em_id));
        Ok(())
    }

    async fn report_task_failure(
        &self,
        job_id: JobId,
        task_id: TaskId,
        _task_instance_id: TaskInstanceId,
        _em_id: ExecutionManagerId,
        _session_id: SessionId,
        error_message: String,
    ) -> Result<(), StorageResponseError> {
        panic!("task {task_id:?} of job {job_id} failed: {error_message}");
    }
}

struct Manager {
    em_id: ExecutionManagerId,
    shutdown_handle: ShutdownHandle,
    join_handle: JoinHandle<Result<(), RuntimeError>>,
}

struct Fleet {
    storage: FleetStorage,
    scheduler: spider_scheduler::Runtime,
    service: SchedulerServiceState,
    endpoint: Endpoint,
    managers: Vec<Manager>,
    signals: SignalDir,
    next_job: u64,
}

impl Fleet {
    /// Starts a scheduler and [`NUM_MANAGERS`] execution managers with [`NUM_EXECUTORS`] executors
    /// each, all of which wait for a task when this returns.
    async fn start(next_task_max_wait: Duration) -> anyhow::Result<Self> {
        let mut fleet = Self::start_scheduler().await?;
        for _ in 0..NUM_MANAGERS {
            fleet
                .add_manager(NUM_EXECUTORS, next_task_max_wait, false)
                .await?;
        }
        tokio::time::sleep(SETTLE_TIME).await;
        Ok(fleet)
    }

    async fn start_scheduler() -> anyhow::Result<Self> {
        let storage = FleetStorage::default();
        let config = serde_json::from_value(serde_json::json!({
            "scheduler": {
                "policy": "adaptive_round_robin",
                "config": {"active_job_list_capacity": 1024, "storage_poll_timeout_ms": 1000},
            },
            "advertised_endpoint": {"host": "127.0.0.1", "port": 1},
        }))?;
        let (scheduler, service, cancellation_token) =
            spider_scheduler::create_runtime(config, storage.clone()).await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        tokio::spawn(
            Server::builder()
                .add_service(SchedulerServiceServer::new(GrpcSchedulerService::new(
                    service.clone(),
                    cancellation_token,
                )))
                .serve_with_incoming(TcpIncoming::from(listener).with_nodelay(Some(true))),
        );
        Ok(Self {
            storage,
            scheduler,
            service,
            endpoint,
            managers: Vec::new(),
            signals: SignalDir::new(),
            next_job: 1_000,
        })
    }

    async fn add_manager(
        &mut self,
        num_executors: usize,
        next_task_max_wait: Duration,
        is_control_only: bool,
    ) -> anyhow::Result<ExecutionManagerId> {
        let num_executors = NonZeroUsize::new(num_executors).expect("no executor");
        let client =
            GrpcSchedulerClient::connect(self.endpoint.clone(), num_executors, is_control_only)
                .await?;
        let (runtime, shutdown_handle) = Runtime::create(
            client,
            self.storage.clone(),
            Arc::new(MockLiveness::with_initial_session(SESSION_ID)),
            RuntimeConfig {
                heartbeat_interval: Duration::from_secs(1),
                scheduler_heartbeat_interval: Duration::from_secs(1),
                scheduler_poll_wait_ms: 1_000,
                next_task_max_wait,
                num_executors,
                executor_binary_path: task_executor_bin(),
                package_dir: tdl_package_dir(),
                max_log_line_bytes: NonZeroUsize::MIN.saturating_add(64 * 1024),
                inherited_env: Vec::new(),
                resource_group_credentials: None,
            },
        )
        .await?;
        let em_id = runtime.get_em_id();
        self.managers.push(Manager {
            em_id,
            shutdown_handle,
            join_handle: tokio::spawn(runtime.run()),
        });
        Ok(em_id)
    }

    /// Publishes tasks that each run until [`Self::release`] is called for them.
    fn publish_blocking(
        &self,
        rg_id: ResourceGroupId,
        job_id: JobId,
        class: TaskClass,
        task_indices: std::ops::Range<TaskIndex>,
    ) {
        let tasks = task_indices.map(|index| {
            let key = (job_id, index);
            let inputs = self.signals.task_inputs(
                &format!("start-{job_id}-{index}"),
                &[&format!("end-{job_id}-{index}")],
            );
            (key, Call::new("signal_and_wait", inputs))
        });
        self.storage.publish(rg_id, class, tasks);
    }

    fn publish_control(&mut self, rg_id: ResourceGroupId) -> TaskKey {
        let job_id = self.new_job();
        self.publish_blocking(rg_id, job_id, TaskClass::Control, 0..1);
        (job_id, 0)
    }

    fn new_job(&mut self) -> JobId {
        self.next_job += 1;
        JobId::from(self.next_job)
    }

    fn release(&self, (job_id, index): TaskKey) {
        self.signals.raise(&format!("end-{job_id}-{index}"));
    }

    fn running_at(&self, em_id: ExecutionManagerId) -> Vec<TaskKey> {
        self.storage
            .running()
            .into_iter()
            .filter(|(_, other)| *other == em_id)
            .map(|(task, _)| task)
            .collect()
    }

    async fn wait_for_starts(&self, what: &str, num_starts: usize) {
        wait_until(what, || self.storage.started().len() >= num_starts).await;
    }

    /// Ends `task`, and waits for the next start.
    ///
    /// # Returns
    ///
    /// The task that started, and its execution manager.
    async fn next_start_after(&self, task: TaskKey) -> (TaskKey, ExecutionManagerId) {
        let num_starts = self.storage.started().len();
        self.release(task);
        self.wait_for_starts("a task starts at the free executor", num_starts + 1)
            .await;
        let started = self.storage.started();
        assert_eq!(started.len(), num_starts + 1, "only one executor is free");
        started[num_starts]
    }

    async fn stop(self) -> anyhow::Result<()> {
        for manager in &self.managers {
            manager.shutdown_handle.shut_down_gracefully();
        }
        wait_until("the managers end", || {
            for (task, _) in self.storage.running() {
                self.release(task);
            }
            self.managers
                .iter()
                .all(|manager| manager.join_handle.is_finished())
        })
        .await;
        for manager in self.managers {
            manager.join_handle.await??;
            assert!(!manager.shutdown_handle.is_fatal());
        }
        self.scheduler.stop().await?;
        let started = self.storage.started();
        let tasks: HashSet<_> = started.iter().map(|(task, _)| *task).collect();
        assert_eq!(tasks.len(), started.len(), "every task starts once");
        Ok(())
    }
}

const fn index_of(task_id: TaskId) -> TaskIndex {
    match task_id {
        TaskId::Index(index) => index,
        _ => panic!("the tests have only regular tasks"),
    }
}

fn sleep_for(millis: i64) -> Call {
    Call::new("sleep_for", single_input(&millis))
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !condition() {
        assert!(Instant::now() < deadline, "timeout before {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// All executors are busy and many regular tasks wait. Whichever executor becomes free first takes
/// the control task, and the next one a regular task again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_control_task_goes_to_the_next_free_executor_of_any_manager() -> anyhow::Result<()> {
    for next_task_max_wait in [MAX_WAIT, Duration::ZERO] {
        let mut fleet = Fleet::start(next_task_max_wait).await?;
        fleet.publish_blocking(RG_A, REGULAR_JOB, TaskClass::Regular, 0..200);
        fleet
            .wait_for_starts("all executors are busy", NUM_ALL)
            .await;
        for round in 0..NUM_ALL {
            tokio::time::sleep(SETTLE_TIME).await;
            let em_id = fleet.managers[round % NUM_MANAGERS].em_id;
            let running = fleet.running_at(em_id);
            assert_eq!(running.len(), NUM_EXECUTORS);
            let control = fleet.publish_control(if round % 4 == 3 { RG_B } else { RG_A });
            fleet.storage.wait_until_scheduled().await;
            assert_eq!(
                fleet.next_start_after(running[round / NUM_MANAGERS]).await,
                (control, em_id),
                "round {round}"
            );
            tokio::time::sleep(SETTLE_TIME).await;
            let (next, next_em_id) = fleet.next_start_after(control).await;
            assert_eq!((next.0, next_em_id), (REGULAR_JOB, em_id), "round {round}");
        }
        fleet.stop().await?;
    }
    Ok(())
}

/// The tasks are so short that each executor fetches its next one ahead.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_control_task_passes_a_long_queue_of_short_tasks() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 6_000;
    const NUM_CONTROL_TASKS: usize = 40;

    let mut fleet = Fleet::start(MAX_WAIT).await?;
    fleet.storage.publish(
        RG_A,
        TaskClass::Regular,
        (0..NUM_TASKS).map(|index| ((REGULAR_JOB, index), sleep_for(5))),
    );
    fleet.wait_for_starts("the job runs", 10 * NUM_ALL).await;
    let mut num_passed = Vec::new();
    for _ in 0..NUM_CONTROL_TASKS {
        let num_starts = fleet.storage.started().len();
        let job_id = fleet.new_job();
        fleet
            .storage
            .publish(RG_A, TaskClass::Control, [((job_id, 0), sleep_for(1))]);
        let mut position = None;
        wait_until("the control task starts", || {
            position = fleet
                .storage
                .started()
                .iter()
                .position(|(task, _)| task.0 == job_id);
            position.is_some()
        })
        .await;
        num_passed.push(position.expect("the task started") - num_starts);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        fleet.storage.started().len() < NUM_TASKS,
        "regular tasks should be left"
    );
    num_passed.sort_unstable();
    println!("regular tasks that started before a control task: {num_passed:?}");
    assert!(num_passed[NUM_CONTROL_TASKS / 2] <= NUM_ALL);
    assert!(num_passed[NUM_CONTROL_TASKS * 9 / 10] <= 3 * NUM_ALL);
    wait_until("all tasks end", || {
        fleet.storage.num_ended() == NUM_TASKS + NUM_CONTROL_TASKS
    })
    .await;
    fleet.stop().await
}

/// The free executors belong to one execution manager or to all of them, while the others stay
/// busy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_regular_task_starts_at_once_at_any_idle_executor() -> anyhow::Result<()> {
    const BUSY_JOB: JobId = JobId::from(2);
    const MAX_DELAY: Duration = Duration::from_secs(1);

    let mut fleet = Fleet::start(MAX_WAIT).await?;
    let mut num_busy_tasks = 0;
    let fill = async |fleet: &Fleet, num_busy_tasks: &mut usize| {
        let num_new = NUM_ALL - fleet.storage.running().len();
        let tasks = *num_busy_tasks..*num_busy_tasks + num_new;
        *num_busy_tasks += num_new;
        fleet.publish_blocking(RG_B, BUSY_JOB, TaskClass::Regular, tasks);
        wait_until("all executors are busy", || {
            fleet.storage.running().len() == NUM_ALL
        })
        .await;
        tokio::time::sleep(SETTLE_TIME).await;
    };
    for round in 0..3 * (NUM_MANAGERS + 1) {
        fill(&fleet, &mut num_busy_tasks).await;
        let freed: Vec<_> = if round % (NUM_MANAGERS + 1) == NUM_MANAGERS {
            fleet
                .managers
                .iter()
                .map(|manager| fleet.running_at(manager.em_id)[round % NUM_EXECUTORS])
                .collect()
        } else {
            fleet.running_at(fleet.managers[round % (NUM_MANAGERS + 1)].em_id)
        };
        assert_eq!(freed.len(), NUM_EXECUTORS);
        for task in freed {
            fleet.release(task);
        }
        wait_until("the executors are free", || {
            fleet.storage.running().len() == NUM_ALL - NUM_EXECUTORS
        })
        .await;
        tokio::time::sleep(SETTLE_TIME).await;

        let job_id = fleet.new_job();
        let num_starts = fleet.storage.started().len();
        let start = Instant::now();
        if round % 2 == 0 {
            fleet.publish_blocking(RG_A, job_id, TaskClass::Regular, 0..NUM_EXECUTORS);
            fleet
                .wait_for_starts("all tasks start", num_starts + NUM_EXECUTORS)
                .await;
            assert!(start.elapsed() < MAX_DELAY, "{:?}", start.elapsed());
        } else {
            for index in 0..NUM_EXECUTORS {
                let start = Instant::now();
                fleet.publish_blocking(RG_A, job_id, TaskClass::Regular, index..index + 1);
                fleet
                    .wait_for_starts("the task starts", num_starts + index + 1)
                    .await;
                assert!(start.elapsed() < MAX_DELAY, "{:?}", start.elapsed());
            }
        }
        for index in 0..NUM_EXECUTORS {
            fleet.release((job_id, index));
        }
        wait_until("the executors are free", || {
            fleet.storage.running().len() == NUM_ALL - NUM_EXECUTORS
        })
        .await;
    }
    fleet.stop().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn busy_executors_leave_a_task_for_each_executor_of_all_managers() -> anyhow::Result<()> {
    const NUM_MORE: usize = 3;

    let fleet = Fleet::start_scheduler().await?;
    let em_ids = [(); NUM_MANAGERS].map(|()| ExecutionManagerId::random());
    for em_id in em_ids {
        fleet
            .service
            .heartbeat(em_id, NUM_EXECUTORS, RequestProgress::default(), false)
            .await?;
    }
    fleet.publish_blocking(RG_A, REGULAR_JOB, TaskClass::Regular, 0..NUM_ALL + NUM_MORE);
    fleet.storage.wait_until_scheduled().await;
    for (is_ahead, num_expected) in [(true, NUM_MORE), (false, NUM_ALL)] {
        let mut num_assigned = 0;
        for _ in 0..2 * NUM_ALL {
            let assignment = fleet
                .service
                .next_task(
                    em_ids[num_assigned % NUM_MANAGERS],
                    None,
                    NUM_EXECUTORS,
                    Duration::ZERO,
                    RequestProgress::default(),
                    is_ahead,
                    false,
                )
                .await?;
            num_assigned += usize::from(assignment.is_some());
        }
        assert_eq!(num_assigned, num_expected, "ahead: {is_ahead}");
    }
    fleet.stop().await
}

/// Some tasks take much longer than the others. A short one that an execution manager holds or has
/// fetched never waits for its long ones while an executor is idle anywhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn no_task_waits_beside_an_idle_executor_if_the_tasks_are_uneven() -> anyhow::Result<()> {
    const NUM_JOBS: usize = 8;
    const LONG_MS: i64 = 600;

    let mut fleet = Fleet::start(MAX_WAIT).await?;
    let mut rng = StdRng::seed_from_u64(1);
    let mut num_tasks = 0;
    for _ in 0..NUM_JOBS {
        let job_id = fleet.new_job();
        let mut times = vec![LONG_MS; NUM_ALL - 2];
        times.extend((0..rng.random_range(50..300)).map(|_| rng.random_range(1..20)));
        times.shuffle(&mut rng);
        num_tasks += times.len();
        fleet.storage.publish(
            RG_A,
            TaskClass::Regular,
            times
                .into_iter()
                .enumerate()
                .map(|(index, millis)| ((job_id, index), sleep_for(millis))),
        );
        wait_until("the job ends", || fleet.storage.num_ended() == num_tasks).await;
    }
    let longest = fleet.storage.longest_wait_beside_an_idle_executor(NUM_ALL);
    println!("longest wait beside an idle executor: {longest:?}");
    assert!(longest < 4 * MAX_WAIT, "{longest:?}");
    fleet.stop().await
}

/// An execution manager with two executors takes only control tasks. Others take one only if both
/// are busy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn control_tasks_go_to_their_own_manager_first() -> anyhow::Result<()> {
    const NUM_CONTROL_EXECUTORS: usize = 2;

    let mut fleet = Fleet::start(MAX_WAIT).await?;
    let control_em_id = fleet
        .add_manager(NUM_CONTROL_EXECUTORS, Duration::ZERO, true)
        .await?;
    tokio::time::sleep(SETTLE_TIME).await;
    for round in 1..=10 {
        let job_id = fleet.new_job();
        fleet.publish_blocking(RG_A, job_id, TaskClass::Control, 0..NUM_CONTROL_EXECUTORS);
        fleet
            .wait_for_starts("the control tasks start", round * NUM_CONTROL_EXECUTORS)
            .await;
        assert_eq!(
            fleet.running_at(control_em_id).len(),
            NUM_CONTROL_EXECUTORS,
            "round {round}"
        );
        for index in 0..NUM_CONTROL_EXECUTORS {
            fleet.release((job_id, index));
        }
        wait_until("the control tasks end", || {
            fleet.storage.running().is_empty()
        })
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    fleet.publish_blocking(RG_A, REGULAR_JOB, TaskClass::Regular, 0..200);
    wait_until("all general executors are busy", || {
        fleet.storage.running().len() == NUM_ALL
    })
    .await;
    tokio::time::sleep(SETTLE_TIME).await;
    assert!(fleet.running_at(control_em_id).is_empty());
    for round in 0..2 * NUM_MANAGERS {
        let num_starts = fleet.storage.started().len();
        let first = [fleet.publish_control(RG_A), fleet.publish_control(RG_A)];
        fleet
            .wait_for_starts("two control tasks start", num_starts + 2)
            .await;
        let last = fleet.publish_control(RG_A);
        fleet.storage.wait_until_scheduled().await;
        tokio::time::sleep(SETTLE_TIME).await;
        let started: HashMap<_, _> = fleet.storage.started()[num_starts..]
            .iter()
            .copied()
            .collect();
        assert_eq!(started, first.map(|task| (task, control_em_id)).into());

        let is_general = round % 2 == 0;
        let em_id = fleet.managers[round / 2].em_id;
        if is_general {
            let freed = fleet.running_at(em_id)[0];
            assert_eq!(fleet.next_start_after(freed).await, (last, em_id));
            let (next, next_em_id) = fleet.next_start_after(last).await;
            assert_eq!((next.0, next_em_id), (REGULAR_JOB, em_id));
            fleet.release(first[0]);
        } else {
            assert_eq!(
                fleet.next_start_after(first[0]).await,
                (last, control_em_id)
            );
            fleet.release(last);
        }
        fleet.release(first[1]);
        wait_until("the control tasks end", || {
            fleet.running_at(control_em_id).is_empty()
        })
        .await;
        tokio::time::sleep(SETTLE_TIME).await;
    }
    fleet.stop().await
}
