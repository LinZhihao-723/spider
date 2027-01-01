//! Aggregators that add up maps, on `MariaDB`, against a truth that the tests compute on their own:
//! random jobs over gRPC, and cancels, failures, restarts and lost answers at every step.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::net::IpAddr;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use async_trait::async_trait;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorMaps;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskIndex;
use spider_core::task::TdlContext;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::io::TaskOutputsSerializer;
use spider_execution_manager::client::GrpcLivenessClient;
use spider_execution_manager::client::GrpcStorageClient;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_proto_rust::common;
use spider_proto_rust::storage;
use spider_proto_rust::storage::ExecutionManagerLivenessServiceServer;
use spider_proto_rust::storage::JobOrchestrationServiceClient;
use spider_proto_rust::storage::JobOrchestrationServiceServer;
use spider_proto_rust::storage::MAX_TASK_INSTANCE_MESSAGE_SIZE;
use spider_proto_rust::storage::TaskInstanceManagementService;
use spider_proto_rust::storage::TaskInstanceManagementServiceClient;
use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
use spider_storage::cache::error::CacheError;
use spider_storage::db::DbError;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::state::MapAggregatorConfig;
use spider_storage::state::StorageServerError;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;
use sqlx::MySqlPool;
use test_utils::PACKAGE_NAME;
use test_utils::num_executors;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tonic::Code;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::aggregator_executor_test::ServiceScheduler;
use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Pairs;
use crate::map_aggregator_test::SUM;
use crate::runtime_infra::JobResult;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestService;
use crate::runtime_infra::reached;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;

const TIMEOUT: Duration = Duration::from_secs(120);

/// Another number gives other random jobs.
const SEED: u64 = 0;

/// The execution manager of a [`TestEnv`] sends no heartbeats.
const KEEPING_TASK_INSTANCES: TaskInstancePoolConfig = TaskInstancePoolConfig {
    execution_manager_stale_cutoff_sec: 24 * 60 * 60,
    gc_interval_sec: 30,
    message_channel_capacity: 128,
};

/// A map as it travels: the index of its aggregator and its pairs.
type RawMap = (u16, Vec<(Vec<u8>, i64)>);

/// Writes maps in the format of a report, without any check.
fn encode(maps: &[RawMap]) -> Vec<u8> {
    let mut frame = u16::try_from(maps.len()).unwrap().to_le_bytes().to_vec();
    for (index, pairs) in maps {
        frame.extend(index.to_le_bytes());
        frame.extend(u32::try_from(pairs.len()).unwrap().to_le_bytes());
        for (key, value) in pairs {
            frame.extend(u16::try_from(key.len()).unwrap().to_le_bytes());
            frame.extend(value.to_le_bytes());
            frame.extend(key);
        }
    }
    frame
}

/// Reads maps for a job with `num_maps` aggregators, all of them of maps.
///
/// # Returns
///
/// The sums of the pairs of each map, or [`None`] if the report must be rejected.
fn decode(frame: &[u8], num_maps: usize) -> Option<Vec<Pairs>> {
    fn take<'frame>(rest: &mut &'frame [u8], size: usize) -> Option<&'frame [u8]> {
        let (taken, left) = rest.split_at_checked(size)?;
        *rest = left;
        Some(taken)
    }

    let mut maps = vec![Pairs::new(); num_maps];
    if frame.is_empty() {
        return Some(maps);
    }
    let mut rest = frame;
    let mut seen = BTreeSet::new();
    for _ in 0..u16::from_le_bytes(take(&mut rest, 2)?.try_into().ok()?) {
        let index = usize::from(u16::from_le_bytes(take(&mut rest, 2)?.try_into().ok()?));
        if index >= num_maps || !seen.insert(index) {
            return None;
        }
        let mut total = 0_u128;
        for _ in 0..u32::from_le_bytes(take(&mut rest, 4)?.try_into().ok()?) {
            let key_size = usize::from(u16::from_le_bytes(take(&mut rest, 2)?.try_into().ok()?));
            let value = i64::from_le_bytes(take(&mut rest, 8)?.try_into().ok()?);
            let key = take(&mut rest, key_size)?;
            total += u128::from(value.unsigned_abs());
            if key_size > 1000 || total >= 1 << 63 {
                return None;
            }
            *maps[index].entry(key.to_vec()).or_default() += value;
        }
    }
    rest.is_empty().then_some(maps)
}

struct Key {
    original: Vec<u8>,

    /// What the database keeps of it.
    stored: Vec<u8>,
}

/// # Returns
///
/// At least `num_keys` keys. The first ones are those that are easy to handle wrongly. The hash of
/// the long ones comes from the database.
async fn create_keys(
    pool: &MySqlPool,
    random: &mut StdRng,
    num_keys: usize,
) -> anyhow::Result<Vec<Key>> {
    let mut originals: Vec<Vec<u8>> = [
        &b""[..],
        b"\0",
        b"\0\0",
        b"\0\x01",
        b"\0\xff",
        b"a",
        b"a\0",
        b"a ",
        b"A",
        b"ab",
        b" a",
        b"'",
        b"''",
        b"\\",
        b"\\'",
        b"\\0",
        b"\"",
        b"`",
        b"');--",
        b"%",
        b"_",
        b"\n\r\t\x1a",
        b"\x7f",
        b"\xff",
        b"\xff\xff",
        b"\xc3",
        b"\xc3\xa4",
        b"a\xcc\x88",
        b"X'41'",
        b"0x41",
        b"NULL",
        b"0",
        b"00",
        b"-0",
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    for size in [500, 967, 968, 969, 998, 999, 1000, 1001, 5000] {
        for (fill, last) in [
            (b'x', b'a'),
            (b'x', b'b'),
            (0, 0),
            (0xff, 0xff),
            (b'\'', b'\\'),
        ] {
            let mut key = vec![fill; size - 1];
            key.push(last);
            originals.push(key);
        }
    }
    while originals.len() < num_keys {
        let size = [1, 3, 8, 8, 20, 20, 60, 300][random.random_range(0..8)];
        originals.push((0..size).map(|_| random.random()).collect());
    }
    originals.sort();
    originals.dedup();
    let mut keys = Vec::new();
    for original in originals {
        let stored = if original.len() < 1000 {
            original.clone()
        } else {
            let hash: Vec<u8> = sqlx::query_scalar("SELECT UNHEX(SHA2(?, 256));")
                .bind(&original)
                .fetch_one(pool)
                .await?;
            [&original[..968], &hash].concat()
        };
        keys.push(Key { original, stored });
    }
    // Keys that need care are spread, so that every window has some.
    for index in (1..keys.len()).rev() {
        keys.swap(index, random.random_range(0..=index));
    }
    Ok(keys)
}

/// How a task gets to its one success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Script {
    Plain,
    SecondInstanceAfterFailure,
    SecondInstanceAfterMalformedReport,
    TwoInstancesAtOnce,
    RepeatedAtOnce,

    /// Nobody waits for the answers to the first reports.
    RepeatedAfterLostAnswers,

    /// The only one without a success.
    Failure,
}

fn random_result(random: &mut StdRng) -> AggregatorDescriptor {
    let top = |n, by| MapResult::Top {
        n: NonZeroU64::new(n).unwrap(),
        by,
    };
    AggregatorDescriptor::map_sum(
        [
            MapResult::AllPairs,
            MapResult::KeyCount,
            MapResult::KeyCount,
            top(1, PairOrder::ValueDescending),
            top(10, PairOrder::ValueDescending),
            top(1024, PairOrder::ValueDescending),
            top(1, PairOrder::KeyAscending),
            top(100, PairOrder::KeyAscending),
            top(1024, PairOrder::KeyAscending),
        ][random.random_range(0..9)],
    )
}

struct TaskPlan {
    maps: Vec<u8>,
    updates: Vec<u8>,
    script: Script,
}

/// A job, and what it must leave behind.
struct JobPlan {
    job: MapJob,
    tasks: Vec<TaskPlan>,
    maps: BTreeMap<u32, Pairs>,
    sums: BTreeMap<u32, Option<i64>>,
    cancel_after: Option<Duration>,
}

impl JobPlan {
    #[allow(clippy::too_many_lines)]
    fn random(random: &mut StdRng, keys: &[Key], max_maps_size: usize) -> Self {
        const MAX_PAIRS: usize = 2000;

        let mut aggregators: Vec<AggregatorDescriptor> = (0..random.random_range(0..6))
            .map(|_| if random.random_bool(0.7) { MAP } else { SUM })
            .collect();
        aggregators.insert(random.random_range(0..=aggregators.len()), MAP);
        let num_tasks = [1, 2, 6, 30][random.random_range(0..4)];
        let job = MapJob {
            is_last_task_dependent: num_tasks > 1 && random.random_bool(0.3),
            with_commit: random.random_bool(0.3),
            with_cleanup: random.random_bool(0.5),
            execution_policy: ExecutionPolicy {
                max_num_instances: 3,
                max_num_retry: 1,
                ..ExecutionPolicy::default()
            },
            ..MapJob::new(num_tasks, &aggregators)
        };
        let window_size = [15, 400, keys.len()][random.random_range(0..3)];
        let window_start = random.random_range(0..=keys.len() - window_size);
        let window = &keys[window_start..window_start + window_size];
        let largest = i64::MAX / i64::try_from(num_tasks * MAX_PAIRS).unwrap();

        let mut maps: BTreeMap<u32, Pairs> = BTreeMap::new();
        let mut sums = BTreeMap::new();
        let mut never_set = BTreeSet::new();
        for (aggregator, descriptor) in (0..).zip(&aggregators) {
            if *descriptor == MAP {
                maps.insert(aggregator, Pairs::new());
                if random.random_bool(0.1) {
                    never_set.insert(aggregator);
                }
            } else {
                sums.insert(aggregator, None);
            }
        }
        let mut tasks = Vec::new();
        for _ in 0..num_tasks {
            let mut updates = AggregatorUpdates::default();
            for (aggregator, sum) in &mut sums {
                if random.random_bool(0.6) {
                    let value = random.random_range(-1000..1000);
                    updates.set(
                        AggregatorId::new(*aggregator),
                        AggregatorUpdateValue::Int64(value),
                    );
                    *sum = Some(sum.unwrap_or(0) + value);
                }
            }
            let is_raw = random.random_bool(0.5);
            let mut raw_maps: Vec<RawMap> = Vec::new();
            let mut typed_maps = AggregatorMaps::default();
            let mut size = 2;
            for (aggregator, total) in &mut maps {
                if never_set.contains(aggregator) || random.random_bool(0.3) {
                    continue;
                }
                size += 6;
                let mut typed_map = AggregatorMap::new();
                let mut raw_map = Pairs::new();
                for _ in 0..[0, 1, 12, 300, MAX_PAIRS][random.random_range(0..5)] {
                    let key = &window[random.random_range(0..window.len())];
                    if size + 10 + key.stored.len() > max_maps_size {
                        break;
                    }
                    size += 10 + key.stored.len();
                    let value = match random.random_range(0..6) {
                        0 => 0,
                        1 => 1,
                        2 => random.random_range(-3..3),
                        3 => random.random_range(-1 << 33..1 << 33),
                        4 => random.random_range(-largest..=largest),
                        _ => [largest, -largest][random.random_range(0..2)],
                    };
                    typed_map
                        .add(&key.original, value)
                        .expect("the value should fit");
                    *raw_map.entry(key.stored.clone()).or_default() += value;
                }
                for (key, value) in &raw_map {
                    *total.entry(key.clone()).or_default() += value;
                }
                typed_maps
                    .set(AggregatorId::new(*aggregator), typed_map)
                    .expect("the map should be accepted");
                raw_maps.insert(
                    random.random_range(0..=raw_maps.len()),
                    (
                        u16::try_from(*aggregator).unwrap(),
                        raw_map.into_iter().rev().collect(),
                    ),
                );
            }
            tasks.push(TaskPlan {
                maps: if is_raw {
                    encode(&raw_maps)
                } else if typed_maps.is_empty() {
                    Vec::new()
                } else {
                    typed_maps.to_bytes()
                },
                updates: updates.to_bytes(),
                script: [
                    Script::Plain,
                    Script::SecondInstanceAfterFailure,
                    Script::SecondInstanceAfterMalformedReport,
                    Script::TwoInstancesAtOnce,
                    Script::RepeatedAtOnce,
                    Script::RepeatedAfterLostAnswers,
                ][random.random_range(0..6)],
            });
        }
        Self {
            job,
            tasks,
            maps,
            sums,
            cancel_after: None,
        }
    }

    /// Gives most maps other results.
    fn randomize_results(&mut self, random: &mut StdRng) {
        for descriptor in &mut self.job.aggregators {
            if *descriptor == MAP {
                *descriptor = random_result(random);
            }
        }
    }

    /// Makes the job fail or be cancelled at a random moment, if it doesn't succeed before.
    fn doom(&mut self, random: &mut StdRng) {
        if random.random_bool(0.6) {
            self.cancel_after = Some(Duration::from_micros(random.random_range(0..150_000)));
        } else {
            self.job.execution_policy.max_num_retry = 0;
            for task in &mut self.tasks {
                if matches!(
                    task.script,
                    Script::SecondInstanceAfterFailure | Script::SecondInstanceAfterMalformedReport
                ) {
                    task.script = Script::Plain;
                }
            }
            let index = random.random_range(0..self.tasks.len());
            self.tasks[index].script = Script::Failure;
        }
    }
}

/// The gRPC server of a runtime, and a client.
struct Grpc {
    jobs: JobOrchestrationServiceClient<Channel>,
    tasks: TaskInstanceManagementServiceClient<Channel>,

    /// For requests that are given up, on a connection of its own: the server closes a connection
    /// with too many of them.
    impatient_tasks: TaskInstanceManagementServiceClient<Channel>,
    server: JoinHandle<Result<(), tonic::transport::Error>>,

    /// Empties the lanes of the ready tasks, which the tests don't need.
    lanes: JoinHandle<()>,
}

impl Grpc {
    async fn serve(env: &TestEnv) -> anyhow::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
        let server = tokio::spawn(
            Server::builder()
                .add_service(JobOrchestrationServiceServer::new(grpc.clone()))
                .add_service(
                    TaskInstanceManagementServiceServer::new(grpc)
                        .max_decoding_message_size(MAX_TASK_INSTANCE_MESSAGE_SIZE),
                )
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        let channel = endpoint.connect().await?;
        let impatient_channel = endpoint.connect().await?;
        let service = env.service.clone();
        let lanes = tokio::spawn(async move {
            const WAIT: Duration = Duration::from_millis(100);
            loop {
                let (tasks, commits, cleanups) = tokio::join!(
                    service.poll_ready_tasks(1000, WAIT),
                    service.poll_commit_ready_tasks(1000, WAIT),
                    service.poll_cleanup_ready_tasks(1000, WAIT),
                );
                if tasks.is_err() || commits.is_err() || cleanups.is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            jobs: JobOrchestrationServiceClient::new(channel.clone()),
            tasks: TaskInstanceManagementServiceClient::new(channel),
            impatient_tasks: TaskInstanceManagementServiceClient::new(impatient_channel),
            server,
            lanes,
        })
    }
}

impl Drop for Grpc {
    fn drop(&mut self) {
        self.server.abort();
        self.lanes.abort();
    }
}

struct Context {
    env: TestEnv,
    grpc: Grpc,
    keys: Vec<Key>,
}

impl Context {
    async fn start(memory_limit_mib: usize, num_keys: usize) -> anyhow::Result<Arc<Self>> {
        let env = TestEnv::start_with(
            KEEPING_TASK_INSTANCES,
            MapAggregatorConfig { memory_limit_mib },
        )
        .await;
        let grpc = Grpc::serve(&env).await?;
        let keys = create_keys(&env.pool, &mut StdRng::seed_from_u64(SEED + 1), num_keys).await?;
        Ok(Arc::new(Self { env, grpc, keys }))
    }

    async fn finish(self: Arc<Self>) {
        let Self { env, grpc, .. } =
            Arc::into_inner(self).expect("nothing should use the context any more");
        assert!(!env.is_fatal());
        drop(grpc);
        env.finish().await;
    }

    async fn register_job(&self, job: &MapJob) -> anyhow::Result<JobId> {
        let (graph, inputs) = job.build();
        let (graph, inputs) = (compress_task_graph(&graph)?, compress_job_inputs(&inputs)?);
        let resource_group_id = self.env.resource_group_id.get();
        let mut jobs = self.grpc.jobs.clone();
        if self.env.config.job_creation.early_publication {
            let request = storage::SubmitJobRequest {
                resource_group_id,
                compressed_serialized_task_graph: graph,
                compressed_serialized_task_graph_input: inputs,
                submission_token: SubmissionToken::generate().as_bytes().to_vec(),
                first_attempt: true,
            };
            let job_id = jobs.submit_job(request).await?.into_inner().job_id;
            return Ok(JobId::from(job_id));
        }
        let request = storage::RegisterJobRequest {
            resource_group_id,
            compressed_serialized_task_graph: graph,
            compressed_serialized_task_graph_input: inputs,
        };
        let job_id = jobs.register_job(request).await?.into_inner().job_id;
        jobs.start_job(storage::JobIdRequest { job_id }).await?;
        Ok(JobId::from(job_id))
    }

    async fn create_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
    ) -> Result<TaskInstanceId, Status> {
        let request = storage::RegisterTaskInstanceRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            execution_manager_id: self.env.execution_manager_id.get(),
            session_id: self.env.service.session_id(),
        };
        let response = self
            .grpc
            .tasks
            .clone()
            .register_task_instance(request)
            .await?;
        Ok(response
            .into_inner()
            .execution_context
            .expect("the context should be set")
            .task_instance_id)
    }

    fn success(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        task: Option<&TaskPlan>,
    ) -> storage::ReportTaskSuccessRequest {
        storage::ReportTaskSuccessRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            task_instance_id,
            execution_manager_id: self.env.execution_manager_id.get(),
            session_id: self.env.service.session_id(),
            serialized_outputs: task.map_or_else(Vec::new, |_| output()),
            children: Vec::new(),
            serialized_aggregator_updates: task.map_or_else(Vec::new, |task| task.updates.clone()),
            serialized_aggregator_maps: task.map_or_else(Vec::new, |task| task.maps.clone()),
        }
    }

    /// Repeats a report as long as there is no memory for it.
    async fn report(&self, request: storage::ReportTaskSuccessRequest) -> Result<(), Status> {
        let mut tasks = self.grpc.tasks.clone();
        loop {
            match tasks.report_task_success(request.clone()).await {
                Err(status) if status.code() == Code::ResourceExhausted => {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                result => return result.map(|_| ()),
            }
        }
    }

    async fn report_failure(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
    ) -> Result<(), Status> {
        let request = storage::ReportTaskFailureRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            task_instance_id,
            execution_manager_id: self.env.execution_manager_id.get(),
            session_id: self.env.service.session_id(),
            error_message: "failure".to_owned(),
        };
        let mut tasks = self.grpc.tasks.clone();
        tasks.report_task_failure(request).await.map(|_| ())
    }

    /// Runs a task as its script says.
    ///
    /// # Errors
    ///
    /// Returns the first unexpected answer of a job that isn't doomed, or the first
    /// `FAILED_PRECONDITION` of one that is.
    async fn run_task(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        task: &TaskPlan,
        mut random: StdRng,
    ) -> Result<(), Status> {
        let task_id = TaskId::Index(task_index);
        let create_request = |instance_id| self.success(job_id, task_id, instance_id, Some(task));
        let first = self.create_instance(job_id, task_id).await?;
        let reports = match task.script {
            Script::Plain => return self.report(create_request(first)).await,
            Script::SecondInstanceAfterFailure => {
                self.report_failure(job_id, task_id, first).await?;
                let second = self.create_instance(job_id, task_id).await?;
                return self.report(create_request(second)).await;
            }
            Script::SecondInstanceAfterMalformedReport => {
                let mut request = create_request(first);
                if request.serialized_aggregator_maps.len() > 2 {
                    request.serialized_aggregator_maps.pop();
                } else {
                    request.serialized_aggregator_maps = vec![0];
                }
                self.report(request).await?;
                let second = self.create_instance(job_id, task_id).await?;
                return self.report(create_request(second)).await;
            }
            Script::Failure => {
                tokio::time::sleep(Duration::from_micros(random.random_range(0..60_000))).await;
                return self.report_failure(job_id, task_id, first).await;
            }
            Script::RepeatedAfterLostAnswers => {
                for _ in 0..3 {
                    let patience = Duration::from_micros(random.random_range(0..5_000));
                    let mut tasks = self.grpc.impatient_tasks.clone();
                    let _ = tokio::time::timeout(
                        patience,
                        tasks.report_task_success(create_request(first)),
                    )
                    .await;
                }
                return match self.report(create_request(first)).await {
                    Err(status) if status.code() == Code::FailedPrecondition => Ok(()),
                    result => result,
                };
            }
            Script::TwoInstancesAtOnce => {
                let second = self.create_instance(job_id, task_id).await?;
                vec![create_request(first), create_request(second)]
            }
            Script::RepeatedAtOnce => vec![create_request(first); 3],
        };
        let mut reports: Vec<_> = reports
            .into_iter()
            .map(|request| Box::pin(self.report(request)))
            .collect();
        let mut results = Vec::new();
        while let Some(report) = reports.pop() {
            // Two at a time, and the third one after them.
            if let Some(other) = reports.pop() {
                let (left, right) = tokio::join!(report, other);
                results.extend([left, right]);
            } else {
                results.push(report.await);
            }
        }
        let num_successes = results.iter().filter(|result| result.is_ok()).count();
        assert!(num_successes <= 1, "{:?} counted twice", task.script);
        for result in results {
            if let Err(status) = result {
                assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
                if num_successes == 0 {
                    return Err(status);
                }
            }
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The state of the job once it ends or waits for a commit or cleanup task.
    async fn wait_for_end(&self, job_id: JobId) -> anyhow::Result<JobState> {
        let start = Instant::now();
        loop {
            let state = self.env.service.get_job_state(job_id).await?;
            if state.is_terminal()
                || matches!(state, JobState::CommitReady | JobState::CleanupReady)
            {
                return Ok(state);
            }
            anyhow::ensure!(start.elapsed() < TIMEOUT, "job {job_id} hangs in {state:?}");
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
    }

    /// Runs all of a job.
    ///
    /// # Returns
    ///
    /// The job and its final state.
    async fn run_job(
        self: &Arc<Self>,
        plan: Arc<JobPlan>,
        seed: u64,
    ) -> anyhow::Result<(JobId, JobState)> {
        let job_id = self.register_job(&plan.job).await?;
        let is_doomed = plan.cancel_after.is_some()
            || plan.tasks.iter().any(|task| task.script == Script::Failure);
        let cancel = plan.cancel_after.map(|delay| {
            let context = self.clone();
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                let mut jobs = context.grpc.jobs.clone();
                let request = storage::JobIdRequest {
                    job_id: job_id.get(),
                };
                if let Err(status) = jobs.cancel_job(request).await {
                    assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
                }
            })
        });
        let spawn_task = |task_index: TaskIndex| {
            let (context, plan) = (self.clone(), plan.clone());
            let random = StdRng::seed_from_u64(SEED + seed * 1000 + task_index as u64);
            tokio::spawn(async move {
                let task = &plan.tasks[task_index];
                match context.run_task(job_id, task_index, task, random).await {
                    Err(status) if is_doomed && status.code() == Code::FailedPrecondition => {}
                    result => result.unwrap_or_else(|status| {
                        panic!(
                            "job {job_id}, task {task_index}, {:?}: {status:?}",
                            task.script
                        )
                    }),
                }
            })
        };
        let num_independent_tasks = plan.tasks.len() - usize::from(plan.job.is_last_task_dependent);
        let handles: Vec<_> = (0..num_independent_tasks).map(spawn_task).collect();
        for handle in handles {
            tokio::time::timeout(TIMEOUT, handle).await??;
        }
        if plan.job.is_last_task_dependent {
            tokio::time::timeout(TIMEOUT, spawn_task(num_independent_tasks)).await??;
        }
        let mut state = self.wait_for_end(job_id).await?;
        for (from, task_id) in [
            (JobState::CommitReady, TaskId::Commit),
            (JobState::CleanupReady, TaskId::Cleanup),
        ] {
            if state != from {
                continue;
            }
            let result = async {
                let instance_id = self.create_instance(job_id, task_id).await?;
                self.report(self.success(job_id, task_id, instance_id, None))
                    .await
            }
            .await;
            if !is_doomed {
                result?;
            }
            state = self.wait_for_end(job_id).await?;
        }
        if let Some(cancel) = cancel {
            cancel.await?;
        }
        anyhow::ensure!(state.is_terminal(), "job {job_id} is in {state:?}");
        Ok((job_id, state))
    }

    async fn read(
        &self,
        job_id: JobId,
        aggregator_id: u32,
        order: storage::AggregatorPairOrder,
        limit: Option<u64>,
        after_key: Option<Vec<u8>>,
    ) -> Result<storage::JobAggregatorMapResponse, Status> {
        self.request_map(storage::JobAggregatorMapRequest {
            job_id: job_id.get(),
            aggregator_id,
            order: order.into(),
            limit,
            after_key,
            with_num_keys: true,
        })
        .await
    }

    async fn request_map(
        &self,
        request: storage::JobAggregatorMapRequest,
    ) -> Result<storage::JobAggregatorMapResponse, Status> {
        let mut jobs = self.grpc.jobs.clone();
        Ok(jobs.get_job_aggregator_map(request).await?.into_inner())
    }

    /// Reads a map in both ways and both orders, and compares every pair.
    async fn check_map(
        &self,
        job_id: JobId,
        aggregator: u32,
        expected: &Pairs,
        page_limit: Option<u64>,
    ) -> anyhow::Result<()> {
        self.check_map_at(job_id, aggregator, aggregator, expected, page_limit)
            .await
    }

    /// Like [`Self::check_map`], with the position of the aggregator among those that the job
    /// defines.
    async fn check_map_at(
        &self,
        job_id: JobId,
        aggregator: u32,
        position: u32,
        expected: &Pairs,
        page_limit: Option<u64>,
    ) -> anyhow::Result<()> {
        use storage::AggregatorPairOrder;

        let what = format!("job {job_id}, aggregator {aggregator}");
        let expected_len = Some(expected.len() as u64);
        let by_key: Vec<_> = expected
            .iter()
            .map(|(key, value)| (key.clone(), *value))
            .collect();
        let mut by_value = by_key.clone();
        by_value.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));

        let mut pairs = Vec::new();
        let mut after_key = None;
        loop {
            let page = self
                .read(
                    job_id,
                    aggregator,
                    AggregatorPairOrder::Key,
                    page_limit,
                    after_key,
                )
                .await?;
            assert_eq!(page.num_keys, expected_len, "{what}");
            if let Some(limit) = page_limit {
                assert!(page.pairs.len() as u64 <= limit, "{what}");
            }
            pairs.extend(page.pairs.into_iter().map(|pair| (pair.key, pair.value)));
            after_key = page.next_after_key;
            if after_key.is_none() {
                break;
            }
        }
        assert!(pairs == by_key, "{what}: the pages differ");

        for limit in [1, 10, 1024] {
            let page = self
                .read(
                    job_id,
                    aggregator,
                    AggregatorPairOrder::ValueDesc,
                    Some(limit),
                    None,
                )
                .await?;
            assert_eq!(page.num_keys, expected_len, "{what}");
            assert_eq!(page.next_after_key, None, "{what}");
            let pairs: Vec<_> = page
                .pairs
                .into_iter()
                .map(|pair| (pair.key, pair.value))
                .collect();
            let limit = by_value.len().min(usize::try_from(limit)?);
            assert!(
                pairs == by_value[..limit],
                "{what}: the largest {limit} differ"
            );
        }

        for (order, expected) in [("`k`", &by_key), ("SUM(`n`) DESC, `k`", &by_value)] {
            let rows: Vec<(Vec<u8>, String)> = sqlx::query_as(&format!(
                "SELECT `k`, CAST(SUM(`n`) AS CHAR) FROM `final_unique_counts` WHERE `job_id` = ? \
                 AND `idx` = ? GROUP BY `k` ORDER BY {order};"
            ))
            .bind(job_id)
            .bind(position)
            .fetch_all(&self.env.pool)
            .await?;
            let rows: Vec<_> = rows
                .into_iter()
                .map(|(key, sum)| (key, sum.parse().expect("the sum should fit")))
                .collect();
            assert!(rows == *expected, "{what}: the rows by {order} differ");
        }
        Ok(())
    }

    /// Reads what a map left behind for `result` in all ways that `result` can answer and in some
    /// that it can't, and waits until none of its pairs is stored any more.
    async fn check_outcome(
        &self,
        job_id: JobId,
        aggregator: u32,
        position: u32,
        result: MapResult,
        expected: &Pairs,
    ) -> anyhow::Result<()> {
        use storage::AggregatorPairOrder::Key;
        use storage::AggregatorPairOrder::ValueDesc;

        let what = format!("job {job_id}, aggregator {aggregator}, {result:?}");
        let request = |order: storage::AggregatorPairOrder,
                       limit,
                       after_key: Option<&[u8]>,
                       with_num_keys| {
            storage::JobAggregatorMapRequest {
                job_id: job_id.get(),
                aggregator_id: aggregator,
                order: order.into(),
                limit,
                after_key: after_key.map(<[u8]>::to_vec),
                with_num_keys,
            }
        };
        let (answers, refused) = match result {
            MapResult::AllPairs => panic!("{what} has all pairs"),
            MapResult::KeyCount => (
                [
                    (
                        request(Key, Some(0), None, true),
                        Some(expected.len() as u64),
                    ),
                    (
                        request(ValueDesc, Some(0), None, true),
                        Some(expected.len() as u64),
                    ),
                    (request(Key, Some(0), None, false), None),
                ]
                .map(|(request, num_keys)| {
                    let answer = storage::JobAggregatorMapResponse {
                        num_keys,
                        ..storage::JobAggregatorMapResponse::default()
                    };
                    (request, answer)
                })
                .to_vec(),
                vec![
                    request(Key, None, None, true),
                    request(Key, Some(1), None, true),
                    request(ValueDesc, Some(10), None, false),
                ],
            ),
            MapResult::Top { n, by } => {
                let n = n.get();
                let (order, other) = match by {
                    PairOrder::KeyAscending => (Key, ValueDesc),
                    PairOrder::ValueDescending => (ValueDesc, Key),
                };
                let mut pairs: Vec<_> = expected.iter().collect();
                if by == PairOrder::ValueDescending {
                    pairs.sort_by(|left, right| right.1.cmp(left.1).then(left.0.cmp(right.0)));
                }
                let answers = [0, 1, n / 2, n - 1, n].map(|limit| {
                    let end = pairs.len().min(usize::try_from(limit).unwrap());
                    let has_more = by == PairOrder::KeyAscending && end < pairs.len();
                    let answer = storage::JobAggregatorMapResponse {
                        pairs: pairs[..end]
                            .iter()
                            .map(|(key, value)| storage::AggregatorPair {
                                key: (*key).clone(),
                                value: **value,
                            })
                            .collect(),
                        next_after_key: pairs[..end]
                            .last()
                            .filter(|_| has_more)
                            .map(|(key, _)| (*key).clone()),
                        num_keys: None,
                    };
                    (request(order, Some(limit), None, false), answer)
                });
                let mut refused = vec![
                    request(other, Some(1), None, false),
                    request(order, Some(1), None, true),
                ];
                if by == PairOrder::KeyAscending {
                    refused.push(request(Key, None, None, false));
                    refused.push(request(Key, Some(1), Some(b""), false));
                }
                if by == PairOrder::KeyAscending || n < 1024 {
                    refused.push(request(order, Some(n + 1), None, false));
                }
                (answers.to_vec(), refused)
            }
        };
        for (request, answer) in answers {
            assert!(
                self.request_map(request.clone()).await? == answer,
                "{what}: {request:?}"
            );
        }
        for request in refused {
            let status = self
                .request_map(request.clone())
                .await
                .expect_err("the outcome can't answer this");
            assert_eq!(
                status.code(),
                Code::FailedPrecondition,
                "{what}: {request:?}"
            );
            assert!(
                status.message().contains("can't answer"),
                "{what}: {status:?}"
            );
        }
        let of_map = format!("`job_id` = {job_id} AND `idx` = {position}");
        let sql = format!("SELECT COUNT(*) FROM `final_unique_counts` WHERE {of_map};");
        assert_eq!(self.env.count(&sql).await, 0, "{what}");
        let sql = format!("SELECT COUNT(*) FROM `unique_counts` WHERE {of_map};");
        let start = Instant::now();
        while self.env.count(&sql).await != 0 {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "{what}: rows are left"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let sql = format!("SELECT COUNT(*) FROM `aggregators` WHERE {of_map} AND `is_final`;");
        assert_eq!(self.env.count(&sql).await, 1, "{what}");
        Ok(())
    }

    /// Compares all that a succeeded job left behind.
    async fn check_job(&self, job_id: JobId, plan: &JobPlan) -> anyhow::Result<()> {
        for (aggregator, expected) in &plan.maps {
            let descriptor = plan.job.aggregators[*aggregator as usize];
            if let AggregatorOperation::MapSum { result } = descriptor.operation
                && result != MapResult::AllPairs
            {
                self.check_outcome(job_id, *aggregator, *aggregator, result, expected)
                    .await?;
                continue;
            }
            let page_limit = [None, Some(700), Some(97)][*aggregator as usize % 3];
            self.check_map(job_id, *aggregator, expected, page_limit)
                .await?;
        }
        let mut expected_values = BTreeMap::new();
        for aggregator in plan.maps.keys() {
            expected_values.insert(AggregatorId::new(*aggregator), AggregatorValue::Null);
        }
        for (aggregator, sum) in &plan.sums {
            let value = sum.map_or(AggregatorValue::Null, AggregatorValue::Int64);
            expected_values.insert(AggregatorId::new(*aggregator), value);
        }
        let values = self.env.service.get_job_aggregator_values(job_id).await?;
        assert_eq!(
            values.into_iter().collect::<BTreeMap<_, _>>(),
            expected_values,
            "job {job_id}"
        );
        Ok(())
    }

    /// Fails if memory for reports, places or caches got lost.
    async fn check_that_all_memory_is_free(self: &Arc<Self>) -> anyhow::Result<()> {
        const NUM_TASKS: usize = 24;

        let max_maps_size = max_maps_size(self.env.config.map_aggregator.memory_limit_mib);
        let mut plan = JobPlan {
            job: MapJob::new(NUM_TASKS, &[MAP]),
            tasks: Vec::new(),
            maps: BTreeMap::from([(0, Pairs::new())]),
            sums: BTreeMap::new(),
            cancel_after: None,
        };
        for task_index in 0..NUM_TASKS {
            // Half of the reports are small ones, as large as they can be.
            let size = if task_index % 2 == 0 {
                max_maps_size
            } else {
                32 << 10
            };
            let pairs: Vec<_> = (0..((size - 8) / 18) as u64)
                .map(|key| (key.to_be_bytes().to_vec(), 1))
                .collect();
            for (key, value) in &pairs {
                *plan
                    .maps
                    .entry(0)
                    .or_default()
                    .entry(key.clone())
                    .or_default() += value;
            }
            plan.tasks.push(TaskPlan {
                maps: encode(&[(0, pairs)]),
                updates: Vec::new(),
                script: Script::Plain,
            });
        }
        let plan = Arc::new(plan);
        let (job_id, state) = self.run_job(plan.clone(), 0).await?;
        assert_eq!(state, JobState::Succeeded);
        self.check_job(job_id, &plan).await
    }
}

/// The largest maps that one report can have.
const fn max_maps_size(memory_limit_mib: usize) -> usize {
    let size = memory_limit_mib << 16;
    if size < 10 << 20 { size } else { 10 << 20 }
}

fn output() -> Vec<u8> {
    TaskOutputsSerializer::from_tuple(&(Vec::<u8>::new(),))
        .expect("output serialization should succeed")
}

/// Waits until a job that didn't succeed has no pairs for a while, and no final maps.
async fn wait_until_nothing_is_left(env: &TestEnv, job_id: JobId, what: &str) {
    wait_until_no_rows(env, job_id, what).await;
    let sql =
        format!("SELECT COUNT(*) FROM `aggregators` WHERE `job_id` = {job_id} AND `is_final`;");
    assert_eq!(env.count(&sql).await, 0, "{what}: a map is final");
}

async fn wait_until_no_rows(env: &TestEnv, job_id: JobId, what: &str) {
    const QUIET: Duration = Duration::from_millis(250);

    let sql = format!("SELECT COUNT(*) FROM `unique_counts` WHERE `job_id` = {job_id};");
    let start = Instant::now();
    let mut empty_since = start;
    while empty_since.elapsed() < QUIET {
        let num_rows = env.count(&sql).await;
        if num_rows != 0 {
            empty_since = Instant::now();
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "{what}: {num_rows} rows are left"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Kills the connections of the map aggregator's writers again and again. The other connections of
/// the service must live, because the service ends with an error if it loses one in a transition.
fn spawn_killer(pool: MySqlPool) -> JoinHandle<usize> {
    tokio::spawn(async move {
        let mut num_kills = 0;
        let mut writers = BTreeSet::new();
        for round in 0_u64..400 {
            let found: Vec<i64> = sqlx::query_scalar(
                "SELECT `ID` FROM `information_schema`.`PROCESSLIST` WHERE `DB` = DATABASE() AND \
                 (`INFO` LIKE 'INSERT INTO unique_counts%' OR `INFO` LIKE 'UPDATE \
                 unique_count_batches%');",
            )
            .fetch_all(&pool)
            .await
            .expect("the processes should be readable");
            writers.extend(found);
            if round % 4 == 3
                && let Some(id) = writers.pop_first()
                && sqlx::raw_sql(&format!("KILL CONNECTION {id};"))
                    .execute(&pool)
                    .await
                    .is_ok()
            {
                num_kills += 1;
            }
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        num_kills
    })
}

/// Many jobs at once, with retries, second instances, and repeated and lost reports.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn random_jobs_leave_exactly_the_expected_pairs_and_numbers() -> anyhow::Result<()> {
    for (memory_limit_mib, num_jobs, has_outcomes) in [
        (8, 60, false),
        (64, 60, false),
        (512, 40, false),
        (8, 60, true),
        (512, 60, true),
    ] {
        let context = Context::start(memory_limit_mib, 6000).await?;
        let mut jobs = Vec::new();
        for seed in 0..num_jobs {
            let mut random = StdRng::seed_from_u64(SEED + memory_limit_mib as u64 * 1000 + seed);
            let max_maps_size = max_maps_size(memory_limit_mib);
            let mut plan = JobPlan::random(&mut random, &context.keys, max_maps_size);
            if has_outcomes {
                plan.randomize_results(&mut random);
            }
            let (context, plan) = (context.clone(), Arc::new(plan));
            jobs.push(tokio::spawn(async move {
                let (job_id, state) = context.run_job(plan.clone(), seed).await?;
                assert_eq!(state, JobState::Succeeded, "job {job_id}");
                context.check_job(job_id, &plan).await?;
                anyhow::Ok((job_id, plan))
            }));
        }
        let start = Instant::now();
        let mut finished_jobs = Vec::new();
        for job in jobs {
            finished_jobs.push(job.await??);
        }
        println!(
            "{memory_limit_mib} MiB: all done after {:?}",
            start.elapsed()
        );
        let checks: Vec<_> = finished_jobs
            .into_iter()
            .map(|(job_id, plan)| {
                let context = context.clone();
                tokio::spawn(async move { context.check_job(job_id, &plan).await })
            })
            .collect();
        for check in checks {
            check.await??;
        }
        println!(
            "{memory_limit_mib} MiB: checked after {:?}",
            start.elapsed()
        );
        context.check_that_all_memory_is_free().await?;
        context.finish().await;
    }
    Ok(())
}

/// So many open jobs that their caches don't fit into the memory together, although each of them
/// is small.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn a_thousand_open_jobs_share_little_memory() -> anyhow::Result<()> {
    const NUM_JOBS: u64 = 1000;
    const NUM_TASKS: usize = 3;
    const NUM_KEYS: u64 = 300;

    let context = Context::start(8, 0).await?;
    let mut job_ids = Vec::new();
    for _ in 0..NUM_JOBS {
        job_ids.push(
            context
                .register_job(&MapJob::new(NUM_TASKS, &[MAP]))
                .await?,
        );
    }
    let start = Instant::now();
    for task_index in 0..NUM_TASKS {
        let mut reports = Vec::new();
        for (offset, job_id) in (0..).zip(&job_ids) {
            let (context, job_id) = (context.clone(), *job_id);
            reports.push(tokio::spawn(async move {
                let instance_id = context
                    .create_instance(job_id, TaskId::Index(task_index))
                    .await?;
                let task = TaskPlan {
                    maps: range(offset + 100 * task_index as u64, NUM_KEYS),
                    updates: Vec::new(),
                    script: Script::Plain,
                };
                let task_id = TaskId::Index(task_index);
                context
                    .report(context.success(job_id, task_id, instance_id, Some(&task)))
                    .await
            }));
        }
        for report in reports {
            tokio::time::timeout(TIMEOUT, report).await???;
        }
        println!(
            "task {task_index}: all reported after {:?}",
            start.elapsed()
        );
        if task_index + 1 < NUM_TASKS {
            assert!(
                context
                    .env
                    .count("SELECT COUNT(*) FROM `unique_counts`;")
                    .await
                    > 0
            );
        }
    }
    for job_id in &job_ids {
        assert_eq!(context.wait_for_end(*job_id).await?, JobState::Succeeded);
    }
    println!("all done after {:?}", start.elapsed());
    let rows: Vec<(JobId, Vec<u8>, String)> = sqlx::query_as(
        "SELECT `job_id`, `k`, CAST(SUM(`n`) AS CHAR) FROM `final_unique_counts` GROUP BY \
         `job_id`, `k` ORDER BY `job_id`, `k`;",
    )
    .fetch_all(&context.env.pool)
    .await?;
    let mut expected = Vec::new();
    for (offset, job_id) in (0..).zip(&job_ids) {
        for key in 0..NUM_KEYS + 200 {
            let count = (0..3)
                .filter(|task| (100 * task..100 * task + NUM_KEYS).contains(&key))
                .count();
            let key = (offset + key).to_be_bytes().to_vec();
            expected.push((*job_id, key, count.to_string()));
        }
    }
    assert!(rows == expected);
    context.check_that_all_memory_is_free().await?;
    context.finish().await;
    Ok(())
}

/// All reports add to the same few keys at once. The sums cross 0, 2^31 and 2^32 in both ways.
#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
#[ignore = "requires MariaDB"]
async fn sums_of_hot_keys_cross_all_borders_at_once() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 2000;
    const NUM_KEYS: usize = 12;

    let context = Context::start(64, 0).await?;
    for round in 0..4 {
        let mut random = StdRng::seed_from_u64(SEED + round);
        let job_id = context
            .env
            .start_map_job(&MapJob::new(NUM_TASKS, &[MAP]))
            .await;
        let mut expected = Pairs::new();
        let mut reports = Vec::new();
        for task_index in 0..NUM_TASKS {
            let mut pairs = Vec::new();
            for key in 0..NUM_KEYS {
                let value = match key % 4 {
                    0 => [1, -1][random.random_range(0..2)],
                    1 => [1 << 20, (1 << 20) + 1, -(1 << 20)][random.random_range(0..3)],
                    2 => [(1 << 31) - 1, 1, 1 << 31, -(1 << 31)][random.random_range(0..4)],
                    _ => [1 << 32, 1, -(1 << 32), -1][random.random_range(0..4)],
                };
                let key = vec![b'k'; key + 1];
                *expected.entry(key.clone()).or_default() += value;
                pairs.push((key, value));
            }
            let instance_id = context
                .env
                .create_instance(job_id, TaskId::Index(task_index))
                .await;
            reports.push((task_index, instance_id, encode(&[(0, pairs)])));
        }
        let handles: Vec<_> = reports
            .into_iter()
            .map(|(task_index, instance_id, maps)| {
                tokio::spawn(report(
                    &context.env.service,
                    job_id,
                    task_index,
                    instance_id,
                    maps,
                ))
            })
            .collect();
        for handle in handles {
            tokio::time::timeout(TIMEOUT, handle).await???;
        }
        assert_eq!(context.wait_for_end(job_id).await?, JobState::Succeeded);
        context.check_map(job_id, 0, &expected, Some(5)).await?;
    }
    context.finish().await;
    Ok(())
}

/// Many jobs at once in little memory, of which many fail or are cancelled at random moments, while
/// the writers lose their connections.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn random_jobs_that_end_badly_leave_nothing_and_disturb_no_other() -> anyhow::Result<()> {
    const NUM_JOBS: u64 = 150;

    let context = Context::start(8, 20_000).await?;
    let killer = spawn_killer(context.env.pool.clone());
    let mut jobs = Vec::new();
    for seed in 0..NUM_JOBS {
        let mut random = StdRng::seed_from_u64(SEED + 77_000 + seed);
        let mut plan = JobPlan::random(&mut random, &context.keys, max_maps_size(8));
        if seed % 3 != 0 {
            plan.doom(&mut random);
        }
        if seed % 2 != 0 {
            plan.randomize_results(&mut random);
        }
        let start = Duration::from_micros(random.random_range(0..500_000));
        let (context, plan) = (context.clone(), Arc::new(plan));
        jobs.push(tokio::spawn(async move {
            tokio::time::sleep(start).await;
            let (job_id, state) = context.run_job(plan.clone(), seed).await?;
            anyhow::Ok((job_id, state, plan))
        }));
    }
    let mut num_ends = BTreeMap::<String, usize>::new();
    for (seed, job) in (0..).zip(jobs) {
        let (job_id, state, plan) = job.await??;
        *num_ends.entry(format!("{state:?}")).or_default() += 1;
        if state == JobState::Succeeded {
            context.check_job(job_id, &plan).await?;
        } else {
            assert_ne!(seed % 3, 0, "job {job_id} should succeed, but is {state:?}");
            wait_until_nothing_is_left(&context.env, job_id, &format!("{state:?}")).await;
            for aggregator in plan.maps.keys() {
                let status = context
                    .read(
                        job_id,
                        *aggregator,
                        storage::AggregatorPairOrder::Key,
                        None,
                        None,
                    )
                    .await
                    .expect_err("the job has no result");
                assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
            }
        }
    }
    let num_kills = killer.await?;
    println!("{num_ends:?}, {num_kills} connections killed");
    assert!(num_kills > 5);
    for state in ["Succeeded", "Cancelled", "Failed"] {
        assert!(num_ends.contains_key(state), "{num_ends:?}");
    }
    context.check_that_all_memory_is_free().await?;
    context.finish().await;
    Ok(())
}

/// A job of a random tree. All children come from its first task.
struct Node {
    job: MapJob,
    maps: Vec<Vec<u8>>,
    children: Vec<Self>,

    /// Its first aggregator that it defines itself, and what these must have in the end.
    first_own: u32,
    own: Vec<Pairs>,

    fails: bool,
}

impl Node {
    /// `visible` has the total of each map that the job's tasks can see.
    fn random(
        random: &mut StdRng,
        keys: &[Key],
        depth: u32,
        visible: &mut Vec<Pairs>,
        has_outcomes: bool,
    ) -> Self {
        let num_visible_before = visible.len();
        let num_own = random.random_range(u32::from(depth == 0)..3) as usize;
        visible.extend(vec![Pairs::new(); num_own]);
        let num_tasks = random.random_range(1..5);
        let mut maps = Vec::new();
        for _ in 0..num_tasks {
            let mut raw_maps = Vec::new();
            for (index, total) in (0..).zip(&mut *visible) {
                if random.random_bool(0.4) {
                    continue;
                }
                let mut pairs = Pairs::new();
                for _ in 0..[1, 5, 100][random.random_range(0..3)] {
                    let key = &keys[random.random_range(0..keys.len())].stored;
                    pairs.insert(key.clone(), random.random_range(-5..6));
                }
                for (key, value) in &pairs {
                    *total.entry(key.clone()).or_default() += value;
                }
                raw_maps.push((index, pairs.into_iter().collect()));
            }
            maps.push(encode(&raw_maps));
        }
        let num_children = if depth < 3 {
            random.random_range(0..4)
        } else {
            0
        };
        let children = (0..num_children)
            .map(|_| Self::random(random, keys, depth + 1, visible, has_outcomes))
            .collect();
        let aggregators: Vec<_> = (0..num_own)
            .map(|_| {
                if has_outcomes {
                    random_result(random)
                } else {
                    MAP
                }
            })
            .collect();
        Self {
            job: MapJob {
                num_ancestor_aggregators: u32::try_from(num_visible_before).unwrap(),
                ..MapJob::new(num_tasks, &aggregators)
            },
            maps,
            children,
            first_own: u32::try_from(num_visible_before).unwrap(),
            own: visible.split_off(num_visible_before),
            fails: false,
        }
    }

    /// Lets a random leaf below the job fail.
    fn doom(&mut self, random: &mut StdRng) {
        if self.children.is_empty() {
            self.fails = true;
        } else {
            let index = random.random_range(0..self.children.len());
            self.children[index].doom(random);
        }
    }

    /// Runs the job and all jobs below it.
    ///
    /// # Returns
    ///
    /// These jobs, each with its ID.
    async fn run<'node>(
        &'node self,
        context: &Context,
        root_id: JobId,
        job_id: JobId,
    ) -> anyhow::Result<Vec<(JobId, &'node Self)>> {
        let env = &context.env;
        let mut jobs = vec![(job_id, self)];
        let start = Instant::now();
        // The database knows a child before it can run.
        while matches!(
            env.service
                .create_task_instance(
                    env.service.session_id(),
                    job_id,
                    TaskId::Commit,
                    env.execution_manager_id,
                )
                .await,
            Err(StorageServerError::JobNotFound(_))
        ) {
            if env.row_state(root_id).await.is_terminal() {
                return Ok(jobs);
            }
            anyhow::ensure!(start.elapsed() < TIMEOUT, "job {job_id} doesn't start");
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        for task_index in (0..self.maps.len()).rev() {
            let is_failing = self.fails && task_index == 0;
            let result = async {
                let instance_id = env
                    .service
                    .create_task_instance(
                        env.service.session_id(),
                        job_id,
                        TaskId::Index(task_index),
                        env.execution_manager_id,
                    )
                    .await?
                    .task_instance_id;
                if is_failing {
                    let task_id = TaskId::Index(task_index);
                    return env
                        .task_failure(job_id, task_id, instance_id, "failure")
                        .await;
                }
                loop {
                    let children = if task_index == 0 {
                        self.children
                            .iter()
                            .map(|child| child.job.child())
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let result = env
                        .service
                        .succeed_task_instance(
                            env.service.session_id(),
                            job_id,
                            instance_id,
                            task_index,
                            output(),
                            children,
                            Vec::new(),
                            self.maps[task_index].clone(),
                        )
                        .await;
                    if !matches!(result, Err(StorageServerError::Cache(CacheError::Busy))) {
                        break result;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
            .await;
            match result {
                Ok(_) => {}
                Err(
                    StorageServerError::Cache(CacheError::StaleState(_))
                    | StorageServerError::JobNotFound(_),
                ) => {
                    let state = env.row_state(root_id).await;
                    assert_eq!(state, JobState::Failed, "job {job_id}, task {task_index}");
                    return Ok(jobs);
                }
                Err(error) => return Err(error.into()),
            }
        }
        while env.row_state(job_id).await == JobState::Running {
            anyhow::ensure!(start.elapsed() < TIMEOUT, "job {job_id} hangs");
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        let child_ids = env.children_of(job_id).await;
        assert!(child_ids.is_empty() || child_ids.len() == self.children.len());
        for (child, child_id) in self.children.iter().zip(child_ids) {
            jobs.extend(Box::pin(child.run(context, root_id, child_id)).await?);
        }
        Ok(jobs)
    }
}

/// Random trees of up to four levels, whose jobs add to maps of their own and of all jobs above.
/// If one of the jobs fails, no job of its tree keeps a pair.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn random_trees_add_to_the_maps_of_all_levels() -> anyhow::Result<()> {
    const NUM_TREES: u64 = 60;

    let context = Context::start(8, 300).await?;
    let mut trees = Vec::new();
    for seed in 0..2 * NUM_TREES {
        let mut random = StdRng::seed_from_u64(SEED + seed % NUM_TREES);
        let has_outcomes = seed >= NUM_TREES;
        let mut root = Node::random(&mut random, &context.keys, 0, &mut Vec::new(), has_outcomes);
        let is_doomed = seed % 4 == 0;
        if is_doomed {
            root.doom(&mut random);
        }
        let context = context.clone();
        trees.push(tokio::spawn(async move {
            let root_id = context.register_job(&root.job).await?;
            let jobs = root.run(&context, root_id, root_id).await?;
            let state = context.wait_for_end(root_id).await?;
            let expected = [JobState::Succeeded, JobState::Failed][usize::from(is_doomed)];
            assert_eq!(state, expected);
            for (job_id, node) in &jobs {
                let state = context.env.row_state(*job_id).await;
                if is_doomed {
                    wait_until_no_rows(&context.env, *job_id, "a failed tree").await;
                } else {
                    assert_eq!(state, JobState::Succeeded);
                }
                for (position, expected) in (0..).zip(&node.own) {
                    let is_final = context
                        .env
                        .count(&format!(
                            "SELECT COUNT(*) FROM `aggregators` WHERE `job_id` = {job_id} AND \
                             `idx` = {position} AND `is_final`;"
                        ))
                        .await
                        == 1;
                    let AggregatorOperation::MapSum { result } =
                        node.job.aggregators[position as usize].operation
                    else {
                        unreachable!("the jobs of the tree only have maps");
                    };
                    // A map that a succeeded child of a failed tree left empty can stay, and so
                    // does what a map left behind instead of its pairs.
                    let can_be_final = state == JobState::Succeeded
                        && (expected.is_empty() || result != MapResult::AllPairs);
                    if is_doomed && !can_be_final {
                        assert!(!is_final, "job {job_id}, map {position}");
                    }
                    if is_doomed && !is_final {
                        continue;
                    }
                    let aggregator = node.first_own + position;
                    if result != MapResult::AllPairs {
                        context
                            .check_outcome(*job_id, aggregator, position, result, expected)
                            .await?;
                        continue;
                    }
                    context
                        .check_map_at(*job_id, aggregator, position, expected, None)
                        .await?;
                }
            }
            anyhow::Ok(jobs.len())
        }));
    }
    let mut num_jobs = 0;
    for tree in trees {
        num_jobs += tree.await??;
    }
    println!("{num_jobs} jobs in {} trees", 2 * NUM_TREES);
    assert!(num_jobs > 300);
    context.check_that_all_memory_is_free().await?;
    context.finish().await;
    Ok(())
}

/// Frames that are changed at random are either rejected, or count as what they say.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn malformed_maps_are_rejected_and_all_others_count() -> anyhow::Result<()> {
    const NUM_MAPS: usize = 3;
    const NUM_RANDOM_FRAMES: usize = 600;

    let pair = |key: &[u8], value: i64| (key.to_vec(), value);
    let base = [
        (0, vec![pair(b"a", 1), pair(b"", -2), pair(b"\0'", 0)]),
        (2, vec![pair(b"bcd", 1 << 40), pair(&[7; 40], -(1 << 62))]),
    ];
    let mut frames = vec![
        Vec::new(),
        vec![0],
        vec![0, 0],
        vec![0, 0, 0],
        encode(&base),
        encode(&[(
            0,
            vec![pair(b"a", 1), pair(b"b", 2), pair(b"a", 5), pair(b"a", -6)],
        )]),
        encode(&[(1, vec![pair(&[1; 1000], 1), pair(&[1; 999], 2)])]),
        encode(&[(1, vec![pair(&[1; 1001], 1)])]),
        encode(&[(1, vec![pair(b"a", i64::MIN)])]),
        encode(&[(1, vec![pair(b"a", i64::MAX)])]),
        encode(&[(1, vec![pair(b"a", i64::MAX), pair(b"b", -1)])]),
        encode(&[(1, vec![pair(b"a", i64::MAX), pair(b"b", 0)])]),
        encode(&[(1, Vec::new()), (1, Vec::new())]),
        encode(&[(3, Vec::new())]),
        encode(&[(u16::MAX, Vec::new())]),
        encode(&[(2, Vec::new()), (1, Vec::new()), (0, Vec::new())]),
    ];
    let mut huge_count = encode(&[(1, vec![pair(b"a", 1)])]);
    huge_count[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    frames.push(huge_count);
    let mut random = StdRng::seed_from_u64(SEED + 5);
    for _ in 0..NUM_RANDOM_FRAMES {
        let mut frame = encode(&base);
        for _ in 0..random.random_range(1..3) {
            let at = random.random_range(0..frame.len());
            match random.random_range(0..4) {
                0 => frame[at] = random.random(),
                1 => frame[at] ^= 1 << random.random_range(0..8),
                2 => frame.truncate(at + 1),
                _ => frame.insert(at, random.random_range(0..3)),
            }
        }
        frames.push(frame);
    }

    let context = Context::start(8, 0).await?;
    let mut jobs = Vec::new();
    let mut num_rejections = 0;
    for frame in frames {
        let expected = decode(&frame, NUM_MAPS);
        num_rejections += usize::from(expected.is_none());
        let context = context.clone();
        jobs.push(tokio::spawn(async move {
            let job_id = context
                .register_job(&MapJob::new(1, &[MAP; NUM_MAPS]))
                .await?;
            let instance_id = context.create_instance(job_id, TaskId::Index(0)).await?;
            let task = TaskPlan {
                maps: frame.clone(),
                updates: Vec::new(),
                script: Script::Plain,
            };
            let request = context.success(job_id, TaskId::Index(0), instance_id, Some(&task));
            context.report(request).await?;
            let state = context.wait_for_end(job_id).await?;
            let Some(expected) = expected else {
                assert_eq!(state, JobState::Failed, "{frame:?}");
                return Ok(());
            };
            assert_eq!(state, JobState::Succeeded, "{frame:?}");
            for (aggregator, pairs) in (0..).zip(&expected) {
                context.check_map(job_id, aggregator, pairs, None).await?;
            }
            anyhow::Ok(())
        }));
        if jobs.len() % 50 == 0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    let num_jobs = jobs.len();
    for job in jobs {
        job.await??;
    }
    println!("{num_rejections} of {num_jobs} frames rejected");
    assert!(num_rejections > 100 && num_jobs - num_rejections > 100);
    context.check_that_all_memory_is_free().await?;
    context.finish().await;
    Ok(())
}

/// Numbers and maps that don't fit to their aggregators, and too large sums of two tasks, change
/// neither the maps nor the numbers. A bad report of a task that has succeeded changes nothing.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_report_counts_completely_or_not_at_all() -> anyhow::Result<()> {
    let update = |aggregator: u32, value: i64| {
        let mut updates = AggregatorUpdates::default();
        updates.set(
            AggregatorId::new(aggregator),
            AggregatorUpdateValue::Int64(value),
        );
        updates.to_bytes()
    };
    let map = |aggregator: u16, key: &[u8], value: i64| {
        encode(&[(aggregator, vec![(key.to_vec(), value)])])
    };
    let context = Context::start(8, 0).await?;
    let send = async |job_id: JobId, task_index: TaskIndex, instance_id, maps: Vec<u8>, updates| {
        let task = TaskPlan {
            maps,
            updates,
            script: Script::Plain,
        };
        let task_id = TaskId::Index(task_index);
        context
            .report(context.success(job_id, task_id, instance_id, Some(&task)))
            .await
    };
    for (what, maps, updates) in [
        ("a number for a map", map(0, b"a", 1), update(0, 3)),
        ("an unknown number", map(0, b"a", 1), update(9, 3)),
        ("malformed numbers", map(0, b"a", 1), vec![0xc1]),
        ("a map for a number", map(1, b"a", 1), update(1, 3)),
        (
            "a map for a number after a good one",
            encode(&[(0, vec![(b"a".to_vec(), 1)]), (1, Vec::new())]),
            update(1, 3),
        ),
        ("a sum of 2^63", map(0, b"b", -1), update(1, 3)),
        (
            "a sum of 2^63 after a good map",
            encode(&[(2, vec![(b"b".to_vec(), 1)]), (0, vec![(b"b".to_vec(), 1)])]),
            update(1, 3),
        ),
    ] {
        let job_id = context
            .register_job(&MapJob {
                execution_policy: ExecutionPolicy {
                    max_num_instances: 2,
                    max_num_retry: 1,
                    ..ExecutionPolicy::default()
                },
                ..MapJob::new(2, &[MAP, SUM, MAP])
            })
            .await?;
        let first = context.create_instance(job_id, TaskId::Index(0)).await?;
        let second = context.create_instance(job_id, TaskId::Index(0)).await?;
        send(job_id, 0, first, map(0, b"a", i64::MAX), update(1, 10)).await?;
        let status = send(job_id, 0, second, maps.clone(), updates.clone())
            .await
            .expect_err("the task has succeeded already");
        assert_eq!(
            status.code(),
            Code::FailedPrecondition,
            "{what}: {status:?}"
        );

        let third = context.create_instance(job_id, TaskId::Index(1)).await?;
        send(job_id, 1, third, maps, updates).await?;
        assert_eq!(
            context.env.service.get_job_state(job_id).await?,
            JobState::Running,
            "{what}"
        );
        let fourth = context.create_instance(job_id, TaskId::Index(1)).await?;
        let good_maps = encode(&[
            (0, vec![(b"zero".to_vec(), 0)]),
            (2, vec![(b"c".to_vec(), i64::MAX)]),
        ]);
        send(job_id, 1, fourth, good_maps, update(1, -4)).await?;
        assert_eq!(
            context.wait_for_end(job_id).await?,
            JobState::Succeeded,
            "{what}"
        );
        let expected = Pairs::from([(b"a".to_vec(), i64::MAX), (b"zero".to_vec(), 0)]);
        context.check_map(job_id, 0, &expected, None).await?;
        let expected = Pairs::from([(b"c".to_vec(), i64::MAX)]);
        context.check_map(job_id, 2, &expected, None).await?;
        assert_eq!(
            context
                .env
                .service
                .get_job_aggregator_values(job_id)
                .await?[1]
                .1,
            AggregatorValue::Int64(6),
            "{what}"
        );
    }
    context.finish().await;
    Ok(())
}

/// Ties are read in the order of their keys, also if long keys differ only in their last byte, and
/// pages can start after any key. Requests that make no sense are refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn ties_pages_and_invalid_requests() -> anyhow::Result<()> {
    use storage::AggregatorPairOrder;

    const NUM_TASKS: usize = 5;

    let context = Context::start(64, 0).await?;
    let mut keys: Vec<Vec<u8>> = (0..1500_u32)
        .map(|index| format!("{index:x}").into_bytes())
        .collect();
    for index in 0..1500_u16 {
        let mut key = vec![0xfe; 997];
        key.extend(index.to_be_bytes());
        keys.push(key);
    }
    let mut maps = vec![Vec::new(); NUM_TASKS];
    let mut expected = Pairs::new();
    for (index, key) in keys.iter().enumerate() {
        let value = i64::try_from(index % 3)? - 1;
        for map in &mut maps {
            map.push((key.clone(), value));
        }
        expected.insert(key.clone(), value * i64::try_from(NUM_TASKS)?);
    }
    let plan = Arc::new(JobPlan {
        job: MapJob::new(NUM_TASKS, &[MAP, SUM, MAP]),
        tasks: maps
            .into_iter()
            .map(|map| TaskPlan {
                maps: encode(&[(0, map)]),
                updates: Vec::new(),
                script: Script::Plain,
            })
            .collect(),
        maps: BTreeMap::from([(0, expected.clone()), (2, Pairs::new())]),
        sums: BTreeMap::from([(1, None)]),
        cancel_after: None,
    });
    let (job_id, state) = context.run_job(plan.clone(), 0).await?;
    assert_eq!(state, JobState::Succeeded);
    context.check_job(job_id, &plan).await?;
    for limit in [1, 2, 13, 1024, 2999, 3000, 3001, u64::MAX] {
        if limit > 10 {
            context.check_map(job_id, 0, &expected, Some(limit)).await?;
        }
        for after_key in [
            b"".to_vec(),
            b"\0".to_vec(),
            b"1".to_vec(),
            b"1\0".to_vec(),
            b"zzz".to_vec(),
            vec![0xfe; 999],
            vec![0xfe; 3000],
            vec![0xff],
        ] {
            let page = context
                .read(
                    job_id,
                    0,
                    AggregatorPairOrder::Key,
                    Some(limit),
                    Some(after_key.clone()),
                )
                .await?;
            let pairs: Vec<_> = page
                .pairs
                .into_iter()
                .map(|pair| (pair.key, pair.value))
                .collect();
            let all: Vec<_> = expected
                .iter()
                .filter(|(key, _)| **key > after_key)
                .map(|(key, value)| (key.clone(), *value))
                .collect();
            assert!(pairs == all[..pairs.len()]);
            assert_eq!(page.num_keys, Some(3000));
            if pairs.len() == all.len() {
                assert_eq!(page.next_after_key, None);
            } else {
                assert_eq!(page.next_after_key, pairs.last().map(|pair| pair.0.clone()));
                // The page is full.
                let size: usize = pairs.iter().map(|pair| pair.0.len() + 32).sum();
                assert!(pairs.len() as u64 == limit || size > (2 << 20) - 1100);
            }
        }
    }

    for (what, aggregator, order, limit, after_key, code) in [
        (
            "no order",
            0,
            AggregatorPairOrder::Unspecified,
            Some(1),
            None,
            Code::InvalidArgument,
        ),
        (
            "no limit",
            0,
            AggregatorPairOrder::ValueDesc,
            None,
            None,
            Code::InvalidArgument,
        ),
        (
            "a large limit",
            0,
            AggregatorPairOrder::ValueDesc,
            Some(1025),
            None,
            Code::InvalidArgument,
        ),
        (
            "a first key",
            0,
            AggregatorPairOrder::ValueDesc,
            Some(1),
            Some(Vec::new()),
            Code::InvalidArgument,
        ),
        (
            "a number",
            1,
            AggregatorPairOrder::Key,
            None,
            None,
            Code::InvalidArgument,
        ),
        (
            "no aggregator",
            3,
            AggregatorPairOrder::Key,
            None,
            None,
            Code::InvalidArgument,
        ),
        (
            "no u16",
            1 << 16,
            AggregatorPairOrder::Key,
            None,
            None,
            Code::InvalidArgument,
        ),
    ] {
        let status = context
            .read(job_id, aggregator, order, limit, after_key)
            .await
            .expect_err(what);
        assert_eq!(status.code(), code, "{what}: {status:?}");
    }
    let status = context
        .read(
            JobId::from(u64::from(u32::MAX)),
            0,
            AggregatorPairOrder::Key,
            None,
            None,
        )
        .await
        .expect_err("the job is unknown");
    assert_eq!(status.code(), Code::NotFound, "{status:?}");
    context.finish().await;
    Ok(())
}

/// A job with as many maps as possible, all of them in every report.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_job_can_have_1024_maps() -> anyhow::Result<()> {
    const NUM_MAPS: u16 = 1024;
    const NUM_TASKS: usize = 3;

    for memory_limit_mib in [8, 512] {
        let context = Context::start(memory_limit_mib, 0).await?;
        let maps: Vec<RawMap> = (0..NUM_MAPS)
            .map(|index| {
                (
                    index,
                    (0..index % 5)
                        .map(|key| (key.to_le_bytes().to_vec(), i64::from(index)))
                        .collect(),
                )
            })
            .collect();
        let plan = Arc::new(JobPlan {
            job: MapJob::new(NUM_TASKS, &vec![MAP; NUM_MAPS.into()]),
            tasks: (0..NUM_TASKS)
                .map(|_| TaskPlan {
                    maps: encode(&maps),
                    updates: Vec::new(),
                    script: Script::RepeatedAtOnce,
                })
                .collect(),
            maps: maps
                .iter()
                .map(|(index, pairs)| {
                    (
                        (*index).into(),
                        pairs
                            .iter()
                            .map(|(key, value)| (key.clone(), 3 * value))
                            .collect(),
                    )
                })
                .collect(),
            sums: BTreeMap::new(),
            cancel_after: None,
        });
        let (job_id, state) = context.run_job(plan.clone(), 0).await?;
        assert_eq!(state, JobState::Succeeded);
        for aggregator in [0, 1, 4, 511, 1023] {
            context
                .check_map(job_id, aggregator, &plan.maps[&aggregator], None)
                .await?;
        }
        let rows: Vec<(u32, Vec<u8>, i64)> = sqlx::query_as(
            "SELECT `idx`, `k`, `n` FROM `final_unique_counts` WHERE `job_id` = ? ORDER BY `idx`, \
             `k`;",
        )
        .bind(job_id)
        .fetch_all(&context.env.pool)
        .await?;
        let expected: Vec<_> = plan
            .maps
            .iter()
            .flat_map(|(index, pairs)| {
                pairs
                    .iter()
                    .map(|(key, value)| (*index, key.clone(), *value))
            })
            .collect();
        assert_eq!(rows, expected);
        context.finish().await;
    }
    Ok(())
}

fn report(
    service: &TestService,
    job_id: JobId,
    task_index: TaskIndex,
    task_instance_id: TaskInstanceId,
    maps: Vec<u8>,
) -> impl Future<Output = JobResult> + Send + use<> {
    let service = service.clone();
    async move {
        loop {
            let result = service
                .succeed_task_instance(
                    service.session_id(),
                    job_id,
                    task_instance_id,
                    task_index,
                    output(),
                    Vec::new(),
                    Vec::new(),
                    maps.clone(),
                )
                .await;
            if !matches!(result, Err(StorageServerError::Cache(CacheError::Busy))) {
                return result;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}

/// `num_keys` keys of 8 bytes from `first_key` on, each with the value 1.
fn range(first_key: u64, num_keys: u64) -> Vec<u8> {
    let pairs = (first_key..first_key + num_keys)
        .map(|key| (key.to_be_bytes().to_vec(), 1))
        .collect();
    encode(&[(0, pairs)])
}

/// Ends a large job in little memory by a cancel or by the failure of another task, while its
/// reports wait and its first rows are stored. A small job beside it isn't disturbed.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn a_job_that_ends_badly_while_rows_are_evicted_leaves_nothing() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 40;
    const NUM_KEYS: u64 = 28_000;

    let context = Context::start(8, 0).await?;
    let env = &context.env;
    for step in [
        HookPoint::TaskSuccessAfterTcbFlip,
        HookPoint::TaskSuccessBeforeMapsApply,
        HookPoint::MapAggregator("prepare:waiting"),
        HookPoint::MapAggregator("report:waiting"),
        HookPoint::MapAggregator("writer:taken"),
        HookPoint::MapAggregator("writer:begun"),
        HookPoint::MapAggregator("writer:inserted"),
        HookPoint::MapAggregator("writer:committed"),
        HookPoint::MapAggregator("writer:stored"),
    ] {
        for (is_cancelled, with_cleanup) in [(true, false), (true, true), (false, false)] {
            let what = format!("{step:?}, cancelled: {is_cancelled}, cleanup: {with_cleanup}");
            let job_id = env
                .start_map_job(&MapJob {
                    with_cleanup,
                    ..MapJob::new(NUM_TASKS + 1, &[MAP])
                })
                .await;
            let last = env.create_instance(job_id, TaskId::Index(NUM_TASKS)).await;
            let mut reports = Vec::new();
            for task_index in 0..NUM_TASKS {
                let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
                reports.push((task_index, instance_id));
            }
            // The first hits are at the beginning of the job, a later one amid the evictions.
            let nth = 1 + usize::from(with_cleanup || !is_cancelled) * 5;
            let pause = env.hooks.arm(
                step,
                HookFilter::default(),
                HookAction::Pause,
                HookCount::Always,
            );
            for _ in 1..nth {
                pause.release();
            }
            let handles: Vec<_> = reports
                .into_iter()
                .map(|(task_index, instance_id)| {
                    let maps = range(task_index as u64 * NUM_KEYS, NUM_KEYS);
                    tokio::spawn(report(&env.service, job_id, task_index, instance_id, maps))
                })
                .collect();
            reached(&pause, nth).await;
            let small_job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;

            let start = Instant::now();
            let end = if is_cancelled {
                tokio::spawn(env.cancel(job_id))
            } else {
                tokio::spawn(env.task_failure(job_id, TaskId::Index(NUM_TASKS), last, "failure"))
            };
            if step == HookPoint::TaskSuccessAfterTcbFlip {
                // The paused reports hold the job's lock.
                tokio::time::sleep(Duration::from_millis(30)).await;
                env.hooks.release_all();
            }
            let state = end.await??;
            let expected = match (is_cancelled, with_cleanup) {
                (true, true) => JobState::CleanupReady,
                (true, false) => JobState::Cancelled,
                (false, _) => JobState::Failed,
            };
            assert_eq!(state, expected, "{what}");
            let elapsed = start.elapsed();
            assert!(elapsed < Duration::from_secs(3), "{what}: {elapsed:?}");
            drop(pause);
            for handle in handles {
                match tokio::time::timeout(TIMEOUT, handle).await?? {
                    Ok(JobState::Running)
                    | Err(StorageServerError::Cache(CacheError::StaleState(_))) => {}
                    result => panic!("{what}: unexpected result {result:?}"),
                }
            }
            wait_until_nothing_is_left(env, job_id, &what).await;
            if with_cleanup {
                let instance_id = env.create_instance(job_id, TaskId::Cleanup).await;
                assert_eq!(
                    env.cleanup_success(job_id, instance_id).await?,
                    JobState::Cancelled
                );
                wait_until_nothing_is_left(env, job_id, &what).await;
            }

            let instance_id = env.create_instance(small_job_id, TaskId::Index(0)).await;
            report(&env.service, small_job_id, 0, instance_id, range(5, 3)).await?;
            assert_eq!(
                context.wait_for_end(small_job_id).await?,
                JobState::Succeeded,
                "{what}"
            );
            let expected = (5..8_u64).map(|key| (key.to_be_bytes().to_vec(), 1));
            context
                .check_map(small_job_id, 0, &expected.collect(), None)
                .await?;
            assert!(!env.is_fatal(), "{what}");
        }
    }
    context.check_that_all_memory_is_free().await?;
    context.finish().await;
    Ok(())
}

/// Cancels a job around the transitions at its end, and lets its commit task fail.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_cancel_beside_the_last_transitions_wins_or_loses_completely() -> anyhow::Result<()> {
    let context = Context::start(8, 0).await?;
    let env = &context.env;
    let expected: Pairs = (0..50_u64)
        .map(|key| (key.to_be_bytes().to_vec(), 1))
        .collect();
    for step in [
        HookPoint::TaskSuccessBeforeOutputsCommit,
        HookPoint::JobEventAfterSubmit,
        HookPoint::CommitterRoundAfterDbWrite,
    ] {
        for with_commit in [false, true] {
            for with_cleanup in [false, true] {
                let what = format!("{step:?}, commit: {with_commit}, cleanup: {with_cleanup}");
                let job_id = env
                    .start_map_job(&MapJob {
                        with_commit,
                        with_cleanup,
                        ..MapJob::new(1, &[MAP])
                    })
                    .await;
                let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
                let pause = env.pause(step, HookFilter::job(job_id));
                report(&env.service, job_id, 0, instance_id, range(0, 50)).await?;
                reached(&pause, 1).await;
                let cancel = tokio::spawn(env.cancel(job_id));
                tokio::time::sleep(Duration::from_millis(30)).await;
                pause.release();
                let cancel = cancel.await?;
                let mut state = context.wait_for_end(job_id).await?;
                if state == JobState::CommitReady {
                    // The cancel came before the job was ready to commit.
                    panic!("{what}: the cancel had no effect: {cancel:?}");
                }
                if state == JobState::CleanupReady {
                    wait_until_nothing_is_left(env, job_id, &what).await;
                    let instance_id = env.create_instance(job_id, TaskId::Cleanup).await;
                    state = env.cleanup_success(job_id, instance_id).await?;
                }
                if state == JobState::Succeeded {
                    assert!(cancel.is_err() || cancel? == JobState::Succeeded, "{what}");
                    context.check_map(job_id, 0, &expected, None).await?;
                } else {
                    assert_eq!(state, JobState::Cancelled, "{what}");
                    wait_until_nothing_is_left(env, job_id, &what).await;
                }
                assert_eq!(env.row_state(job_id).await, state, "{what}");
                assert!(!env.is_fatal(), "{what}");
            }
        }
    }

    for is_cancelled in [false, true] {
        for with_cleanup in [false, true] {
            let what = format!("commit, cancelled: {is_cancelled}, cleanup: {with_cleanup}");
            let job_id = env
                .start_map_job(&MapJob {
                    with_commit: true,
                    with_cleanup,
                    ..MapJob::new(1, &[MAP])
                })
                .await;
            let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
            report(&env.service, job_id, 0, instance_id, range(0, 50)).await?;
            assert_eq!(context.wait_for_end(job_id).await?, JobState::CommitReady);
            let commit = env.create_instance(job_id, TaskId::Commit).await;
            assert!(matches!(
                env.read_page(
                    job_id,
                    0,
                    &AggregatorMapQuery {
                        order: PairOrder::KeyAscending,
                        limit: None,
                        after_key: None,
                        with_num_keys: false,
                    }
                )
                .await,
                Err(StorageServerError::Db(DbError::UnexpectedJobState { .. }))
            ));
            if is_cancelled {
                env.cancel(job_id).await?;
            } else {
                env.task_failure(job_id, TaskId::Commit, commit, "failure")
                    .await?;
            }
            wait_until_nothing_is_left(env, job_id, &what).await;
            if context.wait_for_end(job_id).await? == JobState::CleanupReady {
                let instance_id = env.create_instance(job_id, TaskId::Cleanup).await;
                env.cleanup_success(job_id, instance_id).await?;
            }
            wait_until_nothing_is_left(env, job_id, &what).await;
            assert_ne!(env.row_state(job_id).await, JobState::Succeeded, "{what}");
        }
    }
    context.finish().await;
    Ok(())
}

/// Stops the service at random moments, also while reports wait for memory or places, and starts it
/// again until all jobs are done.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn jobs_count_every_task_once_across_random_restarts() -> anyhow::Result<()> {
    const NUM_RESTARTS: u64 = 25;
    const NUM_JOBS: usize = 6;

    let mut random = StdRng::seed_from_u64(SEED + 9);
    let mut env = TestEnv::start_with(
        KEEPING_TASK_INSTANCES,
        MapAggregatorConfig {
            memory_limit_mib: 8,
        },
    )
    .await;
    let mut jobs = Vec::new();
    for job_index in 0..NUM_JOBS as u64 {
        let num_tasks = [3, 30][job_index as usize % 2];
        let job_id = env
            .start_map_job(&MapJob {
                with_commit: job_index % 3 == 0,
                ..MapJob::new(num_tasks, &[MAP])
            })
            .await;
        // Keys of neighbouring tasks overlap by a half.
        let num_keys = [200, 24_000][job_index as usize % 2];
        let mut truth = Pairs::new();
        for task_index in 0..num_tasks as u64 {
            let first_key = task_index * num_keys / 2;
            for key in first_key..first_key + num_keys {
                *truth.entry(key.to_be_bytes().to_vec()).or_default() += 1;
            }
        }
        jobs.push((job_id, num_tasks, num_keys, truth));
    }
    let steps = [
        None,
        None,
        Some(HookPoint::TaskSuccessBeforeMapsApply),
        Some(HookPoint::MapAggregator("prepare:waiting")),
        Some(HookPoint::MapAggregator("report:waiting")),
        Some(HookPoint::MapAggregator("writer:begun")),
        Some(HookPoint::MapAggregator("writer:committed")),
        Some(HookPoint::MapAggregator("end:begin")),
        Some(HookPoint::MapAggregator("end:drained")),
        Some(HookPoint::TaskSuccessBeforeOutputsCommit),
        Some(HookPoint::CommitterRoundAfterDbWrite),
    ];
    let mut num_unfinished_rows = 0;
    let mut num_doomed_rows = 0;
    for round in 0..=NUM_RESTARTS {
        let is_last = round == NUM_RESTARTS;
        let step = steps[random.random_range(0..steps.len())].filter(|_| !is_last);
        let hook = step.map(|step| {
            let hook = env.hooks.arm(
                step,
                HookFilter::default(),
                HookAction::Pause,
                HookCount::Always,
            );
            for _ in 0..random.random_range(0..8) {
                hook.release();
            }
            hook
        });
        let mut handles = Vec::new();
        for (job_id, num_tasks, num_keys, _) in &jobs {
            match env.service.get_job_state(*job_id).await? {
                JobState::Running => {}
                JobState::CommitReady => {
                    let instance_id = env.create_instance(*job_id, TaskId::Commit).await;
                    env.commit_success(*job_id, instance_id).await?;
                    continue;
                }
                state => {
                    assert_eq!(state, JobState::Succeeded);
                    continue;
                }
            }
            let sql = format!("SELECT COUNT(*) FROM `unique_counts` WHERE `job_id` = {job_id};");
            assert_eq!(env.count(&sql).await, 0, "round {round}, job {job_id}");
            for task_index in 0..*num_tasks {
                let instance_id = env
                    .create_instance(*job_id, TaskId::Index(task_index))
                    .await;
                let maps = range(task_index as u64 * num_keys / 2, *num_keys);
                handles.push(tokio::spawn(report(
                    &env.service,
                    *job_id,
                    task_index,
                    instance_id,
                    maps,
                )));
            }
        }
        if is_last {
            for handle in handles {
                tokio::time::timeout(TIMEOUT, handle).await???;
            }
            let start = Instant::now();
            for (job_id, _, _, truth) in &jobs {
                loop {
                    match env.service.get_job_state(*job_id).await? {
                        JobState::Succeeded => break,
                        JobState::CommitReady => {
                            let instance_id = env.create_instance(*job_id, TaskId::Commit).await;
                            env.commit_success(*job_id, instance_id).await?;
                        }
                        state => assert_eq!(state, JobState::Running),
                    }
                    assert!(start.elapsed() < TIMEOUT);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let rows: Vec<(Vec<u8>, String)> = sqlx::query_as(
                    "SELECT `k`, CAST(SUM(`n`) AS CHAR) FROM `final_unique_counts` WHERE `job_id` \
                     = ? AND `idx` = 0 GROUP BY `k` ORDER BY `k`;",
                )
                .bind(job_id)
                .fetch_all(&env.pool)
                .await?;
                let expected: Vec<_> = truth
                    .iter()
                    .map(|(key, value)| (key.clone(), value.to_string()))
                    .collect();
                assert!(rows == expected, "job {job_id} differs");
            }
            break;
        }
        let delay = [2_000, 50_000, 600_000][random.random_range(0..3)];
        tokio::time::sleep(Duration::from_micros(random.random_range(0..delay))).await;
        assert!(!env.is_fatal(), "round {round}, {step:?}");
        if hook.is_some() && random.random_bool(0.5) {
            // Steps that are paused end with the service instead of going on.
            env.runtime.get_shutdown_handle().shut_down_gracefully();
        }
        let doomed_id = if hook.is_none() {
            let doomed_id = env.start_map_job(&MapJob::new(9, &[MAP])).await;
            let last = env.create_instance(doomed_id, TaskId::Index(8)).await;
            for task_index in 0..8 {
                let instance_id = env
                    .create_instance(doomed_id, TaskId::Index(task_index))
                    .await;
                let maps = range(task_index as u64 * 28_000, 28_000);
                report(&env.service, doomed_id, task_index, instance_id, maps).await?;
            }
            let sql = format!("SELECT COUNT(*) FROM `unique_counts` WHERE `job_id` = {doomed_id};");
            num_doomed_rows += env.count(&sql).await;
            if random.random_bool(0.5) {
                env.cancel(doomed_id).await?;
            } else {
                env.task_failure(doomed_id, TaskId::Index(8), last, "failure")
                    .await?;
            }
            Some(doomed_id)
        } else {
            None
        };
        let start = Instant::now();
        let stopped = env.stop().await;
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "round {round}, {step:?}: the stop took {:?}",
            start.elapsed()
        );
        drop(hook);
        for handle in handles {
            // Nobody may wait for an answer that never comes.
            let result = tokio::time::timeout(Duration::from_secs(5), handle).await??;
            assert!(
                matches!(
                    result,
                    Ok(JobState::Running)
                        | Err(StorageServerError::Stopping(_) | StorageServerError::Cache(_))
                ),
                "round {round}, {step:?}: {result:?}"
            );
        }
        let num_rows: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM `unique_counts` u JOIN `jobs` j ON j.`id` = u.`job_id` WHERE \
             j.`state` = 'Running';",
        )
        .fetch_one(&stopped.pool)
        .await?;
        num_unfinished_rows += num_rows;
        env = stopped.start(TestHooks::default()).await;
        if let Some(doomed_id) = doomed_id {
            wait_until_nothing_is_left(&env, doomed_id, &format!("round {round}")).await;
        }
    }
    println!(
        "{num_unfinished_rows} rows of running jobs at the restarts, {num_doomed_rows} of doomed \
         ones before"
    );
    assert!(num_unfinished_rows > 0 && num_doomed_rows > 0);
    env.finish().await;
    Ok(())
}

/// The execution manager of a report that waits for memory dies, and the task runs elsewhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_report_of_a_dead_execution_manager_does_not_count_after_its_wait() -> anyhow::Result<()>
{
    const LARGE: u64 = 28_000;

    let env = Arc::new(
        TestEnv::start_with(
            TaskInstancePoolConfig {
                execution_manager_stale_cutoff_sec: 2,
                gc_interval_sec: 1,
                ..TaskInstancePoolConfig::default()
            },
            MapAggregatorConfig {
                memory_limit_mib: 8,
            },
        )
        .await,
    );
    let heartbeats = {
        let (service, id) = (env.service.clone(), env.execution_manager_id);
        tokio::spawn(async move {
            while service.update_execution_manager_heartbeat(id).await.is_ok() {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        })
    };
    let blocking_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    let pause = env.pause(
        HookPoint::TaskSuccessBeforeMapsApply,
        HookFilter::job(blocking_id),
    );
    let instance_id = env.create_instance(blocking_id, TaskId::Index(0)).await;
    let blocking = tokio::spawn(report(
        &env.service,
        blocking_id,
        0,
        instance_id,
        range(0, LARGE),
    ));
    reached(&pause, 1).await;

    let job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    assert_eq!(env.poll_ready_tasks(job_id, 1).await, [0]);
    let dying_id = env
        .service
        .register_execution_manager(IpAddr::from([127, 0, 0, 2]), None)
        .await?
        .0;
    let old = env
        .service
        .create_task_instance(env.service.session_id(), job_id, TaskId::Index(0), dying_id)
        .await?
        .task_instance_id;
    let waiting = env.observe(
        HookPoint::MapAggregator("prepare:waiting"),
        HookFilter::default(),
    );
    let old_report = tokio::spawn(report(&env.service, job_id, 0, old, range(0, LARGE)));
    reached(&waiting, 1).await;
    assert_eq!(env.poll_ready_tasks(job_id, 1).await, [0]);
    assert!(!old_report.is_finished());
    let new = env.create_instance(job_id, TaskId::Index(0)).await;
    report(&env.service, job_id, 0, new, range(7, 2)).await?;
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    pause.release();
    blocking.await??;
    let result = tokio::time::timeout(Duration::from_secs(10), old_report).await??;
    assert!(
        matches!(
            result,
            Err(StorageServerError::Cache(CacheError::StaleState(_)))
        ),
        "{result:?}"
    );
    env.wait_for_job_state(blocking_id, JobState::Succeeded)
        .await;
    for (job_id, expected) in [(job_id, 2), (blocking_id, i64::try_from(LARGE)?)] {
        let sql = format!(
            "SELECT CAST(SUM(`n`) AS SIGNED) FROM `final_unique_counts` WHERE `job_id` = {job_id};"
        );
        assert_eq!(env.count(&sql).await, expected);
        let sql = format!("SELECT COUNT(*) FROM `final_unique_counts` WHERE `job_id` = {job_id};");
        assert_eq!(env.count(&sql).await, expected);
    }
    heartbeats.abort();
    let _ = heartbeats.await;
    drop((pause, waiting));
    assert!(!env.is_fatal());
    Arc::into_inner(env)
        .expect("nothing should use the environment any more")
        .finish()
        .await;
    Ok(())
}

/// The storage service behind a bad connection: some reports don't arrive, and the answers to
/// others are lost before or after storage is done with them.
#[derive(Clone)]
struct LossyService {
    inner: ServiceGrpc,
    num_losses: Arc<std::sync::atomic::AtomicUsize>,
}

type ServiceGrpc = GrpcServiceState<
    spider_storage::inbound_queue::InboundQueueSenderHandle,
    spider_storage::db::MariaDbStorageConnector,
    spider_storage::task_instance_pool::TaskInstancePoolHandle,
>;

#[async_trait]
impl TaskInstanceManagementService for LossyService {
    type HoldTaskInstanceStream =
        <ServiceGrpc as TaskInstanceManagementService>::HoldTaskInstanceStream;

    async fn register_task_instance(
        &self,
        request: Request<storage::RegisterTaskInstanceRequest>,
    ) -> Result<Response<storage::RegisterTaskInstanceResponse>, Status> {
        self.inner.register_task_instance(request).await
    }

    async fn hold_task_instance(
        &self,
        request: Request<tonic::Streaming<storage::HoldTaskInstanceRequest>>,
    ) -> Result<Response<Self::HoldTaskInstanceStream>, Status> {
        let kind = rand::random_range(0..5);
        if kind < 2 {
            self.num_losses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match kind {
            0 => {}
            1 => {
                let _ = self.inner.hold_task_instance(request).await;
            }
            _ => return self.inner.hold_task_instance(request).await,
        }
        Err(Status::unavailable("the connection is lost"))
    }

    async fn report_task_success(
        &self,
        request: Request<storage::ReportTaskSuccessRequest>,
    ) -> Result<Response<common::Void>, Status> {
        let kind = rand::random_range(0..5);
        if kind < 3 {
            self.num_losses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match kind {
            0 => {}
            1 => {
                let _ = self.inner.report_task_success(request).await;
            }
            2 => {
                let inner = self.inner.clone();
                tokio::spawn(async move { inner.report_task_success(request).await });
            }
            _ => return self.inner.report_task_success(request).await,
        }
        Err(Status::unavailable("the connection is lost"))
    }

    async fn report_task_failure(
        &self,
        request: Request<storage::ReportTaskFailureRequest>,
    ) -> Result<Response<common::Void>, Status> {
        self.inner.report_task_failure(request).await
    }
}

/// Real tasks in four real execution managers that lose answers: several maps and numbers per task,
/// maps of nearly 10 MiB, and a task that panics after it added its map.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
#[allow(clippy::too_many_lines)]
async fn maps_and_numbers_of_real_tasks_count_once_over_a_bad_connection() -> anyhow::Result<()> {
    const NUM_EXECUTION_MANAGERS: usize = 4;
    const NUM_SMALL_TASKS: i64 = 40;
    const NUM_LARGE_TASKS: i64 = 4;
    const NUM_LARGE_KEYS: i64 = 95_000;
    const KEY_SIZE: i64 = 100;

    let env = TestEnv::start_with(
        TaskInstancePoolConfig::default(),
        MapAggregatorConfig {
            memory_limit_mib: 160,
        },
    )
    .await;
    let marker = std::env::temp_dir().join(format!("spider-marker-{}", rand::random::<u64>()));
    let int64 = || DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
    let bytes = || DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());
    let ids = [0, 1, 2, 3].map(AggregatorId::new);
    let mut graph = SubmittedTaskGraph::new(None, None)?;
    for descriptor in [MAP, SUM, MAP, MAP] {
        graph.insert_aggregator(descriptor)?;
    }
    let mut insert_task = |task_func: &str, inputs| {
        graph.insert_task(TaskDescriptor {
            tdl_context: TdlContext {
                package: PACKAGE_NAME.to_owned(),
                task_func: task_func.to_owned(),
            },
            execution_policy: Some(ExecutionPolicy {
                max_num_retry: 1,
                ..ExecutionPolicy::default()
            }),
            inputs,
            outputs: Vec::new(),
            input_sources: None,
            wait_for: Vec::new(),
        })
    };
    let mut inputs = TaskGraphInputBuilder::new();
    let mut expected = [Pairs::new(), Pairs::new()];
    let mut expected_sum = 0;
    for task in 0..NUM_SMALL_TASKS {
        let first: Vec<(String, i64)> = (0..task % 7)
            .map(|index| (format!("it's \\ {}", index * task % 5), index - 2))
            .collect();
        let second = vec![(format!("ä{}", task % 3), 0), (String::new(), 1)];
        for (map, pairs) in expected.iter_mut().zip([&first, &second]) {
            for (key, value) in pairs {
                *map.entry(key.clone().into_bytes()).or_default() += value;
            }
        }
        expected_sum += task;
        insert_task("add_maps_and_updates", vec![bytes(), bytes(), bytes()])?;
        inputs.append_task_input(&[(ids[0], first), (ids[2], second)])?;
        inputs.append_task_input(&[(ids[1], AggregatorUpdateValue::Int64(task))])?;
        let marker = (task == 17).then(|| marker.to_str().expect("the path should be UTF-8"));
        inputs.append_task_input(&marker.unwrap_or(""))?;
    }
    let mut expected_large = Pairs::new();
    for task in 0..NUM_LARGE_TASKS {
        insert_task(
            "add_generated_map",
            vec![bytes(), int64(), int64(), int64(), int64()],
        )?;
        let first_key = task * NUM_LARGE_KEYS / 2;
        inputs.append_task_input(&ids[3])?;
        for number in [first_key, NUM_LARGE_KEYS, KEY_SIZE, task - 1] {
            inputs.append_task_input(&number)?;
        }
        for index in first_key..first_key + NUM_LARGE_KEYS {
            *expected_large
                .entry(format!("{index:0100}").into_bytes())
                .or_default() += task - 1;
        }
    }
    let job_id = env.register_job(&graph, &inputs.build()).await;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
    let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
    let lossy = LossyService {
        inner: grpc.clone(),
        num_losses: Arc::default(),
    };
    let server = tokio::spawn(
        Server::builder()
            .add_service(
                TaskInstanceManagementServiceServer::new(lossy.clone())
                    .max_decoding_message_size(MAX_TASK_INSTANCE_MESSAGE_SIZE),
            )
            .add_service(ExecutionManagerLivenessServiceServer::new(grpc))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    let mut execution_managers = Vec::new();
    for _ in 0..NUM_EXECUTION_MANAGERS {
        let (execution_manager, shutdown_handle) = Runtime::create(
            ServiceScheduler {
                service: env.service.clone(),
                id: SchedulerId::random(),
            },
            GrpcStorageClient::connect(endpoint.clone(), NonZeroUsize::MIN).await?,
            GrpcLivenessClient::connect(endpoint.clone(), NonZeroUsize::MIN).await?,
            RuntimeConfig {
                heartbeat_interval: Duration::from_secs(1),
                scheduler_heartbeat_interval: Duration::from_secs(1),
                scheduler_poll_wait_ms: 1000,
                next_task_max_wait: Duration::from_millis(50),
                num_executors: num_executors(),
                executor_binary_path: task_executor_bin(),
                package_dir: tdl_package_dir(),
                max_log_line_bytes: NonZeroUsize::MIN.saturating_add(64 * 1024),
                inherited_env: Vec::new(),
                resource_group_credentials: None,
            },
        )
        .await?;
        execution_managers.push((tokio::spawn(execution_manager.run()), shutdown_handle));
    }
    env.service.start_job(job_id).await?;
    let start = Instant::now();
    let state = loop {
        let state = env.service.get_job_state(job_id).await?;
        if state.is_terminal() {
            break state;
        }
        assert!(start.elapsed() < TIMEOUT, "the job hangs in {state:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    for (execution_manager, shutdown_handle) in execution_managers {
        shutdown_handle.shut_down_gracefully();
        execution_manager.await??;
    }
    server.abort();
    let _ = server.await;
    let num_losses = lossy.num_losses.load(std::sync::atomic::Ordering::Relaxed);
    println!("{num_losses} losses, done after {:?}", start.elapsed());
    assert!(num_losses > 10);
    assert!(
        std::fs::remove_file(&marker).is_ok(),
        "the first instance should have panicked"
    );
    assert_eq!(
        state,
        JobState::Succeeded,
        "{:?}",
        env.tree_errors(job_id).await
    );

    let values = env.service.get_job_aggregator_values(job_id).await?;
    assert_eq!(values[1].1, AggregatorValue::Int64(expected_sum));
    let grpc = Grpc::serve(&env).await?;
    let context = Arc::new(Context {
        env,
        grpc,
        keys: Vec::new(),
    });
    context.check_map(job_id, 0, &expected[0], Some(2)).await?;
    context.check_map(job_id, 2, &expected[1], None).await?;
    context.check_map(job_id, 3, &expected_large, None).await?;
    context.finish().await;
    Ok(())
}
