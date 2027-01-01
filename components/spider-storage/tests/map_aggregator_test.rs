//! Aggregators that add up maps, on `MariaDB`: from the reports of tasks to the final pairs.

use std::collections::BTreeMap;
use std::time::Duration;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorMaps;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskIndex;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::task::aggregator_map::shorten;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::io::TaskOutputsSerializer;
use spider_proto_rust::storage;
use spider_proto_rust::storage::JobOrchestrationService;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::StaleStateError;
use spider_storage::db::DbError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::job_submission::ChildJobSubmission;
use spider_storage::job_submission::CompressedJobSubmission;
use spider_storage::limits::MAX_REPORT_OUTPUTS_SIZE;
use spider_storage::state::MapAggregatorConfig;
use spider_storage::state::StorageServerError;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;
use tonic::Code;

use crate::runtime_infra::JobResult;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::assert_job_result;
use crate::runtime_infra::assert_stale;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;
use crate::task_graph_builder::incompressible;

pub const MAP: AggregatorDescriptor = AggregatorDescriptor::map_sum(MapResult::AllPairs);
pub const SUM: AggregatorDescriptor = AggregatorDescriptor {
    operation: AggregatorOperation::Sum,
    value_type: AggregatorValueType::Int64,
};

pub const TIMEOUT: Duration = Duration::from_secs(20);

pub type Pairs = BTreeMap<Vec<u8>, i64>;

/// A job of tasks that each take and return one byte-typed value.
#[derive(Clone)]
pub struct MapJob {
    pub num_ancestor_aggregators: u32,
    pub aggregators: Vec<AggregatorDescriptor>,
    pub num_tasks: usize,

    /// Whether the last task waits for the first one.
    pub is_last_task_dependent: bool,

    pub with_commit: bool,
    pub with_cleanup: bool,
    pub execution_policy: ExecutionPolicy,
}

impl MapJob {
    pub fn new(num_tasks: usize, aggregators: &[AggregatorDescriptor]) -> Self {
        Self {
            num_ancestor_aggregators: 0,
            aggregators: aggregators.to_vec(),
            num_tasks,
            is_last_task_dependent: false,
            with_commit: false,
            with_cleanup: false,
            execution_policy: ExecutionPolicy::default(),
        }
    }

    pub fn build(&self) -> (SubmittedTaskGraph, TaskGraphInput) {
        let tdl_context = |task_func: &str| TdlContext {
            package: "test".to_owned(),
            task_func: task_func.to_owned(),
        };
        let termination_task = |task_func: &str| TerminationTaskDescriptor {
            tdl_context: tdl_context(task_func),
            execution_policy: None,
        };
        let mut graph = SubmittedTaskGraph::new_child(
            AggregatorId::new(self.num_ancestor_aggregators),
            self.with_commit.then(|| termination_task("commit")),
            self.with_cleanup.then(|| termination_task("cleanup")),
        )
        .expect("task graph creation should succeed");
        for descriptor in &self.aggregators {
            graph
                .insert_aggregator(*descriptor)
                .expect("aggregator insertion should succeed");
        }
        let mut inputs = TaskGraphInputBuilder::new();
        let bytes = vec![DataTypeDescriptor::Value(ValueTypeDescriptor::bytes())];
        for task_index in 0..self.num_tasks {
            let is_dependent = self.is_last_task_dependent && task_index + 1 == self.num_tasks;
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: tdl_context("task"),
                    execution_policy: Some(self.execution_policy.clone()),
                    inputs: bytes.clone(),
                    outputs: bytes.clone(),
                    input_sources: None,
                    wait_for: if is_dependent { vec![0] } else { Vec::new() },
                })
                .expect("task insertion should succeed");
            inputs
                .append_task_input(&[0u8; 4])
                .expect("task input appending should succeed");
        }
        (graph, inputs.build())
    }

    pub fn child(&self) -> ChildJobSubmission {
        let (graph, inputs) = self.build();
        CompressedJobSubmission {
            compressed_serialized_task_graph: compress_task_graph(&graph)
                .expect("task graph compression should succeed"),
            compressed_serialized_job_inputs: compress_job_inputs(&inputs)
                .expect("input compression should succeed"),
        }
        .into()
    }
}

/// What a task reports besides its output.
#[derive(Clone, Default)]
pub struct Report {
    pub maps: Vec<u8>,
    pub updates: Vec<u8>,
    pub children: Vec<ChildJobSubmission>,
    pub output: Vec<u8>,
}

impl Report {
    pub fn of(maps: &[(u32, &[(&[u8], i64)])]) -> Self {
        let mut serialized_maps = AggregatorMaps::default();
        for (aggregator, pairs) in maps {
            let mut map = AggregatorMap::new();
            for (key, value) in *pairs {
                map.add(key, *value).expect("the value should fit");
            }
            serialized_maps
                .set(AggregatorId::new(*aggregator), map)
                .expect("the map should be accepted");
        }
        Self {
            maps: serialized_maps.to_bytes(),
            ..Self::default()
        }
    }

    /// # Returns
    ///
    /// A report of `num_keys` keys of 8 bytes from `first_key` on, each with the value 1.
    pub fn of_range(aggregator: u32, first_key: u64, num_keys: u64) -> Self {
        let keys: Vec<_> = (first_key..first_key + num_keys)
            .map(u64::to_be_bytes)
            .collect();
        let pairs: Vec<_> = keys.iter().map(|key| (&key[..], 1)).collect();
        Self::of(&[(aggregator, &pairs)])
    }
}

impl TestEnv {
    pub async fn start_with_map_memory(memory_limit_mib: usize) -> Self {
        Self::start_with(
            TaskInstancePoolConfig::default(),
            MapAggregatorConfig { memory_limit_mib },
        )
        .await
    }

    pub async fn start_map_job(&self, job: &MapJob) -> JobId {
        let (graph, inputs) = job.build();
        let job_id = self.register_job(&graph, &inputs).await;
        self.service
            .start_job(job_id)
            .await
            .expect("the job should start");
        job_id
    }

    pub fn report_maps(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        task_instance_id: TaskInstanceId,
        report: Report,
    ) -> impl Future<Output = JobResult> + Send + use<> {
        let service = self.service.clone();
        async move {
            service
                .succeed_task_instance(
                    service.session_id(),
                    job_id,
                    task_instance_id,
                    task_index,
                    TaskOutputsSerializer::from_tuple(&(report.output,))
                        .expect("output serialization should succeed"),
                    report.children,
                    report.updates,
                    report.maps,
                )
                .await
        }
    }

    /// Reports again as long as there is no memory for the report.
    pub fn report_maps_until_answered(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        task_instance_id: TaskInstanceId,
        report: Report,
    ) -> impl Future<Output = JobResult> + Send + use<> {
        let service = self.service.clone();
        async move {
            loop {
                let report = report.clone();
                let result = service
                    .succeed_task_instance(
                        service.session_id(),
                        job_id,
                        task_instance_id,
                        task_index,
                        TaskOutputsSerializer::from_tuple(&(report.output,))
                            .expect("output serialization should succeed"),
                        report.children,
                        report.updates,
                        report.maps,
                    )
                    .await;
                let Err(StorageServerError::Cache(CacheError::Busy)) = result else {
                    return result;
                };
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    }

    pub async fn run_map_task(&self, job_id: JobId, task_index: TaskIndex, report: &Report) {
        let instance_id = self.create_instance(job_id, TaskId::Index(task_index)).await;
        let result = self
            .report_maps(job_id, task_index, instance_id, report.clone())
            .await;
        assert_job_result(&result, JobState::Running, "a report of a job with maps");
    }

    pub async fn read_page(
        &self,
        job_id: JobId,
        aggregator: u32,
        query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, StorageServerError> {
        self.service
            .get_job_aggregator_map(job_id, AggregatorId::new(aggregator), query)
            .await
    }

    /// Reads a whole map page by page, and compares it with the rows of the view.
    pub async fn final_pairs(&self, job_id: JobId, aggregator: u32, position: u16) -> Pairs {
        let mut pairs = Vec::new();
        let mut query = all_keys();
        query.with_num_keys = true;
        let mut num_keys = None;
        loop {
            let page = self
                .read_page(job_id, aggregator, &query)
                .await
                .expect("the page should be readable");
            num_keys = num_keys.or(page.num_keys);
            query.with_num_keys = false;
            pairs.extend(page.pairs);
            if page.next_after_key.is_none() {
                break;
            }
            query.after_key = page.next_after_key;
        }
        assert!(pairs.is_sorted_by(|a, b| a.0 < b.0));
        assert_eq!(num_keys, Some(pairs.len() as u64));
        let view: Vec<(Vec<u8>, String)> = sqlx::query_as(
            "SELECT `k`, CAST(SUM(`n`) AS CHAR) FROM `final_unique_counts` WHERE `job_id` = ? AND \
             `idx` = ? GROUP BY `k` ORDER BY `k`;",
        )
        .bind(job_id)
        .bind(position)
        .fetch_all(&self.pool)
        .await
        .expect("the view should be readable");
        assert_eq!(
            view,
            pairs
                .iter()
                .map(|(key, value)| (key.clone(), value.to_string()))
                .collect::<Vec<_>>()
        );
        pairs.into_iter().collect()
    }

    pub async fn count(&self, sql: &str) -> i64 {
        sqlx::query_scalar(sql)
            .fetch_one(&self.pool)
            .await
            .expect("the count should be readable")
    }

    pub async fn num_rows(&self) -> i64 {
        self.count("SELECT COUNT(*) FROM `unique_counts`;").await
    }

    pub async fn wait_until_no_rows(&self, what: &str) {
        let start = Instant::now();
        while self.num_rows().await != 0 {
            assert!(start.elapsed() < TIMEOUT, "{what}: rows are left");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

pub fn all_keys() -> AggregatorMapQuery {
    AggregatorMapQuery {
        order: PairOrder::KeyAscending,
        limit: None,
        after_key: None,
        with_num_keys: false,
    }
}

pub fn pairs(pairs: &[(&[u8], i64)]) -> Pairs {
    pairs.iter().map(|(key, value)| (key.to_vec(), *value)).collect()
}

pub fn range(first_key: u64, num_keys: u64) -> Pairs {
    (first_key..first_key + num_keys)
        .map(|key| (key.to_be_bytes().to_vec(), 1))
        .collect()
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn maps_and_numbers_of_all_tasks_are_added_up_and_can_be_read() -> anyhow::Result<()> {
    let long_key = vec![b'x'; 5000];
    let env = TestEnv::start().await;
    for with_commit in [false, true] {
        let job_id = env
            .start_map_job(&MapJob {
                is_last_task_dependent: true,
                with_commit,
                ..MapJob::new(4, &[MAP, SUM, MAP, MAP])
            })
            .await;
        let mut updates = AggregatorUpdates::default();
        updates.set(AggregatorId::new(1), AggregatorUpdateValue::Int64(7));
        let first = Report {
            updates: updates.to_bytes(),
            ..Report::of(&[
                (0, &[(b"a", 1), (b"zero", 0), (b"", 5), (b"same", 3)]),
                (2, &[(b"\x00\xff'\\", -4), (&long_key, 9)]),
            ])
        };
        env.run_map_task(job_id, 0, &first).await;
        env.run_map_task(job_id, 1, &Report::of(&[(0, &[(b"a", 2), (b"b", 3)])]))
            .await;
        env.run_map_task(job_id, 2, &Report::of(&[(2, &[(b"\x00\xff'\\", 1)]), (0, &[])]))
            .await;
        assert_eq!(env.service.get_job_state(job_id).await?, JobState::Running);
        for aggregator in [0, 1, 9] {
            assert!(matches!(
                env.read_page(job_id, aggregator, &all_keys()).await,
                Err(StorageServerError::Db(DbError::UnexpectedJobState { .. }))
            ));
        }
        env.run_map_task(job_id, 3, &Report::default()).await;
        if with_commit {
            env.wait_for_job_state(job_id, JobState::CommitReady).await;
            assert_eq!(env.num_rows().await, 7 + 7);
            assert_eq!(
                env.count("SELECT COUNT(*) FROM `aggregators` WHERE `is_final`;")
                    .await,
                3
            );
            env.poll_commit_ready_task(job_id).await;
            let instance_id = env.create_instance(job_id, TaskId::Commit).await;
            env.commit_success(job_id, instance_id).await?;
        }
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        assert_eq!(
            env.final_pairs(job_id, 0, 0).await,
            pairs(&[(b"a", 3), (b"zero", 0), (b"", 5), (b"same", 3), (b"b", 3)])
        );
        assert_eq!(
            env.final_pairs(job_id, 2, 2).await,
            pairs(&[(b"\x00\xff'\\", -3), (&shorten(&long_key), 9)])
        );
        assert_eq!(env.final_pairs(job_id, 3, 3).await, Pairs::new());
        assert_eq!(
            env.service.get_job_aggregator_values(job_id).await?,
            (0..)
                .map(AggregatorId::new)
                .zip([
                    AggregatorValue::Null,
                    AggregatorValue::Int64(7),
                    AggregatorValue::Null,
                    AggregatorValue::Null,
                ])
                .collect::<Vec<_>>()
        );
        let rows: Vec<(u16, String, String, bool)> = sqlx::query_as(
            "SELECT `idx`, `operation`, `value_type`, `is_final` FROM `aggregators` WHERE \
             `job_id` = ? ORDER BY `idx`;",
        )
        .bind(job_id)
        .fetch_all(&env.pool)
        .await?;
        assert_eq!(
            rows,
            [0, 2, 3].map(|position| (position, "map_sum".into(), "int64".into(), true))
        );

        for (limit, expected, with_num_keys) in [
            (0, vec![], true),
            (1, vec![(b"".to_vec(), 5)], false),
            (
                4,
                vec![
                    (b"".to_vec(), 5),
                    (b"a".to_vec(), 3),
                    (b"b".to_vec(), 3),
                    (b"same".to_vec(), 3),
                ],
                true,
            ),
        ] {
            let query = AggregatorMapQuery {
                order: PairOrder::ValueDescending,
                limit: Some(limit),
                after_key: None,
                with_num_keys,
            };
            let page = env.read_page(job_id, 0, &query).await?;
            assert_eq!(
                page,
                AggregatorMapPage {
                    pairs: expected,
                    next_after_key: None,
                    num_keys: with_num_keys.then_some(5),
                }
            );
        }
        let query = AggregatorMapQuery {
            limit: Some(2),
            after_key: Some(Vec::new()),
            ..all_keys()
        };
        let page = env.read_page(job_id, 0, &query).await?;
        assert_eq!(page.pairs, [(b"a".to_vec(), 3), (b"b".to_vec(), 3)]);
        assert_eq!(page.next_after_key, Some(b"b".to_vec()));
        for aggregator in [1, 4, u32::MAX] {
            assert!(matches!(
                env.read_page(job_id, aggregator, &all_keys()).await,
                Err(StorageServerError::BadRequest(_))
            ));
        }
    }
    env.finish().await;
    Ok(())
}

/// Reports of many jobs at once, with second instances, repeated reports and failed instances, in
/// little memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn every_task_counts_once_among_concurrent_reports() -> anyhow::Result<()> {
    const NUM_JOBS: usize = 12;
    const NUM_TASKS: usize = 24;

    for memory_limit_mib in [8, 512] {
        let env = TestEnv::start_with_map_memory(memory_limit_mib).await;
        let mut jobs = Vec::new();
        let mut reports = Vec::new();
        for job_index in 0..NUM_JOBS {
            let mut random = StdRng::seed_from_u64(job_index as u64);
            let job_id = env
                .start_map_job(&MapJob {
                    execution_policy: ExecutionPolicy {
                        max_num_instances: 2,
                        max_num_retry: 1,
                        ..ExecutionPolicy::default()
                    },
                    ..MapJob::new(NUM_TASKS, &[MAP, MAP])
                })
                .await;
            let mut truth = [Pairs::new(), Pairs::new()];
            for task_index in 0..NUM_TASKS {
                let mut maps = Vec::new();
                for (aggregator, total) in (0..).zip(&mut truth) {
                    let num_keys = [0, 5, 400][random.random_range(0..3)];
                    let num_all_keys = [10, 100_000][job_index % 2];
                    let map: Pairs = (0..num_keys)
                        .map(|_| {
                            let key = random.random_range(0..num_all_keys);
                            let value = random.random_range(-1000..1000);
                            (format!("a longer key {key}").into_bytes(), value)
                        })
                        .collect();
                    for (key, value) in &map {
                        *total.entry(key.clone()).or_default() += value;
                    }
                    maps.push((aggregator, map));
                }
                let borrowed: Vec<Vec<_>> = maps
                    .iter()
                    .map(|(_, map)| map.iter().map(|(key, value)| (&key[..], *value)).collect())
                    .collect();
                let report =
                    Report::of(&[(0, borrowed[0].as_slice()), (1, borrowed[1].as_slice())]);
                let first = env.create_instance(job_id, TaskId::Index(task_index)).await;
                let second = env.create_instance(job_id, TaskId::Index(task_index)).await;
                let instances = if task_index % 5 == 0 {
                    env.task_failure(job_id, TaskId::Index(task_index), first, "failure")
                        .await?;
                    vec![second, second]
                } else {
                    vec![first, second, first]
                };
                let mut attempts = Vec::new();
                for instance_id in instances {
                    attempts.push((instance_id, report.clone()));
                }
                reports.push((job_id, task_index, attempts));
            }
            jobs.push((job_id, truth));
        }
        let mut handles = Vec::new();
        for (job_id, task_index, attempts) in reports {
            let attempts: Vec<_> = attempts
                .into_iter()
                .map(|(instance_id, report)| {
                    let new_attempt = {
                        let service = env.service.clone();
                        move || {
                            let (service, report) = (service.clone(), report.clone());
                            async move {
                                service
                                    .succeed_task_instance(
                                        service.session_id(),
                                        job_id,
                                        instance_id,
                                        task_index,
                                        TaskOutputsSerializer::from_tuple(&(report.output,))
                                            .expect("output serialization should succeed"),
                                        Vec::new(),
                                        Vec::new(),
                                        report.maps,
                                    )
                                    .await
                            }
                        }
                    };
                    tokio::spawn(async move {
                        loop {
                            match new_attempt().await {
                                Err(StorageServerError::Cache(CacheError::Busy)) => {
                                    tokio::time::sleep(Duration::from_millis(1)).await;
                                }
                                result => break result,
                            }
                        }
                    })
                })
                .collect();
            handles.push(tokio::spawn(async move {
                let mut num_successes = 0;
                for attempt in attempts {
                    match attempt.await.expect("the report should not panic") {
                        Ok(_) => num_successes += 1,
                        Err(StorageServerError::Cache(CacheError::StaleState(_))) => {}
                        Err(error) => panic!("unexpected error {error:?}"),
                    }
                }
                assert_eq!(num_successes, 1);
            }));
        }
        for handle in handles {
            tokio::time::timeout(Duration::from_secs(120), handle).await??;
        }
        for (job_id, truth) in jobs {
            env.wait_for_job_state(job_id, JobState::Succeeded).await;
            for (aggregator, expected) in (0..).zip(truth) {
                let position = u16::try_from(aggregator)?;
                assert_eq!(
                    env.final_pairs(job_id, aggregator, position).await,
                    expected
                );
            }
        }
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_rejected_report_changes_nothing_and_uses_up_a_retry() -> anyhow::Result<()> {
    let good = Report::of(&[(0, &[(b"a", 1)])]);
    let largest: &[(&[u8], i64)] = &[(b"a", i64::MAX)];
    let mut truncated = good.clone();
    truncated.maps.pop();
    let mut twice = Report::of(&[(0, &[]), (2, &[])]);
    twice.maps[8] = 0;
    let unknown_after_good = Report::of(&[(0, &[(b"a", 1)]), (3, &[(b"a", 1)])]);
    let overflow_after_good = Report::of(&[(0, &[(b"b", 1)]), (2, largest)]);

    let env = TestEnv::start().await;
    for (what, report, message) in [
        (
            "a map for a number",
            Report::of(&[(0, &[(b"a", 1)]), (1, &[(b"a", 1)])]),
            "adds a map to aggregator 1, but the aggregator is Sum",
        ),
        ("an unknown aggregator", unknown_after_good, "unknown or repeated map"),
        ("a truncated frame", truncated, "truncated"),
        ("the same aggregator twice", twice, "unknown or repeated map"),
        ("an overflow", overflow_after_good, "reach 2^63"),
        (
            "too large maps",
            Report {
                maps: vec![0; 10 * 1024 * 1024 + 1],
                ..Report::default()
            },
            "exceed the limit",
        ),
    ] {
        for max_num_retry in [0, 1] {
            let job_id = env
                .start_map_job(&MapJob {
                    execution_policy: ExecutionPolicy {
                        max_num_retry,
                        ..ExecutionPolicy::default()
                    },
                    ..MapJob::new(2, &[MAP, SUM, MAP])
                })
                .await;
            env.run_map_task(job_id, 0, &Report::of(&[(2, &[(b"c", 1)])]))
                .await;
            let instance_id = env.create_instance(job_id, TaskId::Index(1)).await;
            let result = env.report_maps(job_id, 1, instance_id, report.clone()).await;
            if max_num_retry == 0 {
                assert_job_result(&result, JobState::Failed, what);
                let error = &env.tree_errors(job_id).await[&job_id];
                assert!(error.contains(message), "{what}: {error}");
                continue;
            }
            assert_job_result(&result, JobState::Running, what);
            env.run_map_task(job_id, 1, &good).await;
            env.wait_for_job_state(job_id, JobState::Succeeded).await;
            assert_eq!(env.final_pairs(job_id, 0, 0).await, pairs(&[(b"a", 1)]), "{what}");
            assert_eq!(env.final_pairs(job_id, 2, 2).await, pairs(&[(b"c", 1)]), "{what}");
        }
    }

    let job_id = env.start_map_job(&MapJob::new(1, &[SUM])).await;
    let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
    let result = env.report_maps(job_id, 0, instance_id, good).await;
    assert_job_result(&result, JobState::Failed, "a job without maps");
    let error = &env.tree_errors(job_id).await[&job_id];
    assert!(error.contains("can't use aggregators of maps"), "{error}");
    env.finish().await;
    Ok(())
}

/// Cancels a job while its last report, its end or the writer is at each step.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cancelled_job_leaves_nothing_behind() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    for step in [
        HookPoint::TaskSuccessBeforeMapsApply,
        HookPoint::MapAggregator("end:begin"),
        HookPoint::MapAggregator("end:drained"),
        HookPoint::MapAggregator("writer:taken"),
        HookPoint::MapAggregator("writer:begun"),
        HookPoint::MapAggregator("writer:inserted"),
        HookPoint::MapAggregator("writer:committed"),
        HookPoint::TaskSuccessBeforeOutputsCommit,
    ] {
        for with_cleanup in [false, true] {
            let what = format!("{step:?}, cleanup: {with_cleanup}");
            let job_id = env
                .start_map_job(&MapJob {
                    with_cleanup,
                    ..MapJob::new(2, &[MAP])
                })
                .await;
            env.run_map_task(job_id, 0, &Report::of_range(0, 0, 50)).await;
            let last = env.create_instance(job_id, TaskId::Index(1)).await;
            let pause = env.pause(step, HookFilter::default());
            let report = tokio::spawn(env.report_maps(job_id, 1, last, Report::of_range(0, 0, 80)));
            reached(&pause, 1).await;
            let state = env.cancel(job_id).await?;
            pause.release();
            assert_job_result(&join(report).await, JobState::Running, &what);
            let expected = if with_cleanup {
                JobState::CleanupReady
            } else {
                JobState::Cancelled
            };
            assert_eq!(state, expected, "{what}");
            // The writer may still store rows after the cancel.
            let mut empty_since = Instant::now();
            let start = Instant::now();
            while empty_since.elapsed() < Duration::from_millis(300) {
                if env.num_rows().await != 0 {
                    empty_since = Instant::now();
                }
                assert!(start.elapsed() < TIMEOUT, "{what}: rows are left");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(!env.is_fatal(), "{what}");
            assert_eq!(
                env.count("SELECT COUNT(*) FROM `aggregators` WHERE `is_final`;")
                    .await,
                0,
                "{what}"
            );
        }
    }

    let job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    env.run_map_task(job_id, 0, &Report::of_range(0, 5, 3)).await;
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    assert_eq!(env.final_pairs(job_id, 0, 0).await, range(5, 3));
    env.finish().await;
    Ok(())
}

/// Fails a job by a task while rows of another task are stored, because the memory is small, and by
/// outputs that the database rejects once all rows are stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_failed_job_loses_its_stored_rows() -> anyhow::Result<()> {
    let env = TestEnv::start_with_map_memory(8).await;
    let job_id = env.start_map_job(&MapJob::new(11, &[MAP])).await;
    for task_index in 0..10 {
        env.run_map_task(
            job_id,
            task_index,
            &Report::of_range(0, task_index as u64 * 20_000, 20_000),
        )
        .await;
    }
    let start = Instant::now();
    while env.num_rows().await == 0 {
        assert!(start.elapsed() < TIMEOUT, "rows should be evicted");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let instance_id = env.create_instance(job_id, TaskId::Index(10)).await;
    let state = env
        .task_failure(job_id, TaskId::Index(10), instance_id, "failure")
        .await?;
    assert_eq!(state, JobState::Failed);
    env.wait_until_no_rows("a failed task").await;

    let max_allowed_packet: u64 = sqlx::query_scalar("SELECT @@max_allowed_packet;")
        .fetch_one(&env.pool)
        .await?;
    let num_tasks = usize::try_from(max_allowed_packet / (MAX_REPORT_OUTPUTS_SIZE / 2))? + 1;
    let job_id = env.start_map_job(&MapJob::new(num_tasks, &[MAP])).await;
    let before_submit = env.pause(
        HookPoint::TaskSuccessBeforeOutputsCommit,
        HookFilter::job(job_id),
    );
    for task_index in 0..num_tasks {
        let report = Report {
            output: incompressible(MAX_REPORT_OUTPUTS_SIZE / 2),
            ..Report::of_range(0, 0, 100)
        };
        env.run_map_task(job_id, task_index, &report).await;
    }
    reached(&before_submit, 1).await;
    assert_eq!(env.num_rows().await, 100);
    before_submit.release();
    env.wait_for_job_state(job_id, JobState::Failed).await;
    env.wait_until_no_rows("too large outputs").await;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_row_that_the_database_refuses_fails_only_its_job() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    sqlx::raw_sql(
        "CREATE TRIGGER `refuse` BEFORE INSERT ON `unique_counts` FOR EACH ROW BEGIN IF NEW.`k` = \
         'bad' THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'a bad key'; END IF; END;",
    )
    .execute(&env.pool)
    .await?;
    let pause = env.pause(HookPoint::MapAggregator("end:begin"), HookFilter::default());
    let mut job_ids = Vec::new();
    for key in [b"bad", b"abc", b"xyz"] {
        let job_id = env
            .start_map_job(&MapJob::new(1, &[MAP]))
            .await;
        env.run_map_task(job_id, 0, &Report::of(&[(0, &[(key, 1)])])).await;
        job_ids.push(job_id);
    }
    pause.release();
    env.wait_for_job_state(job_ids[0], JobState::Failed).await;
    let error = &env.tree_errors(job_ids[0]).await[&job_ids[0]];
    assert!(error.contains("a bad key"), "{error}");
    for job_id in &job_ids[1..] {
        env.wait_for_job_state(*job_id, JobState::Succeeded).await;
    }
    assert_eq!(env.num_rows().await, 2);
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

/// Stops the service at steps after which rows of a running job are stored, and at others.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_runs_all_tasks_of_a_running_job_again_and_counts_them_once() -> anyhow::Result<()>
{
    for (step, expected_num_rows) in [
        (HookPoint::TaskSuccessBeforeMapsApply, 0),
        (HookPoint::MapAggregator("end:drained"), 0),
        (HookPoint::MapAggregator("writer:committed"), 80),
        (HookPoint::TaskSuccessBeforeOutputsCommit, 80),
    ] {
        let env = TestEnv::start().await;
        let finished_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
        env.run_map_task(finished_id, 0, &Report::of_range(0, 0, 20)).await;
        env.wait_for_job_state(finished_id, JobState::Succeeded).await;
        let committing_id = env
            .start_map_job(&MapJob {
                with_commit: true,
                ..MapJob::new(1, &[SUM, MAP])
            })
            .await;
        env.run_map_task(committing_id, 0, &Report::of_range(1, 0, 30)).await;
        env.wait_for_job_state(committing_id, JobState::CommitReady)
            .await;

        let job_id = env.start_map_job(&MapJob::new(2, &[MAP])).await;
        env.run_map_task(job_id, 0, &Report::of_range(0, 0, 50)).await;
        let last = env.create_instance(job_id, TaskId::Index(1)).await;
        let pause = env.pause(step, HookFilter::default());
        let report = tokio::spawn(env.report_maps(job_id, 1, last, Report::of_range(0, 0, 80)));
        reached(&pause, 1).await;
        assert_eq!(env.num_rows().await, 20 + 30 + expected_num_rows, "{step:?}");
        drop(pause);
        env.hooks.release_all();
        let pool = env.pool.clone();
        let stop = Instant::now();
        // Whether the job still ends before the service stops isn't determined.
        let stopped = env.stop().await;
        assert!(stop.elapsed() < Duration::from_secs(10), "{step:?}");
        drop(join(report).await);
        let is_done = sqlx::query_scalar::<_, JobState>("SELECT `state` FROM `jobs` WHERE `id` = ?;")
            .bind(job_id)
            .fetch_one(&pool)
            .await?
            == JobState::Succeeded;

        let env = stopped.start(TestHooks::default()).await;
        if !is_done {
            assert_eq!(env.num_rows().await, 20 + 30, "{step:?}");
            for task_index in 0..2 {
                env.run_map_task(
                    job_id,
                    task_index,
                    &Report::of_range(0, 0, 50 + 30 * task_index as u64),
                )
                .await;
            }
            env.wait_for_job_state(job_id, JobState::Succeeded).await;
        }
        let mut expected = range(0, 80);
        for (_, value) in expected.iter_mut().take(50) {
            *value = 2;
        }
        assert_eq!(env.final_pairs(job_id, 0, 0).await, expected, "{step:?}");
        env.poll_commit_ready_task(committing_id).await;
        let instance_id = env.create_instance(committing_id, TaskId::Commit).await;
        env.commit_success(committing_id, instance_id).await?;
        assert_eq!(env.final_pairs(committing_id, 1, 1).await, range(0, 30));
        assert_eq!(env.final_pairs(finished_id, 0, 0).await, range(0, 20));
        env.finish().await;
    }
    Ok(())
}

/// 16 waiting reports take all memory for small reports.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_report_without_memory_is_answered_busy_and_can_be_repeated() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 40;
    /// The pairs of 18 bytes that a report of up to 32 KiB has room for.
    const NUM_KEYS: u64 = 1_800;

    let env = TestEnv::start_with_map_memory(8).await;
    let job_id = env.start_map_job(&MapJob::new(NUM_TASKS, &[MAP])).await;
    let pause = env.hooks.arm(
        HookPoint::TaskSuccessBeforeMapsApply,
        HookFilter::job(job_id),
        HookAction::Pause,
        HookCount::Always,
    );
    let mut handles = Vec::new();
    for task_index in 0..NUM_TASKS {
        let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
        let report = Report::of_range(0, 0, NUM_KEYS);
        handles.push((
            task_index,
            instance_id,
            report.clone(),
            tokio::spawn(env.report_maps(job_id, task_index, instance_id, report)),
        ));
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
    let num_counted = pause.hits();
    assert!((1..NUM_TASKS).contains(&num_counted), "{num_counted}");
    let mut busy = Vec::new();
    let mut waiting = Vec::new();
    for (task_index, instance_id, report, handle) in handles {
        if handle.is_finished() {
            let error = join(handle).await.expect_err("the report should be refused");
            assert!(
                matches!(error, StorageServerError::Cache(CacheError::Busy)),
                "{error:?}"
            );
            let status = grpc.task_instance_management_service_error_handler(error, "test");
            assert_eq!(status.code(), Code::ResourceExhausted);
            busy.push((task_index, instance_id, report));
        } else {
            waiting.push(handle);
        }
    }
    assert_eq!(waiting.len(), num_counted);
    assert!(!env.is_fatal());
    drop(pause);
    for handle in waiting {
        join(handle).await?;
    }
    for (task_index, instance_id, report) in busy {
        env.report_maps(job_id, task_index, instance_id, report)
            .await?;
    }
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    let expected = range(0, NUM_KEYS)
        .into_keys()
        .map(|key| (key, NUM_TASKS as i64))
        .collect::<Pairs>();
    assert_eq!(env.final_pairs(job_id, 0, 0).await, expected);
    env.finish().await;
    Ok(())
}

/// A report that waits for a place, because no row can be stored, neither blocks a cancel nor the
/// end of the service.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn waiting_reports_block_neither_a_cancel_nor_the_stop() -> anyhow::Result<()> {
    let env = TestEnv::start_with_map_memory(8).await;
    let mut lock = env.pool.acquire().await?;
    sqlx::raw_sql("LOCK TABLES `unique_counts` READ;")
        .execute(&mut *lock)
        .await?;
    let mut job_ids = Vec::new();
    let mut handles = Vec::new();
    for _ in 0..2 {
        let job_id = env.start_map_job(&MapJob::new(60, &[MAP])).await;
        for task_index in 0..60 {
            let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
            let first_key = 1_000_000 * job_id.get() + 25_000 * task_index as u64;
            handles.push((
                job_id,
                tokio::spawn(env.report_maps_until_answered(
                    job_id,
                    task_index,
                    instance_id,
                    Report::of_range(0, first_key, 25_000),
                )),
            ));
        }
        job_ids.push(job_id);
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let num_waiting = |job_id: JobId, handles: &[(JobId, tokio::task::JoinHandle<JobResult>)]| {
        handles
            .iter()
            .filter(|(id, handle)| *id == job_id && !handle.is_finished())
            .count()
    };
    for job_id in &job_ids {
        assert!(num_waiting(*job_id, &handles) > 0);
    }

    let start = Instant::now();
    assert_eq!(env.cancel(job_ids[0]).await?, JobState::Cancelled);
    assert!(start.elapsed() < Duration::from_secs(2), "{:?}", start.elapsed());
    while num_waiting(job_ids[0], &handles) > 0 {
        assert!(start.elapsed() < TIMEOUT);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(num_waiting(job_ids[1], &handles) > 0);

    let start = Instant::now();
    let pool = env.pool.clone();
    let stopped = env.stop().await;
    assert!(start.elapsed() < Duration::from_secs(8), "{:?}", start.elapsed());
    for (job_id, handle) in handles {
        match join(handle).await {
            Ok(JobState::Running) => {}
            Err(StorageServerError::Stopping(_)) => assert_eq!(job_id, job_ids[1]),
            Err(StorageServerError::Cache(CacheError::StaleState(_))) => {
                assert_eq!(job_id, job_ids[0]);
            }
            result => panic!("unexpected result {result:?}"),
        }
    }
    sqlx::raw_sql("UNLOCK TABLES;").execute(&mut *lock).await?;
    drop(lock);
    drop(pool);
    stopped
        .start(TestHooks::default())
        .await
        .finish()
        .await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_lost_fence_stops_the_service_fatally() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    sqlx::query("UPDATE `storage_fence` SET `session_id` = `session_id` + 1;")
        .execute(&env.pool)
        .await?;
    env.run_map_task(job_id, 0, &Report::of_range(0, 0, 10)).await;
    let shutdown_handle = env.runtime.get_shutdown_handle();
    tokio::time::timeout(TIMEOUT, shutdown_handle.cancelled()).await?;
    assert!(shutdown_handle.is_fatal());
    assert_eq!(env.num_rows().await, 0);
    env.stop().await;
    Ok(())
}

/// The last report is answered before the end of the job fails.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn an_error_or_a_panic_at_the_end_of_a_job_stops_the_service_fatally() -> anyhow::Result<()> {
    for (point, action) in [
        (HookPoint::TaskSuccessBeforeOutputsCommit, HookAction::Crash),
        (HookPoint::TaskSuccessBeforeOutputsCommit, HookAction::Panic),
        (HookPoint::MapAggregator("end:drained"), HookAction::Panic),
        (HookPoint::MapAggregator("writer:begun"), HookAction::Panic),
    ] {
        let env = TestEnv::start().await;
        let job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
        let hook = env
            .hooks
            .arm(point, HookFilter::default(), action, HookCount::Once);
        env.run_map_task(job_id, 0, &Report::of_range(0, 0, 10)).await;
        let shutdown_handle = env.runtime.get_shutdown_handle();
        tokio::time::timeout(TIMEOUT, shutdown_handle.cancelled()).await?;
        assert!(shutdown_handle.is_fatal(), "{point:?}, {action:?}");
        drop(hook);
        let env = env.restart().await;
        assert_eq!(env.num_rows().await, 0, "{point:?}, {action:?}");
        env.run_map_task(job_id, 0, &Report::of_range(0, 0, 10)).await;
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        assert_eq!(env.final_pairs(job_id, 0, 0).await, range(0, 10));
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_sum_of_several_jobs_over_64_bits_is_an_error() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    let child = MapJob {
        num_ancestor_aggregators: 1,
        ..MapJob::new(1, &[])
    };
    let largest = Report::of(&[(0, &[(b"a", i64::MAX)])]);
    let report = Report {
        children: vec![child.child()],
        ..largest.clone()
    };
    env.run_map_task(root, 0, &report).await;
    env.wait_for_job_state(root, JobState::BlockingOnChildren).await;
    let child_id = env.children_of(root).await[0];
    env.run_map_task(child_id, 0, &largest).await;
    env.wait_for_job_state(root, JobState::Succeeded).await;
    let result = env.read_page(root, 0, &all_keys()).await;
    assert!(
        matches!(
            result,
            Err(StorageServerError::Db(DbError::AggregatorMapOverflow { .. }))
        ),
        "{result:?}"
    );
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

/// A tree of three levels, whose jobs add to maps of their own and to those of their ancestors.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn descendants_add_to_the_maps_of_their_ancestors() -> anyhow::Result<()> {
    let child_of = |num_ancestor_aggregators, aggregators: &[_]| MapJob {
        num_ancestor_aggregators,
        ..MapJob::new(1, aggregators)
    };
    for is_successful in [true, false] {
        let env = TestEnv::start().await;
        let root = env.start_map_job(&MapJob::new(1, &[SUM, MAP])).await;
        env.run_map_task(root, 0, &Report {
            children: vec![
                child_of(2, &[MAP]).child(),
                child_of(2, &[]).child(),
            ],
            ..Report::of(&[(1, &[(b"a", 1), (b"root", 1)])])
        })
        .await;
        env.wait_for_job_state(root, JobState::BlockingOnChildren).await;
        let children = env.children_of(root).await;
        env.run_map_task(children[0], 0, &Report {
            children: vec![child_of(3, &[]).child()],
            ..Report::of(&[(1, &[(b"a", 10)]), (2, &[(b"own", 5)])])
        })
        .await;
        env.wait_for_job_state(children[0], JobState::BlockingOnChildren)
            .await;
        let grandchild = env.children_of(children[0]).await[0];
        env.run_map_task(
            grandchild,
            0,
            &Report::of(&[(1, &[(b"a", 100)]), (2, &[(b"own", 50)])]),
        )
        .await;
        env.wait_for_job_state(children[0], JobState::Succeeded).await;
        assert_eq!(env.final_pairs(children[0], 2, 0).await, pairs(&[(b"own", 55)]));
        assert_eq!(
            env.count("SELECT COUNT(*) FROM `final_unique_counts`;").await,
            2
        );

        let instance_id = env.create_instance(children[1], TaskId::Index(0)).await;
        if is_successful {
            let last = Report::of(&[(1, &[(b"a", 1000), (b"zero", 0)])]);
            env.report_maps(children[1], 0, instance_id, last).await?;
            env.wait_for_job_state(root, JobState::Succeeded).await;
            assert_eq!(
                env.final_pairs(root, 1, 1).await,
                pairs(&[(b"a", 1111), (b"root", 1), (b"zero", 0)])
            );
        } else {
            env.task_failure(children[1], TaskId::Index(0), instance_id, "failure")
                .await?;
            env.wait_for_job_state(root, JobState::Failed).await;
            env.wait_until_no_rows("a failed tree").await;
            assert!(matches!(
                env.read_page(children[0], 2, &all_keys()).await,
                Err(StorageServerError::Db(DbError::AggregatorMapNotFinal { .. }))
            ));
        }
        env.finish().await;
    }
    Ok(())
}

/// The service doesn't know after a restart which maps the succeeded jobs of a tree have.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_tree_that_ends_badly_after_a_restart_loses_the_maps_of_its_succeeded_jobs()
-> anyhow::Result<()> {
    for is_cancelled in [true, false] {
        let env = TestEnv::start().await;
        let root = env.start_map_job(&MapJob::new(1, &[])).await;
        let instance_id = env.create_instance(root, TaskId::Index(0)).await;
        let report = Report {
            children: vec![
                MapJob::new(1, &[MAP]).child(),
                MapJob::new(1, &[]).child(),
            ],
            ..Report::default()
        };
        env.report_maps(root, 0, instance_id, report).await?;
        env.wait_for_job_state(root, JobState::BlockingOnChildren).await;
        let children = env.children_of(root).await;
        env.run_map_task(children[0], 0, &Report::of_range(0, 0, 10)).await;
        env.wait_for_job_state(children[0], JobState::Succeeded).await;
        let env = env.restart().await;
        assert_eq!(env.final_pairs(children[0], 0, 0).await, range(0, 10));
        if is_cancelled {
            env.cancel(root).await?;
        } else {
            let instance_id = env.create_instance(children[1], TaskId::Index(0)).await;
            env.task_failure(children[1], TaskId::Index(0), instance_id, "failure")
                .await?;
        }
        env.wait_until_no_rows("a tree that ended badly").await;
        assert!(matches!(
            env.read_page(children[0], 0, &all_keys()).await,
            Err(StorageServerError::Db(DbError::AggregatorMapNotFinal { .. }))
        ));
        env.finish().await;
    }
    Ok(())
}

/// Reads that take long, more than there are connections, disturb no job. Those whose client is
/// gone leave their place to others.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn slow_reads_leave_the_connections_to_the_jobs() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let num_reads = 4 * env.config.db.max_connections as usize;
    let final_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    env.run_map_task(final_id, 0, &Report::of_range(0, 0, 100)).await;
    env.wait_for_job_state(final_id, JobState::Succeeded).await;
    let spawn_reads = || -> Vec<_> {
        (0..num_reads)
            .map(|_| {
                let service = env.service.clone();
                tokio::spawn(async move {
                    let query = AggregatorMapQuery {
                        order: PairOrder::ValueDescending,
                        limit: Some(7),
                        ..all_keys()
                    };
                    service
                        .get_job_aggregator_map(final_id, AggregatorId::new(0), &query)
                        .await
                })
            })
            .collect()
    };
    let run_and_cancel = async || -> anyhow::Result<()> {
        let start = Instant::now();
        for _ in 0..3 {
            let cancelled_id = env.start_map_job(&MapJob::new(1, &[])).await;
            assert_eq!(env.cancel(cancelled_id).await?, JobState::Cancelled);
            let job_id = env.start_map_job(&MapJob::new(1, &[])).await;
            let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
            env.report_maps(job_id, 0, instance_id, Report::default()).await?;
            env.wait_for_job_state(job_id, JobState::Succeeded).await;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        Ok(())
    };

    let mut lock = env.pool.acquire().await?;
    sqlx::raw_sql("LOCK TABLES `unique_counts` WRITE;")
        .execute(&mut *lock)
        .await?;
    let abandoned = spawn_reads();
    tokio::time::sleep(Duration::from_millis(500)).await;
    run_and_cancel().await?;
    for read in abandoned {
        assert!(!read.is_finished());
        read.abort();
    }
    let reads = spawn_reads();
    tokio::time::sleep(Duration::from_millis(500)).await;
    run_and_cancel().await?;
    sqlx::raw_sql("UNLOCK TABLES;").execute(&mut *lock).await?;
    drop(lock);
    for read in reads {
        let page = join(read).await?;
        assert_eq!(page.pairs, range(0, 7).into_iter().collect::<Vec<_>>());
    }
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

/// Registrations, transitions that insert rows of aggregators, and transitions that make maps final
/// must not lock each other out: a deadlock in a transition stops the service.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn many_trees_end_and_grow_at_once() -> anyhow::Result<()> {
    const NUM_TREES: usize = 40;
    const NUM_ROUNDS: usize = 5;

    let env = std::sync::Arc::new(TestEnv::start().await);
    let trees = (0..NUM_TREES).map(|_| {
        let env = env.clone();
        tokio::spawn(async move {
            for _ in 0..NUM_ROUNDS {
                let root = env.start_map_job(&MapJob::new(1, &[MAP, MAP])).await;
                let child = MapJob {
                    num_ancestor_aggregators: 2,
                    ..MapJob::new(1, &[MAP])
                };
                let report = Report {
                    children: vec![child.child(), child.child()],
                    ..Report::of(&[(0, &[(b"a", 1)])])
                };
                env.run_map_task(root, 0, &report).await;
                env.wait_for_job_state(root, JobState::BlockingOnChildren)
                    .await;
                for child_id in env.children_of(root).await {
                    let report = Report::of(&[(0, &[(b"a", 1)]), (2, &[(b"b", 1)])]);
                    env.run_map_task(child_id, 0, &report).await;
                }
                env.wait_for_job_state(root, JobState::Succeeded).await;
                assert_eq!(env.final_pairs(root, 0, 0).await, pairs(&[(b"a", 3)]));
            }
        })
    });
    for tree in trees.collect::<Vec<_>>() {
        tree.await?;
    }
    assert!(!env.is_fatal());
    let num_final = env
        .count("SELECT COUNT(*) FROM `aggregators` WHERE `is_final`;")
        .await;
    assert_eq!(num_final, i64::try_from(NUM_TREES * NUM_ROUNDS * 4)?);
    std::sync::Arc::into_inner(env)
        .expect("all trees should have ended")
        .finish()
        .await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn maps_can_be_read_over_grpc() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
    let job_id = env.start_map_job(&MapJob::new(1, &[SUM, MAP])).await;
    let request = |aggregator_id| {
        tonic::Request::new(storage::JobAggregatorMapRequest {
            job_id: job_id.get(),
            aggregator_id,
            order: storage::AggregatorPairOrder::ValueDesc.into(),
            limit: Some(1),
            after_key: None,
            with_num_keys: true,
        })
    };
    let error = grpc.get_job_aggregator_map(request(1)).await;
    assert_eq!(
        error.expect_err("the job is running").code(),
        Code::FailedPrecondition
    );
    let report = Report::of(&[(1, &[(b"a", 1), (b"b", 2)])]);
    env.run_map_task(job_id, 0, &report).await;
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    assert_eq!(
        grpc.get_job_aggregator_map(request(1)).await?.into_inner(),
        storage::JobAggregatorMapResponse {
            pairs: vec![storage::AggregatorPair {
                key: b"b".to_vec(),
                value: 2,
            }],
            next_after_key: None,
            num_keys: Some(2),
        }
    );
    let error = grpc.get_job_aggregator_map(request(0)).await;
    assert_eq!(
        error.expect_err("the aggregator is a sum").code(),
        Code::InvalidArgument
    );
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

/// Pages end at their size limit, with keys of 1,000 bytes and with short ones.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_large_map_is_read_page_by_page() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env.start_map_job(&MapJob::new(4, &[MAP, MAP])).await;
    let mut expected = [Pairs::new(), Pairs::new()];
    for task_index in 0..4_u32 {
        let mut maps = Vec::new();
        for (map, num_keys) in expected.iter_mut().zip([50_000, 2_500]) {
            let new_pairs: Pairs = (0..num_keys)
                .map(|index: u32| {
                    let mut key = (task_index * num_keys + index).to_be_bytes().to_vec();
                    if num_keys < 50_000 {
                        key.resize(990, 7);
                    }
                    (key, i64::from(index) - 1000)
                })
                .collect();
            maps.push(new_pairs.clone());
            map.extend(new_pairs);
        }
        let maps: Vec<Vec<_>> = maps
            .iter()
            .map(|map| map.iter().map(|(key, value)| (&key[..], *value)).collect())
            .collect();
        env.run_map_task(
            job_id,
            task_index as usize,
            &Report::of(&[(0, &maps[0]), (1, &maps[1])]),
        )
        .await;
    }
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    for (aggregator, expected) in (0..).zip(&expected) {
        let position = u16::try_from(aggregator)?;
        assert!(env.final_pairs(job_id, aggregator, position).await == *expected);
        let page = env.read_page(job_id, aggregator, &all_keys()).await?;
        assert!(page.next_after_key.is_some());
        let mut largest: Vec<_> = expected.iter().collect();
        largest.sort_by_key(|(key, value)| (-**value, (*key).clone()));
        let query = AggregatorMapQuery {
            order: PairOrder::ValueDescending,
            limit: Some(1024),
            ..all_keys()
        };
        let page = env.read_page(job_id, aggregator, &query).await?;
        assert!(
            page.pairs
                .iter()
                .map(|(key, value)| (key, value))
                .eq(largest.into_iter().take(1024))
        );
    }
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn deleting_an_expired_job_deletes_its_aggregators_and_then_its_pairs() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let mut job_ids = Vec::new();
    for _ in 0..2 {
        let job_id = env.start_map_job(&MapJob::new(1, &[MAP, SUM, MAP])).await;
        env.run_map_task(job_id, 0, &Report::of(&[(0, &[(b"a", 1)]), (2, &[(b"b", 1)])]))
            .await;
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        job_ids.push(job_id);
    }
    sqlx::query("UPDATE `jobs` SET `ended_at` = NOW() - INTERVAL 1 HOUR WHERE `id` = ?;")
        .bind(job_ids[0])
        .execute(&env.pool)
        .await?;
    let env = {
        let stopped = env.stop().await;
        let connector = MariaDbStorageConnector::connect(&stopped.config.db).await?;
        assert_eq!(
            connector.delete_expired_terminated_jobs(60).await?,
            [job_ids[0]]
        );
        stopped
            .start(TestHooks::default())
            .await
    };
    assert_eq!(env.count("SELECT COUNT(*) FROM `aggregators`;").await, 2);
    let start = Instant::now();
    while env.num_rows().await != 2 {
        assert!(start.elapsed() < TIMEOUT, "the cleaner should delete the pairs");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(env.final_pairs(job_ids[1], 0, 0).await, pairs(&[(b"a", 1)]));
    env.finish().await;
    Ok(())
}

/// The second instance is stale before and after the maps of the first one are applied.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_second_instance_is_stale_while_the_first_one_is_applied() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env
        .start_map_job(&MapJob {
            execution_policy: ExecutionPolicy {
                max_num_instances: 3,
                ..ExecutionPolicy::default()
            },
            ..MapJob::new(1, &[MAP])
        })
        .await;
    let mut instance_ids = Vec::new();
    for _ in 0..3 {
        instance_ids.push(env.create_instance(job_id, TaskId::Index(0)).await);
    }
    let report = Report::of(&[(0, &[(b"a", i64::MAX)])]);
    let pause = env.pause(
        HookPoint::TaskSuccessBeforeMapsApply,
        HookFilter::job(job_id),
    );
    let first = tokio::spawn(env.report_maps(job_id, 0, instance_ids[0], report.clone()));
    reached(&pause, 1).await;
    let terminated = StaleStateError::TaskAlreadyTerminated(spider_core::task::TaskState::Succeeded);
    for (instance_id, expected) in [
        (instance_ids[1], &terminated),
        (instance_ids[0], &StaleStateError::InvalidTaskInstanceId),
    ] {
        let result = env.report_maps(job_id, 0, instance_id, report.clone()).await;
        assert_stale(&result, expected, "a report after the first one");
    }
    pause.release();
    assert_job_result(&join(first).await, JobState::Running, "the first report");
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    let result = env.report_maps(job_id, 0, instance_ids[2], report).await;
    assert!(matches!(
        result,
        Err(StorageServerError::Cache(CacheError::StaleState(_)))
    ));
    assert_eq!(env.final_pairs(job_id, 0, 0).await, pairs(&[(b"a", i64::MAX)]));
    env.finish().await;
    Ok(())
}
