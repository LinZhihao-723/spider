//! Tests of aggregators from the task executor process to the final values: a real execution
//! manager runtime that reports to the storage service over gRPC.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::Duration;

use async_trait::async_trait;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::TaskClass;
use spider_core::task::TaskDescriptor;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::TaskAssignmentId;
use spider_core::types::id::TaskId;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignment;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_execution_manager::client::GrpcLivenessClient;
use spider_execution_manager::client::GrpcStorageClient;
use spider_execution_manager::client::SchedulerClient;
use spider_execution_manager::client::SchedulerError;
use spider_execution_manager::client::SchedulerResponse;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_proto_rust::storage::ExecutionManagerLivenessServiceServer;
use spider_proto_rust::storage::MAX_TASK_INSTANCE_MESSAGE_SIZE;
use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
use spider_storage::grpc::GrpcServiceState;
use test_utils::PACKAGE_NAME;
use test_utils::num_executors;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::net::TcpListener;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestService;
use crate::task_graph_builder::SubmittedTaskGraph;

/// A scheduler that assigns the ready tasks of a storage service one by one.
#[derive(Clone)]
pub struct ServiceScheduler {
    pub service: TestService,
    pub id: SchedulerId,
}

#[async_trait]
impl SchedulerClient for ServiceScheduler {
    async fn next_task(
        &self,
        _em_id: ExecutionManagerId,
        _resource_group_id: Option<ResourceGroupId>,
        _num_executors: NonZeroUsize,
        _progress: RequestProgress,
        _wait_time_ms: u64,
    ) -> Result<SchedulerResponse, SchedulerError> {
        const POLL_TIME: Duration = Duration::from_millis(20);

        let to_error = |error: &dyn std::error::Error| SchedulerError::Server(error.to_string());
        loop {
            let tasks = self
                .service
                .poll_ready_tasks(1, POLL_TIME)
                .await
                .map_err(|error| to_error(&error))?;
            let commits = if tasks.is_empty() {
                self.service
                    .poll_commit_ready_tasks(1, POLL_TIME)
                    .await
                    .map_err(|error| to_error(&error))?
            } else {
                Vec::new()
            };
            let cleanups = if commits.is_empty() {
                self.service
                    .poll_cleanup_ready_tasks(1, Duration::ZERO)
                    .await
                    .map_err(|error| to_error(&error))?
            } else {
                Vec::new()
            };
            let next_task = tasks
                .first()
                .map(|entry| {
                    (
                        entry.resource_group_id,
                        entry.job_id,
                        TaskId::Index(entry.task_kind),
                    )
                })
                .or_else(|| {
                    commits
                        .first()
                        .map(|entry| (entry.resource_group_id, entry.job_id, TaskId::Commit))
                })
                .or_else(|| {
                    cleanups
                        .first()
                        .map(|entry| (entry.resource_group_id, entry.job_id, TaskId::Cleanup))
                });
            if let Some((resource_group_id, job_id, task_id)) = next_task {
                return Ok(SchedulerResponse {
                    task_assignment: TaskAssignment {
                        id: TaskAssignmentId::random(),
                        resource_group_id,
                        job_id,
                        task_id,
                        session_id: self.service.session_id(),
                        class: TaskClass::Regular,
                    },
                    scheduler_id: self.id,
                });
            }
        }
    }

    async fn next_task_ahead(
        &self,
        _em_id: ExecutionManagerId,
        _resource_group_id: Option<ResourceGroupId>,
        _num_executors: NonZeroUsize,
        _progress: RequestProgress,
    ) -> Result<Option<SchedulerResponse>, SchedulerError> {
        let tasks = self
            .service
            .poll_ready_tasks(1, Duration::from_millis(1))
            .await
            .map_err(|error| SchedulerError::Server(error.to_string()))?;
        Ok(tasks.first().map(|entry| SchedulerResponse {
            task_assignment: TaskAssignment {
                id: TaskAssignmentId::random(),
                resource_group_id: entry.resource_group_id,
                job_id: entry.job_id,
                task_id: TaskId::Index(entry.task_kind),
                session_id: self.service.session_id(),
                class: TaskClass::Regular,
            },
            scheduler_id: self.id,
        }))
    }

    async fn heartbeat(
        &self,
        _em_id: ExecutionManagerId,
        _num_executors: NonZeroUsize,
        _progress: RequestProgress,
    ) -> Result<(), SchedulerError> {
        Ok(())
    }

    async fn shutdown(
        &self,
        _em_id: ExecutionManagerId,
        _prev_assignments: Vec<TaskAssignmentRecord>,
    ) {
    }
}

/// The root has a task that starts a chain of three jobs, a task whose first instance panics after
/// its updates, and a task whose outputs are connected to two of the same aggregators.
#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
#[allow(clippy::too_many_lines)]
async fn updates_and_connected_outputs_of_real_tasks_reach_the_final_values() -> anyhow::Result<()>
{
    let descriptor = |operation, value_type| AggregatorDescriptor {
        operation,
        value_type,
    };
    let tdl_context = |task_func: &str| TdlContext {
        package: PACKAGE_NAME.to_owned(),
        task_func: task_func.to_owned(),
    };
    let int64 = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
    let float64 = DataTypeDescriptor::Value(ValueTypeDescriptor::float64());
    let bytes = DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());

    let env = TestEnv::start().await;
    let marker = std::env::temp_dir().join(format!("spider-marker-{}", rand::random::<u64>()));

    let mut graph = SubmittedTaskGraph::new(
        Some(TerminationTaskDescriptor {
            tdl_context: tdl_context("echo_aggregator_values"),
            execution_policy: None,
        }),
        None,
    )?;
    let mut aggregators = BTreeMap::new();
    for (key, operation, value_type) in [
        ("sum", AggregatorOperation::Sum, AggregatorValueType::Int64),
        ("min", AggregatorOperation::Min, AggregatorValueType::Int64),
        (
            "max",
            AggregatorOperation::Max,
            AggregatorValueType::Float64,
        ),
        (
            "count",
            AggregatorOperation::Sum,
            AggregatorValueType::Int64,
        ),
    ] {
        aggregators.insert(
            key,
            graph.insert_aggregator(descriptor(operation, value_type))?,
        );
    }
    let mut inputs = TaskGraphInputBuilder::new();
    let mut insert_task = |task_func: &str, inputs, outputs| {
        graph.insert_task(TaskDescriptor {
            tdl_context: tdl_context(task_func),
            execution_policy: Some(ExecutionPolicy {
                max_num_retry: 1,
                ..ExecutionPolicy::default()
            }),
            inputs,
            outputs,
            input_sources: None,
            wait_for: Vec::new(),
        })
    };
    insert_task(
        "update_aggregators_along_a_chain",
        vec![bytes.clone(), int64.clone(), int64.clone()],
        Vec::new(),
    )?;
    inputs.append_task_input(&aggregators)?;
    inputs.append_task_input(&5_i64)?;
    inputs.append_task_input(&2_i64)?;
    insert_task(
        "update_aggregators_on_retry",
        vec![bytes.clone(), bytes],
        Vec::new(),
    )?;
    inputs.append_task_input(&[
        (aggregators["sum"], AggregatorUpdateValue::Int64(1000)),
        (aggregators["count"], AggregatorUpdateValue::Int64(1)),
    ])?;
    inputs.append_task_input(&marker.to_str())?;
    insert_task(
        "echo_nullable",
        vec![int64, float64],
        vec![
            DataTypeDescriptor::Aggregator(aggregators["min"]),
            DataTypeDescriptor::Aggregator(aggregators["max"]),
        ],
    )?;
    inputs.append_task_input(&-9999_i64)?;
    inputs.append_task_input(&99.5)?;

    let job_id = env.register_job(&graph, &inputs.build()).await;
    let state = run_with_a_real_execution_manager(&env, job_id).await?;
    let has_marker = std::fs::remove_file(&marker).is_ok();
    assert_eq!(
        state,
        JobState::Succeeded,
        "{:?}",
        env.tree_errors(job_id).await
    );
    assert!(has_marker, "the first instance should have panicked");
    let expected_values = [
        AggregatorValue::Int64(5 + 50 + 500 + 1000),
        AggregatorValue::Int64(-9999),
        AggregatorValue::Float64(500.0),
        AggregatorValue::Int64(4),
    ];
    let expected_values: Vec<_> = (0..).map(AggregatorId::new).zip(expected_values).collect();
    assert_eq!(
        env.service.get_job_aggregator_values(job_id).await?,
        expected_values
    );
    env.finish().await;
    Ok(())
}

/// Tasks with small maps, a large one and none, and a job whose tasks all end badly after they
/// added their maps.
#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn maps_of_real_tasks_reach_the_final_pairs() -> anyhow::Result<()> {
    const NUM_KEYS: i64 = 30_000;

    type Pairs<'key> = Vec<(&'key str, i64)>;

    let env = TestEnv::start().await;
    let maps = [AggregatorId::new(1), AggregatorId::new(2)];
    let build = |calls: &[(&str, Vec<Vec<u8>>)]| -> anyhow::Result<_> {
        let mut graph = SubmittedTaskGraph::new(None, None)?;
        let map = AggregatorDescriptor::map_sum(MapResult::AllPairs);
        for descriptor in [
            AggregatorDescriptor {
                operation: AggregatorOperation::Sum,
                value_type: AggregatorValueType::Int64,
            },
            map,
            map,
        ] {
            graph.insert_aggregator(descriptor)?;
        }
        let mut inputs = TaskGraphInputBuilder::new();
        for (task_func, task_inputs) in calls {
            let is_generated = *task_func == "add_generated_map";
            let input_type = |position: usize| {
                DataTypeDescriptor::Value(if is_generated && position > 0 {
                    ValueTypeDescriptor::int64()
                } else {
                    ValueTypeDescriptor::bytes()
                })
            };
            graph.insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: PACKAGE_NAME.to_owned(),
                    task_func: (*task_func).to_owned(),
                },
                execution_policy: Some(ExecutionPolicy {
                    max_num_retry: 1,
                    ..ExecutionPolicy::default()
                }),
                inputs: (0..task_inputs.len()).map(input_type).collect(),
                outputs: Vec::new(),
                input_sources: None,
                wait_for: Vec::new(),
            })?;
            for input in task_inputs {
                inputs.append_task_input(&rmp_serde::from_slice::<serde_json::Value>(input)?)?;
            }
        }
        Ok((graph, inputs.build()))
    };
    let add_maps = |values: Vec<(AggregatorId, Pairs)>, ending: &str| -> anyhow::Result<_> {
        Ok((
            "add_maps",
            vec![rmp_serde::to_vec(&values)?, rmp_serde::to_vec(ending)?],
        ))
    };
    let add_generated_map = |first_key: i64, value: i64| -> anyhow::Result<_> {
        let numbers = [first_key, NUM_KEYS, 100, value];
        let mut inputs = vec![rmp_serde::to_vec(&maps[1])?];
        for number in numbers {
            inputs.push(rmp_serde::to_vec(&number)?);
        }
        Ok(("add_generated_map", inputs))
    };

    let (graph, inputs) = build(&[
        add_maps(
            vec![(maps[0], vec![("a", 1), ("b", 0), ("a", 5)])],
            "success",
        )?,
        add_maps(
            vec![(maps[0], vec![("a", 10)]), (maps[1], vec![("x", 7)])],
            "success",
        )?,
        add_maps(Vec::new(), "success")?,
        add_generated_map(0, 1)?,
        add_generated_map(NUM_KEYS / 2, 2)?,
    ])?;
    let job_id = env.register_job(&graph, &inputs).await;
    let (failing_graph, inputs) = build(&[
        add_maps(vec![(maps[0], vec![("bad", 1)])], "failure")?,
        add_maps(vec![(maps[0], vec![("bad", 1)])], "panic")?,
    ])?;
    let failing_id = env.register_job(&failing_graph, &inputs).await;
    assert_eq!(
        run_with_a_real_execution_manager(&env, failing_id).await?,
        JobState::Failed
    );
    assert_eq!(
        run_with_a_real_execution_manager(&env, job_id).await?,
        JobState::Succeeded,
        "{:?}",
        env.tree_errors(job_id).await
    );

    let mut query = AggregatorMapQuery {
        order: PairOrder::KeyAscending,
        limit: None,
        after_key: None,
        with_num_keys: false,
    };
    let page = env
        .service
        .get_job_aggregator_map(job_id, maps[0], &query)
        .await?;
    assert_eq!(page.pairs, [(b"a".to_vec(), 16), (b"b".to_vec(), 0)]);
    let mut pairs = Vec::new();
    loop {
        let page = env
            .service
            .get_job_aggregator_map(job_id, maps[1], &query)
            .await?;
        pairs.extend(page.pairs);
        query.after_key = page.next_after_key;
        if query.after_key.is_none() {
            break;
        }
    }
    let mut expected: Vec<_> = (0..NUM_KEYS / 2 + NUM_KEYS)
        .map(|index| {
            let value = i64::from(index < NUM_KEYS) + 2 * i64::from(index >= NUM_KEYS / 2);
            (format!("{index:0100}").into_bytes(), value)
        })
        .collect();
    expected.push((b"x".to_vec(), 7));
    assert!(pairs == expected);
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_chain_of_continuations_of_real_tasks_gives_the_result_of_the_last_one()
-> anyhow::Result<()> {
    const NUM_CONTINUATIONS: i64 = 8;

    let env = TestEnv::start().await;
    let integer = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
    let mut graph = SubmittedTaskGraph::default();
    graph.insert_task(TaskDescriptor {
        tdl_context: TdlContext {
            package: PACKAGE_NAME.to_owned(),
            task_func: "add_up_along_continuations".to_owned(),
        },
        execution_policy: None,
        inputs: vec![integer.clone(); 2],
        outputs: vec![integer],
        input_sources: None,
        wait_for: Vec::new(),
    })?;
    let mut inputs = TaskGraphInputBuilder::new();
    inputs.append_task_input(&100_i64)?;
    inputs.append_task_input(&NUM_CONTINUATIONS)?;
    let job_id = env.register_job(&graph, &inputs.build()).await;
    assert_eq!(
        run_with_a_real_execution_manager(&env, job_id).await?,
        JobState::Succeeded,
        "{:?}",
        env.tree_errors(job_id).await
    );
    assert_eq!(
        env.service.get_job_outputs(job_id).await?,
        [rmp_serde::to_vec(&136_i64)?]
    );
    env.finish().await;
    Ok(())
}

/// The job is cancelled while its only task sleeps.
#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn the_cleanup_task_of_a_cancelled_job_runs() -> anyhow::Result<()> {
    let tdl_context = |task_func: &str| TdlContext {
        package: PACKAGE_NAME.to_owned(),
        task_func: task_func.to_owned(),
    };
    let int64 = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
    for (cleanup, expected) in [
        ("assert_initialized", JobState::Cancelled),
        ("always_fail", JobState::Failed),
    ] {
        let env = TestEnv::start().await;
        let mut graph = SubmittedTaskGraph::new(
            None,
            Some(TerminationTaskDescriptor {
                tdl_context: tdl_context(cleanup),
                execution_policy: None,
            }),
        )?;
        graph.insert_task(TaskDescriptor {
            tdl_context: tdl_context("sleep_for"),
            execution_policy: None,
            inputs: vec![int64.clone()],
            outputs: vec![int64.clone()],
            input_sources: None,
            wait_for: Vec::new(),
        })?;
        let mut inputs = TaskGraphInputBuilder::new();
        inputs.append_task_input(&300_i64)?;
        let job_id = env.register_job(&graph, &inputs.build()).await;
        let cancel = async {
            env.wait_for_job_state(job_id, JobState::Running).await;
            env.service.cancel_job(job_id).await
        };
        let (state, cancelled) =
            tokio::join!(run_with_a_real_execution_manager(&env, job_id), cancel);
        assert_eq!(cancelled?, JobState::CleanupReady);
        assert_eq!(state?, expected, "{:?}", env.tree_errors(job_id).await);
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_real_task_reads_the_results_of_the_siblings_of_its_job_in_order() -> anyhow::Result<()> {
    for num_siblings in [0_i64, 3, 200] {
        let env = TestEnv::start().await;
        let mut graph = SubmittedTaskGraph::default();
        graph.insert_task(TaskDescriptor {
            tdl_context: TdlContext {
                package: PACKAGE_NAME.to_owned(),
                task_func: "add_up_squares_in_a_stage".to_owned(),
            },
            execution_policy: None,
            inputs: vec![DataTypeDescriptor::Value(ValueTypeDescriptor::int64())],
            outputs: Vec::new(),
            input_sources: None,
            wait_for: Vec::new(),
        })?;
        let mut inputs = TaskGraphInputBuilder::new();
        inputs.append_task_input(&num_siblings)?;
        let job_id = env.register_job(&graph, &inputs.build()).await;
        assert_eq!(
            run_with_a_real_execution_manager(&env, job_id).await?,
            JobState::Succeeded,
            "{:?}",
            env.tree_errors(job_id).await
        );
        let sum: i64 = (0..num_siblings).map(|number| number * number).sum();
        assert_eq!(
            env.service.get_job_outputs(job_id).await?,
            [rmp_serde::to_vec(&num_siblings)?, rmp_serde::to_vec(&sum)?]
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

/// Starts `job_id` and runs its tree with a real execution manager that reports over gRPC.
///
/// # Returns
///
/// The job's terminal state on success.
///
/// # Errors
///
/// Fails if a part of the setup fails, or if the job doesn't end in time.
///
/// # Panics
///
/// Panics if the server ends by itself.
async fn run_with_a_real_execution_manager(
    env: &TestEnv,
    job_id: JobId,
) -> anyhow::Result<JobState> {
    const TIMEOUT: Duration = Duration::from_secs(30);

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
    let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
    let server = tokio::spawn(
        Server::builder()
            .add_service(
                TaskInstanceManagementServiceServer::new(grpc.clone())
                    .max_decoding_message_size(MAX_TASK_INSTANCE_MESSAGE_SIZE),
            )
            .add_service(ExecutionManagerLivenessServiceServer::new(grpc))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    let (execution_manager, shutdown_handle) = Runtime::create(
        ServiceScheduler {
            service: env.service.clone(),
            id: SchedulerId::random(),
        },
        GrpcStorageClient::connect(endpoint.clone(), NonZeroUsize::MIN).await?,
        GrpcLivenessClient::connect(endpoint, NonZeroUsize::MIN).await?,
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
    let execution_manager = tokio::spawn(execution_manager.run());

    env.service.start_job(job_id).await?;
    let state = tokio::time::timeout(TIMEOUT, async {
        loop {
            let state = env.service.get_job_state(job_id).await?;
            if state.is_terminal() {
                break anyhow::Ok(state);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await??;
    shutdown_handle.shut_down_gracefully();
    execution_manager.await??;
    server.abort();
    assert!(
        server
            .await
            .expect_err("the server should be aborted")
            .is_cancelled()
    );
    Ok(state)
}
