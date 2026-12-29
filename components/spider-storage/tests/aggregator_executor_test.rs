//! Tests of aggregators from the task executor process to the final values: a real execution
//! manager runtime that reports to the storage service over gRPC.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::Duration;

use async_trait::async_trait;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::TaskDescriptor;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::TaskAssignmentId;
use spider_core::types::id::TaskId;
use spider_core::types::io::TaskGraphInputBuilder;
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
use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
use spider_storage::grpc::GrpcServiceState;
use test_utils::PACKAGE_NAME;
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
struct ServiceScheduler {
    service: TestService,
    id: SchedulerId,
}

#[async_trait]
impl SchedulerClient for ServiceScheduler {
    async fn next_task(
        &self,
        _em_id: ExecutionManagerId,
        _resource_group_id: Option<ResourceGroupId>,
        _prev_assignment: Option<TaskAssignmentRecord>,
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
                });
            if let Some((resource_group_id, job_id, task_id)) = next_task {
                return Ok(SchedulerResponse {
                    task_assignment: TaskAssignment {
                        id: TaskAssignmentId::random(),
                        resource_group_id,
                        job_id,
                        task_id,
                        session_id: self.service.session_id(),
                    },
                    scheduler_id: self.id,
                });
            }
        }
    }

    async fn heartbeat(&self, _em_id: ExecutionManagerId) -> Result<(), SchedulerError> {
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
    const TIMEOUT: Duration = Duration::from_secs(30);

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

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
    let grpc = GrpcServiceState::new(env.service.clone(), env.runtime.get_shutdown_handle());
    let server = tokio::spawn(
        Server::builder()
            .add_service(TaskInstanceManagementServiceServer::new(grpc.clone()))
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
            executor_binary_path: task_executor_bin(),
            package_dir: tdl_package_dir(),
            max_log_line_bytes: NonZeroUsize::MIN.saturating_add(64 * 1024),
            inherited_env: Vec::new(),
            resource_group_credentials: None,
        },
    )
    .await?;
    let execution_manager = tokio::spawn(execution_manager.run());

    let job_id = env.register_job(&graph, &inputs.build()).await;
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
    let has_marker = std::fs::remove_file(&marker).is_ok();
    shutdown_handle.shut_down_gracefully();
    execution_manager.await??;
    server.abort();
    assert!(
        server
            .await
            .expect_err("the server should be aborted")
            .is_cancelled()
    );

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
