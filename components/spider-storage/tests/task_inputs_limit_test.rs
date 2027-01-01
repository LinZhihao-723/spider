//! Tasks with inputs above the limit, with a real execution manager that registers them over gRPC.

use std::num::NonZeroUsize;
use std::time::Duration;

use rand::Rng;
use spider_core::job::JobState;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskInputOutputIndex;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::TaskId;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_execution_manager::client::GrpcLivenessClient;
use spider_execution_manager::client::GrpcStorageClient;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_execution_manager::runtime::RuntimeError;
use spider_proto_rust::storage::ExecutionManagerLivenessServiceServer;
use spider_proto_rust::storage::MAX_TASK_INSTANCE_MESSAGE_SIZE;
use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::StaleStateError;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::PACKAGE_NAME;
use test_utils::num_executors;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::aggregator_executor_test::ServiceScheduler;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::value;
use crate::task_graph_builder::SubmittedTaskGraph;

/// What a task can get: 4 MiB, of which 64 KiB are left for the rest of the message.
const LIMIT: usize = 4 * 1024 * 1024 - 64 * 1024;

const TIMEOUT: Duration = Duration::from_secs(30);

/// The bytes that the wire format and `MessagePack` add to a text above 64 KiB that is alone in a
/// list: the number of inputs, the length of the input, and the headers of the list and the text.
const TEXT_OVERHEAD: usize = 4 + 4 + 1 + 5;

/// A real execution manager with one real executor.
struct ExecutionManager {
    runtime: JoinHandle<Result<(), RuntimeError>>,
    shutdown_handle: ShutdownHandle,
    server: JoinHandle<Result<(), tonic::transport::Error>>,
}

impl ExecutionManager {
    async fn start(env: &TestEnv) -> anyhow::Result<Self> {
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
        let (runtime, shutdown_handle) = Runtime::create(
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
        Ok(Self {
            runtime: tokio::spawn(runtime.run()),
            shutdown_handle,
            server,
        })
    }

    /// Starts `job_id` and waits for its end.
    ///
    /// # Panics
    ///
    /// Panics if the execution manager ends, or if the job doesn't end in time.
    async fn run_job(&mut self, env: &TestEnv, job_id: JobId) -> anyhow::Result<JobState> {
        env.service.start_job(job_id).await?;
        let end = async {
            loop {
                let state = env.service.get_job_state(job_id).await?;
                if state.is_terminal() {
                    break anyhow::Ok(state);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::select! {
            result = &mut self.runtime => panic!("the execution manager ended: {result:?}"),
            state = tokio::time::timeout(TIMEOUT, end) => state?,
        }
    }

    async fn stop(self) -> anyhow::Result<()> {
        self.shutdown_handle.shut_down_gracefully();
        self.runtime.await??;
        self.server.abort();
        Ok(())
    }
}

fn tdl_context(task_func: &str) -> TdlContext {
    TdlContext {
        package: PACKAGE_NAME.to_owned(),
        task_func: task_func.to_owned(),
    }
}

fn bytes() -> DataTypeDescriptor {
    DataTypeDescriptor::Value(ValueTypeDescriptor::bytes())
}

/// # Returns
///
/// A job with one task that returns its input, a text, with inputs of `size` bytes.
fn echo_job(size: usize) -> anyhow::Result<(SubmittedTaskGraph, TaskGraphInput)> {
    let mut graph = SubmittedTaskGraph::new(None, None)?;
    graph.insert_task(TaskDescriptor {
        tdl_context: tdl_context("sleep_and_echo"),
        execution_policy: Some(ExecutionPolicy {
            max_num_retry: 3,
            ..ExecutionPolicy::default()
        }),
        inputs: vec![bytes()],
        outputs: vec![bytes()],
        input_sources: None,
        wait_for: Vec::new(),
    })?;
    let mut inputs = TaskGraphInputBuilder::new();
    inputs.append_task_input(&["x".repeat(size - TEXT_OVERHEAD)])?;
    Ok((graph, inputs.build()))
}

/// # Returns
///
/// A job with two tasks that return 3 MiB each, and a last one that gets both.
fn collecting_job() -> anyhow::Result<(SubmittedTaskGraph, TaskGraphInput)> {
    let mut graph = SubmittedTaskGraph::new(None, None)?;
    let mut inputs = TaskGraphInputBuilder::new();
    for _ in 0..2 {
        graph.insert_task(TaskDescriptor {
            tdl_context: tdl_context("generate_payload"),
            execution_policy: None,
            inputs: vec![DataTypeDescriptor::Value(ValueTypeDescriptor::int64())],
            outputs: vec![bytes()],
            input_sources: None,
            wait_for: Vec::new(),
        })?;
        inputs.append_task_input(&(3 * 1024 * 1024))?;
    }
    graph.insert_task(TaskDescriptor {
        tdl_context: tdl_context("unused"),
        execution_policy: None,
        inputs: vec![bytes(), bytes()],
        outputs: vec![bytes()],
        input_sources: Some(
            (0..2)
                .map(|task_idx| TaskInputOutputIndex {
                    task_idx,
                    position: 0,
                })
                .collect(),
        ),
        wait_for: Vec::new(),
    })?;
    Ok((graph, inputs.build()))
}

/// # Returns
///
/// A job with two tasks that return 3 MiB each, and a commit task. The outputs are random, because
/// a commit task gets them compressed.
fn committing_job() -> anyhow::Result<(SubmittedTaskGraph, TaskGraphInput)> {
    let commit = TerminationTaskDescriptor {
        tdl_context: tdl_context("echo_aggregator_values"),
        execution_policy: None,
    };
    let mut graph = SubmittedTaskGraph::new(Some(commit), None)?;
    let mut inputs = TaskGraphInputBuilder::new();
    let mut rng = rand::rng();
    for _ in 0..2 {
        graph.insert_task(TaskDescriptor {
            tdl_context: tdl_context("sleep_and_echo"),
            execution_policy: None,
            inputs: vec![bytes()],
            outputs: vec![bytes()],
            input_sources: None,
            wait_for: Vec::new(),
        })?;
        let text: String = (0..3 * 1024 * 1024)
            .map(|_| char::from(rng.random_range(b' '..=b'~')))
            .collect();
        inputs.append_task_input(&[text])?;
    }
    Ok((graph, inputs.build()))
}

#[tokio::test]
#[ignore = "requires MariaDB, `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn too_large_inputs_fail_the_task_and_not_the_execution_manager() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let mut execution_manager = ExecutionManager::start(&env).await?;
    let message = |size: usize| format!("task inputs of {size} bytes, at most {LIMIT}");
    for (what, job, expected_error) in [
        ("5 MiB", echo_job(5 << 20)?, Some(message(5 << 20))),
        ("the limit", echo_job(LIMIT)?, None),
        (
            "a byte more",
            echo_job(LIMIT + 1)?,
            Some(message(LIMIT + 1)),
        ),
        (
            "outputs of other tasks",
            collecting_job()?,
            Some(message(4 + 2 * (4 + 5 + (3 << 20)))),
        ),
        ("a small input", echo_job(100_000)?, None),
    ] {
        let job_id = env.register_job(&job.0, &job.1).await;
        let state = execution_manager.run_job(&env, job_id).await?;
        if let Some(expected_error) = expected_error {
            assert_eq!(state, JobState::Failed, "{what}");
            assert_eq!(
                env.service.get_job_error(job_id).await?,
                expected_error,
                "{what}"
            );
        } else {
            assert_eq!(
                state,
                JobState::Succeeded,
                "{what}: {:?}",
                env.tree_errors(job_id).await
            );
            assert_eq!(env.service.get_job_outputs(job_id).await?.len(), 1);
        }
    }

    let (graph, inputs) = committing_job()?;
    let job_id = env.register_job(&graph, &inputs).await;
    assert_eq!(
        execution_manager.run_job(&env, job_id).await?,
        JobState::Failed
    );
    let error = env.service.get_job_error(job_id).await?;
    let size: usize = error
        .strip_prefix("task inputs of ")
        .and_then(|rest| rest.strip_suffix(&format!(" bytes, at most {LIMIT}")))
        .expect(&error)
        .parse()?;
    assert!((LIMIT + 1..6 << 20).contains(&size), "{size}");
    let (graph, inputs) = echo_job(100_000)?;
    let job_id = env.register_job(&graph, &inputs).await;
    assert_eq!(
        execution_manager.run_job(&env, job_id).await?,
        JobState::Succeeded
    );
    execution_manager.stop().await?;
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cancel_beside_the_failure_of_too_large_inputs_ends_the_job_once() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (graph, inputs) = echo_job(5 << 20)?;
    let job_id = env.start_job(&graph, &inputs).await;
    let pause = env.pause(HookPoint::TaskFailureBeforeSubmit, HookFilter::job(job_id));
    let register = || {
        let (service, execution_manager_id) = (env.service.clone(), env.execution_manager_id);
        async move {
            service
                .create_task_instance(
                    service.session_id(),
                    job_id,
                    TaskId::Index(0),
                    execution_manager_id,
                )
                .await
        }
    };
    let registration = tokio::spawn(register());
    reached(&pause, 1).await;
    assert!(matches!(
        register().await,
        Err(StorageServerError::Cache(CacheError::StaleState(
            StaleStateError::TaskAlreadyTerminated(_)
        )))
    ));
    assert_eq!(env.cancel(job_id).await?, JobState::Cancelled);
    pause.release();
    assert!(matches!(
        join(registration).await,
        Err(StorageServerError::Cache(CacheError::StaleState(
            StaleStateError::JobAlreadyTerminated(JobState::Cancelled)
        )))
    ));
    env.assert_job_state(job_id, JobState::Cancelled).await;

    let next_job_id = env.start_chain_job(1, 1).await;
    assert_eq!(
        env.run_task(next_job_id, 0, &value(1, 0)).await,
        JobState::Succeeded
    );
    env.finish().await;
    Ok(())
}
