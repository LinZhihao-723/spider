//! Tasks that wait at busy execution managers, held over gRPC.

use std::num::NonZeroUsize;
use std::time::Duration;
use std::time::Instant;

use rand::Rng;
use spider_core::job::JobState;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::ExecutionPolicy;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_execution_manager::client::GrpcStorageClient;
use spider_execution_manager::client::StorageClient;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::client::TaskHold;
use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::state::HeldTaskRequest;
use spider_storage::state::MAX_START_DELAY;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::value;

/// Longer than any test takes, but for the limit of storage.
const LONG: Duration = Duration::from_secs(1);

/// How long storage may take for something that shouldn't wait for a time to pass.
const SOON: Duration = Duration::from_millis(500);

struct Fixture {
    env: TestEnv,
    endpoint: Endpoint,
    client: GrpcStorageClient,
    _server: JoinHandle<Result<(), tonic::transport::Error>>,
}

impl Fixture {
    async fn start() -> anyhow::Result<Self> {
        let env = TestEnv::start_keeping_task_instances().await;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        let shutdown_handle = env.runtime.get_shutdown_handle();
        let grpc = GrpcServiceState::new(env.service.clone(), shutdown_handle.clone());
        let server = tokio::spawn(
            Server::builder()
                .add_service(TaskInstanceManagementServiceServer::new(grpc))
                .serve_with_incoming_shutdown(TcpIncoming::from(listener), async move {
                    shutdown_handle.cancelled().await;
                }),
        );
        let client = GrpcStorageClient::connect(endpoint.clone(), NonZeroUsize::MIN).await?;
        Ok(Self {
            env,
            endpoint,
            client,
            _server: server,
        })
    }

    /// Starts a job whose tasks may only have one instance at a time.
    async fn start_job(&self, num_tasks: usize, with_cleanup: bool) -> JobId {
        let policy = ExecutionPolicy {
            max_num_instances: 1,
            max_num_retry: 0,
            ..ExecutionPolicy::default()
        };
        self.env
            .start_independent_job(num_tasks, policy, with_cleanup)
            .await
    }

    async fn hold(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        max_wait: Duration,
    ) -> Result<(ExecutionContext, TaskHold), StorageResponseError> {
        hold(&self.client, &self.env, job_id, task_index, max_wait).await
    }

    async fn report(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        context: &ExecutionContext,
    ) -> Result<(), StorageResponseError> {
        let outputs =
            spider_core::types::io::TaskOutputsSerializer::from_tuple(&(value(1, task_index),))
                .expect("the outputs should be serializable");
        self.client
            .report_task_success(
                job_id,
                TaskId::Index(task_index),
                context.task_instance_id,
                self.env.execution_manager_id,
                self.env.service.session_id(),
                TaskSuccessOutcome::Regular {
                    serialized_outputs: outputs,
                    children: Vec::new(),
                    serialized_aggregator_updates: Vec::new(),
                    serialized_aggregator_maps: Vec::new(),
                },
            )
            .await
    }

    /// Checks that the task is published again within `limit`, and that its first instance doesn't
    /// count any more, then runs it.
    async fn assert_runs_elsewhere(
        &self,
        job_id: JobId,
        first: &ExecutionContext,
        limit: Duration,
    ) {
        let start = Instant::now();
        assert_eq!(self.env.poll_ready_tasks(job_id, 1).await, [0]);
        let elapsed = start.elapsed();
        assert!(elapsed < limit, "it took {elapsed:?}");
        let error = self
            .report(job_id, 0, first)
            .await
            .expect_err("the instance should be gone");
        assert!(matches!(error, StorageResponseError::CacheStale(_)));
        assert_eq!(
            self.env.run_task(job_id, 0, &value(1, 0)).await,
            JobState::Succeeded
        );
        self.env.assert_lanes_empty().await;
    }
}

async fn hold(
    client: &GrpcStorageClient,
    env: &TestEnv,
    job_id: JobId,
    task_index: TaskIndex,
    max_wait: Duration,
) -> Result<(ExecutionContext, TaskHold), StorageResponseError> {
    client
        .hold_task_instance(
            job_id,
            task_index,
            env.execution_manager_id,
            env.service.session_id(),
            max_wait,
        )
        .await
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_held_task_that_starts_is_an_ordinary_instance() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let (context, held) = fixture.hold(job_id, 0, Duration::from_millis(100)).await?;
    let error = fixture.hold(job_id, 0, LONG).await.err();
    assert!(
        matches!(error, Some(StorageResponseError::CacheStale(_))),
        "a held task should count as an instance: {error:?}"
    );
    assert!(held.start());

    // Longer than storage keeps a task that doesn't start.
    tokio::time::sleep(Duration::from_millis(200) + MAX_START_DELAY).await;
    fixture.env.assert_lanes_empty().await;
    fixture.report(job_id, 0, &context).await?;
    fixture
        .env
        .wait_for_job_state(job_id, JobState::Succeeded)
        .await;
    fixture.env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_task_that_is_given_back_runs_elsewhere_at_once() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let (context, held) = fixture.hold(job_id, 0, LONG).await?;
    drop(held);
    fixture.assert_runs_elsewhere(job_id, &context, SOON).await;
    fixture.env.finish().await;
    Ok(())
}

/// The execution manager starts the task in time, but storage hears of it much later.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_task_with_a_late_start_message_runs_once() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let request = HeldTaskRequest {
        session_id: fixture.env.service.session_id(),
        job_id,
        task_index: 0,
        execution_manager_id: fixture.env.execution_manager_id,
        max_wait: Duration::from_millis(10),
    };
    let start = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        true
    };
    let (context, _revoked) = fixture
        .env
        .service
        .hold_task_instance(request, start)
        .await?;
    tokio::time::sleep(Duration::from_millis(100)).await;
    fixture.env.assert_lanes_empty().await;
    fixture.report(job_id, 0, &context).await?;
    fixture
        .env
        .wait_for_job_state(job_id, JobState::Succeeded)
        .await;
    fixture.env.assert_lanes_empty().await;
    fixture.env.finish().await;
    Ok(())
}

/// The execution manager neither starts the task nor gives it back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_task_that_waits_too_long_runs_elsewhere_and_cannot_start() -> anyhow::Result<()> {
    const MAX_WAIT: Duration = Duration::from_millis(200);

    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let start = Instant::now();
    let (context, held) = fixture.hold(job_id, 0, MAX_WAIT).await?;
    fixture
        .assert_runs_elsewhere(job_id, &context, MAX_WAIT + MAX_START_DELAY + SOON)
        .await;
    assert!(start.elapsed() >= MAX_WAIT + MAX_START_DELAY);
    assert!(!held.start());
    fixture.env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn the_task_of_a_lost_execution_manager_runs_elsewhere_at_once() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let lost_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let endpoint = fixture.endpoint.clone();
    let client = lost_runtime
        .spawn(async move { GrpcStorageClient::connect(endpoint, NonZeroUsize::MIN).await })
        .await??;
    let (em_id, session_id) = (
        fixture.env.execution_manager_id,
        fixture.env.service.session_id(),
    );
    let (context, held) = lost_runtime
        .spawn(async move {
            client
                .hold_task_instance(job_id, 0, em_id, session_id, LONG)
                .await
        })
        .await??;
    lost_runtime.shutdown_background();
    fixture.assert_runs_elsewhere(job_id, &context, SOON).await;
    assert!(!held.start());
    fixture.env.finish().await;
    Ok(())
}

/// The manager has several executors, so it holds several tasks. Its running ones don't end because
/// it lost the connections of those.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn all_held_tasks_of_a_lost_execution_manager_run_elsewhere_at_once() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 8;

    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(NUM_TASKS, false).await;
    let lost_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let endpoint = fixture.endpoint.clone();
    let (em_id, session_id) = (
        fixture.env.execution_manager_id,
        fixture.env.service.session_id(),
    );
    let held = lost_runtime
        .spawn(async move {
            let client = GrpcStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
            let holds = (0..NUM_TASKS).map(|task_index| {
                let client = client.clone();
                async move {
                    client
                        .hold_task_instance(job_id, task_index, em_id, session_id, LONG)
                        .await
                }
            });
            anyhow::Ok(futures_util::future::try_join_all(holds).await?)
        })
        .await??;
    let (running, held): (Vec<_>, Vec<_>) = held
        .into_iter()
        .enumerate()
        .partition(|(task_index, _)| task_index % 2 == 0);
    let mut contexts = Vec::new();
    for (task_index, (context, hold)) in running {
        assert!(hold.start());
        contexts.push((task_index, context));
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    lost_runtime.shutdown_background();

    let start = Instant::now();
    let mut given_back = fixture.env.poll_ready_tasks(job_id, NUM_TASKS / 2).await;
    assert!(start.elapsed() < SOON);
    given_back.sort_unstable();
    let expected: Vec<_> = held.iter().map(|(task_index, _)| *task_index).collect();
    assert_eq!(given_back, expected);
    for (_, (_, hold)) in held {
        assert!(!hold.start());
    }
    fixture.env.assert_lanes_empty().await;
    for (task_index, context) in contexts {
        fixture.report(job_id, task_index, &context).await?;
    }
    for task_index in given_back {
        fixture
            .env
            .run_task(job_id, task_index, &value(1, task_index))
            .await;
    }
    fixture
        .env
        .wait_for_job_state(job_id, JobState::Succeeded)
        .await;
    fixture.env.finish().await;
    Ok(())
}

/// Execution managers ask for tasks of jobs that are cancelled at any moment after the first task
/// is held. Once the cancel is answered, no task that waits can start, and the last task is
/// refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn no_held_task_starts_after_the_answer_to_a_cancel() -> anyhow::Result<()> {
    const NUM_JOBS: usize = 150;
    const NUM_TASKS: usize = 8;
    const LAST_TASK: usize = NUM_TASKS - 1;

    let fixture = Fixture::start().await?;
    let (mut num_held, mut num_refused) = (0, 0);
    for index in 0..NUM_JOBS {
        let job_id = fixture.start_job(NUM_TASKS, index % 2 == 0).await;
        let (is_first_held, is_cancelled) = (Notify::new(), Notify::new());
        let holds = futures_util::future::join_all((0..NUM_TASKS).map(|task_index| {
            let delay = Duration::from_micros(rand::rng().random_range(0..6_000));
            let (fixture, is_first_held, is_cancelled) = (&fixture, &is_first_held, &is_cancelled);
            async move {
                match task_index {
                    0 => {
                        let held = fixture.hold(job_id, 0, LONG).await;
                        is_first_held.notify_one();
                        return held;
                    }
                    LAST_TASK => is_cancelled.notified().await,
                    _ => tokio::time::sleep(delay).await,
                }
                fixture.hold(job_id, task_index, LONG).await
            }
        }));
        let cancel = async {
            is_first_held.notified().await;
            tokio::time::sleep(Duration::from_millis(index as u64 % 4)).await;
            let cancelled = fixture.env.service.cancel_job(job_id).await;
            is_cancelled.notify_one();
            cancelled
        };
        // A hold is only looked at after the cancel is answered.
        let (holds, cancelled) = tokio::join!(holds, cancel);
        assert!(matches!(
            cancelled?,
            JobState::Cancelled | JobState::CleanupReady
        ));
        for held in holds {
            match held {
                Ok((_, held)) => {
                    num_held += 1;
                    assert!(!held.start(), "a task of a cancelled job started");
                }
                Err(error) => {
                    num_refused += 1;
                    assert!(
                        matches!(error, StorageResponseError::CacheStale(_)),
                        "{error:?}"
                    );
                }
            }
        }
    }
    println!("{num_held} held, {num_refused} refused");
    assert!(num_held >= NUM_JOBS && num_refused >= NUM_JOBS);
    fixture.env.finish().await;
    Ok(())
}

const MAX_WAIT: Duration = Duration::from_millis(300);

/// The execution manager hangs, so it can't be told about the cancel.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_cancel_waits_for_a_hanging_execution_manager_until_its_time_is_over()
-> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    for of_child in [false, true] {
        cancel_with_a_hanging_execution_manager(&fixture, of_child).await?;
    }
    fixture.env.finish().await;
    Ok(())
}

/// Cancels a root job whose only running task, or that of its child, is held.
async fn cancel_with_a_hanging_execution_manager(
    fixture: &Fixture,
    of_child: bool,
) -> anyhow::Result<()> {
    let root_id = fixture.env.start_root(&JobShape::ONE_TASK).await;
    let job_id = if of_child {
        fixture
            .env
            .register_children(root_id, &value(1, 0), &[JobShape::ONE_TASK])
            .await[0]
    } else {
        root_id
    };
    let hanging_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let (em_id, session_id) = (
        fixture.env.execution_manager_id,
        fixture.env.service.session_id(),
    );
    let endpoint = fixture.endpoint.clone();
    let held = hanging_runtime
        .spawn(async move {
            let client = GrpcStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
            let held = client
                .hold_task_instance(job_id, 0, em_id, session_id, MAX_WAIT)
                .await?;
            anyhow::Ok((client, held))
        })
        .await??;
    hanging_runtime.spawn(async { std::thread::sleep(Duration::from_secs(3)) });
    tokio::time::sleep(Duration::from_millis(50)).await;

    let start = Instant::now();
    assert_eq!(
        fixture.env.service.cancel_job(root_id).await?,
        JobState::Cancelled
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed > MAX_WAIT && elapsed < MAX_WAIT + MAX_START_DELAY + SOON,
        "the cancel took {elapsed:?}"
    );
    let (_client, (_, held)) = held;
    assert!(!held.start(), "a task of a cancelled job started");
    hanging_runtime.shutdown_background();
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn the_held_tasks_of_a_failed_job_are_revoked() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(2, false).await;
    let (_, held) = fixture.hold(job_id, 1, LONG).await?;
    let instance = fixture.env.create_instance(job_id, TaskId::Index(0)).await;
    let state = fixture
        .env
        .task_failure(job_id, TaskId::Index(0), instance, "failure")
        .await?;
    assert_eq!(state, JobState::Failed);
    tokio::time::timeout(SOON, held.ended()).await?;
    assert!(!held.start());
    fixture.env.assert_lanes_empty().await;
    fixture.env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_hold_of_an_old_session_or_for_too_long_is_refused() -> anyhow::Result<()> {
    let fixture = Fixture::start().await?;
    let job_id = fixture.start_job(1, false).await;
    let old_session = fixture
        .client
        .hold_task_instance(
            job_id,
            0,
            fixture.env.execution_manager_id,
            fixture.env.service.session_id() - 1,
            LONG,
        )
        .await
        .err();
    assert!(
        matches!(old_session, Some(StorageResponseError::StaleSession(_))),
        "{old_session:?}"
    );
    let too_long = fixture.hold(job_id, 0, 2 * LONG).await.err();
    assert!(
        matches!(too_long, Some(StorageResponseError::InvalidInput(_))),
        "{too_long:?}"
    );
    fixture.env.finish().await;
    Ok(())
}
