//! Clients that wait for the end of a job over gRPC.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_client::JobProgress;
use spider_client::SpiderClient;
use spider_client::error::ClientError;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_proto_rust::storage::JobOrchestrationServiceServer;
use spider_proto_rust::storage::ResourceGroupManagementServiceServer;
use spider_storage::DEFAULT_MAX_PENDING_RESET_STREAMS;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::grpc::create_server;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::task::JoinSet;
use tonic::transport::Endpoint;
use tonic::transport::server::TcpIncoming;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::task_outputs;
use crate::runtime_infra::value;

/// Longer than any test takes, so a wait that ends by its time is noticed.
const LONG: Duration = Duration::from_secs(600);

/// How long a test waits for a wait that should end at once.
const TIMEOUT: Duration = Duration::from_secs(30);

type ServerHandle = JoinHandle<Result<(), tonic::transport::Error>>;

type Wait = JoinHandle<Result<JobProgress, ClientError>>;

/// Serves the calls of clients for `env` on `port`, or on any port if it is 0, until its runtime
/// shuts down.
///
/// # Returns
///
/// A tuple on success, containing:
///
/// * The port.
/// * The handle of the server.
pub async fn serve(env: &TestEnv, port: u16) -> anyhow::Result<(u16, ServerHandle)> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    let port = listener.local_addr()?.port();
    let shutdown_handle = env.runtime.get_shutdown_handle();
    let grpc = GrpcServiceState::new(env.service.clone(), shutdown_handle.clone());
    let server = tokio::spawn(
        create_server(DEFAULT_MAX_PENDING_RESET_STREAMS)
            .add_service(JobOrchestrationServiceServer::new(grpc.clone()))
            .add_service(ResourceGroupManagementServiceServer::new(grpc))
            .serve_with_incoming_shutdown(TcpIncoming::from(listener), async move {
                shutdown_handle.cancelled().await;
            }),
    );
    Ok((port, server))
}

pub async fn connect(port: u16, pool_size: usize) -> anyhow::Result<SpiderClient> {
    let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{port}"))?;
    let pool_size = NonZeroUsize::new(pool_size).expect("a pool should have a connection");
    Ok(SpiderClient::builder(endpoint)
        .pool_size(pool_size)
        .connect()
        .await?)
}

/// Forwards connections to a port until they are cut.
struct Proxy {
    port: u16,
    connections: JoinSet<()>,
    listener: TcpListener,
    target: u16,
}

impl Proxy {
    async fn start(target: u16) -> anyhow::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        Ok(Self {
            port: listener.local_addr()?.port(),
            connections: JoinSet::new(),
            listener,
            target,
        })
    }

    async fn forward_during<OutputType>(
        &mut self,
        body: impl Future<Output = OutputType>,
    ) -> OutputType {
        tokio::pin!(body);
        loop {
            tokio::select! {
                output = &mut body => return output,
                accepted = self.listener.accept() => {
                    let (mut client, _) = accepted.expect("the proxy should accept");
                    let target = self.target;
                    self.connections.spawn(async move {
                        if let Ok(mut server) = TcpStream::connect(("127.0.0.1", target)).await {
                            let _ = tokio::io::copy_bidirectional(&mut client, &mut server).await;
                        }
                    });
                }
            }
        }
    }

    async fn cut(&mut self) {
        self.connections.shutdown().await;
    }
}

/// What a [`BackgroundProxy`] does with the connections that it has.
#[derive(Clone, Copy)]
pub enum Break {
    /// Closes them.
    Cut,

    /// Still forwards what the client sends, but nothing that it gets.
    LoseAnswers,

    /// Forwards nothing more, but keeps them open, like a machine that has lost its power.
    Silence,
}

/// Forwards connections to a port in tasks of its own, until they are broken. New ones work.
pub struct BackgroundProxy {
    pub port: u16,
    num_connections: Arc<AtomicUsize>,
    breaks: watch::Sender<Break>,
    _tasks: JoinSet<()>,
}

impl BackgroundProxy {
    pub async fn start(target: u16) -> anyhow::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let num_connections = Arc::<AtomicUsize>::default();
        let breaks = watch::Sender::new(Break::Cut);
        let mut tasks = JoinSet::new();
        tasks.spawn({
            let (num_connections, breaks) = (num_connections.clone(), breaks.clone());
            async move {
                let mut connections = JoinSet::new();
                loop {
                    let (mut client, _) = listener.accept().await.expect("the proxy should accept");
                    num_connections.fetch_add(1, Ordering::Relaxed);
                    let mut breaks = breaks.subscribe();
                    connections.spawn(async move {
                        let Ok(mut server) = TcpStream::connect(("127.0.0.1", target)).await else {
                            return;
                        };
                        tokio::select! {
                            _ = tokio::io::copy_bidirectional(&mut client, &mut server) => return,
                            _ = breaks.changed() => {}
                        }
                        let how = *breaks.borrow();
                        if matches!(how, Break::LoseAnswers) {
                            let _ = tokio::io::copy(&mut client, &mut server).await;
                        }
                        if matches!(how, Break::Silence) {
                            std::future::pending::<()>().await;
                        }
                    });
                }
            }
        });
        Ok(Self {
            port,
            num_connections,
            breaks,
            _tasks: tasks,
        })
    }

    pub fn break_connections(&self, how: Break) {
        self.breaks.send_replace(how);
    }
}

fn spawn_wait(client: &SpiderClient, job_id: JobId, wait: Duration) -> Wait {
    let client = client.clone();
    tokio::spawn(async move { client.wait_job(job_id, wait).await })
}

/// # Panics
///
/// Panics if `wait` doesn't end in time, or fails.
async fn end_of(wait: Wait, what: &str) -> JobProgress {
    tokio::time::timeout(TIMEOUT, join(wait))
        .await
        .unwrap_or_else(|_| panic!("{what}: the wait should end"))
        .unwrap_or_else(|error| panic!("{what}: {error}"))
}

fn succeeded(output: &[u8]) -> JobProgress {
    JobProgress {
        state: JobState::Succeeded,
        outputs: Some(task_outputs([output])),
        error: None,
    }
}

fn failed(message: &str) -> JobProgress {
    JobProgress {
        state: JobState::Failed,
        outputs: None,
        error: Some(message.to_owned()),
    }
}

const fn without_result(state: JobState) -> JobProgress {
    JobProgress {
        state,
        outputs: None,
        error: None,
    }
}

async fn fail_job(env: &TestEnv, job_id: JobId, message: &str) -> anyhow::Result<()> {
    let task_id = TaskId::Index(0);
    let instance_id = env.create_instance(job_id, task_id).await;
    let state = env
        .task_failure(job_id, task_id, instance_id, message)
        .await?;
    assert_eq!(state, JobState::Failed);
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_wait_ends_with_the_job_and_its_result() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let (graph, inputs) = JobShape::ONE_TASK.build();
    let output = value(1, 0);

    let succeeding = env.register_job(&graph, &inputs).await;
    assert_eq!(
        client.wait_job(succeeding, Duration::ZERO).await?,
        without_result(JobState::Ready)
    );
    let since_before_the_start = spawn_wait(&client, succeeding, LONG);
    tokio::time::sleep(Duration::from_millis(100)).await;
    env.service.start_job(succeeding).await?;
    assert_eq!(env.poll_ready_tasks(succeeding, 1).await, [0]);
    let clock = Instant::now();
    assert_eq!(
        client
            .wait_job(succeeding, Duration::from_millis(300))
            .await?,
        without_result(JobState::Running)
    );
    let elapsed = clock.elapsed();
    assert!(
        (Duration::from_millis(300)..Duration::from_secs(5)).contains(&elapsed),
        "{elapsed:?}"
    );
    assert!(!since_before_the_start.is_finished());
    assert_eq!(
        env.run_task(succeeding, 0, &output).await,
        JobState::Succeeded
    );
    assert_eq!(
        end_of(since_before_the_start, "success").await,
        succeeded(&output)
    );

    let failing = env.start_root(&JobShape::ONE_TASK).await;
    let wait = spawn_wait(&client, failing, LONG);
    tokio::time::sleep(Duration::from_millis(100)).await;
    fail_job(&env, failing, "division by zero").await?;
    assert_eq!(end_of(wait, "failure").await, failed("division by zero"));

    let cancelled = env
        .start_root(&JobShape {
            with_cleanup: true,
            ..JobShape::ONE_TASK
        })
        .await;
    let wait = spawn_wait(&client, cancelled, LONG);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(client.cancel_job(cancelled).await?, JobState::CleanupReady);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!wait.is_finished(), "the cleanup task still has to run");
    env.run_cleanups(&[cancelled]).await;
    assert_eq!(
        end_of(wait, "cancel").await,
        without_result(JobState::Cancelled)
    );

    let parent = env.start_root(&JobShape::ONE_TASK).await;
    let wait = spawn_wait(&client, parent, LONG);
    let children = env
        .register_children(parent, &output, &[JobShape::ONE_TASK])
        .await;
    assert!(matches!(
        client.wait_job(children[0], LONG).await,
        Err(ClientError::InvalidArgument(_))
    ));
    assert!(!wait.is_finished(), "a child still has to run");
    env.run_task(children[0], 0, &value(2, 0)).await;
    assert_eq!(end_of(wait, "parent").await, succeeded(&output));

    let unknown = JobId::from(u64::from(u32::MAX));
    assert!(matches!(
        client.wait_job(unknown, LONG).await,
        Err(ClientError::JobNotFound)
    ));

    let ended = [
        (succeeding, succeeded(&output)),
        (failing, failed("division by zero")),
        (cancelled, without_result(JobState::Cancelled)),
    ];
    for (job_id, expected) in &ended {
        assert_eq!(client.wait_job(*job_id, LONG).await?, *expected);
    }
    env.runtime.get_shutdown_handle().shut_down_gracefully();
    join(server).await?;
    let env = env.restart().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    for (job_id, expected) in &ended {
        env.assert_not_cached(*job_id, "after a restart").await;
        assert_eq!(client.wait_job(*job_id, LONG).await?, *expected);
    }
    assert!(matches!(
        client.wait_job(children[0], LONG).await,
        Err(ClientError::InvalidArgument(_))
    ));
    let without_time: JoinSet<_> = (0..100)
        .map(|_| {
            let (client, child) = (client.clone(), children[0]);
            async move { client.wait_job(child, Duration::ZERO).await }
        })
        .collect();
    for result in without_time.join_all().await {
        assert!(
            matches!(result, Err(ClientError::InvalidArgument(_))),
            "{result:?}"
        );
    }
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_wait_outlives_lost_connections_and_a_restart_of_storage() -> anyhow::Result<()> {
    const NUM_CUTS: usize = 3;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let mut proxy = Proxy::start(port).await?;
    let proxy_port = proxy.port;
    let client = proxy.forward_during(connect(proxy_port, 1)).await?;
    let job_id = env.start_root(&JobShape::ONE_TASK).await;
    let wait = spawn_wait(&client, job_id, LONG);
    for _ in 0..NUM_CUTS {
        proxy
            .forward_during(tokio::time::sleep(Duration::from_millis(500)))
            .await;
        assert!(!wait.is_finished());
        proxy.cut().await;
    }
    proxy
        .forward_during(tokio::time::sleep(Duration::from_millis(500)))
        .await;

    env.runtime.get_shutdown_handle().shut_down_gracefully();
    let clock = Instant::now();
    proxy.forward_during(join(server)).await?;
    assert!(
        clock.elapsed() < Duration::from_secs(5),
        "a wait shouldn't hold up the end of the service"
    );
    let stopped = proxy.forward_during(env.stop()).await;
    proxy
        .forward_during(tokio::time::sleep(Duration::from_secs(1)))
        .await;
    assert!(!wait.is_finished());
    let env = stopped.start(TestHooks::default()).await;
    let (_, server) = serve(&env, port).await?;
    let output = value(1, 0);
    let end = proxy
        .forward_during(async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert!(!wait.is_finished());
            assert_eq!(env.run_task(job_id, 0, &output).await, JobState::Succeeded);
            end_of(wait, "after a restart").await
        })
        .await;
    assert_eq!(end, succeeded(&output));
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_thousand_waits_block_nobody() -> anyhow::Result<()> {
    const NUM_WAITS: usize = 1000;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let output = value(1, 0);
    let succeeding = env.start_root(&JobShape::ONE_TASK).await;
    let failing = env.start_root(&JobShape::ONE_TASK).await;
    let given_up = env.start_root(&JobShape::ONE_TASK).await;
    let spawn_waits = |job_id| -> Vec<Wait> {
        (0..NUM_WAITS)
            .map(|_| spawn_wait(&client, job_id, LONG))
            .collect()
    };
    let waits = [spawn_waits(succeeding), spawn_waits(failing)];
    let dropped = spawn_waits(given_up);
    tokio::time::sleep(Duration::from_secs(1)).await;
    for wait in &dropped {
        wait.abort();
    }

    let (graph, inputs) = JobShape::ONE_TASK.build();
    let clock = Instant::now();
    for _ in 0..20 {
        let job_id = client
            .submit_job(env.resource_group_id, &graph, &inputs)
            .await?;
        client.start_job(job_id).await?;
        assert_eq!(env.poll_ready_tasks(job_id, 1).await, [0]);
        assert_eq!(client.get_job_state(job_id).await?, JobState::Running);
        assert_eq!(client.cancel_job(job_id).await?, JobState::Cancelled);
    }
    assert!(clock.elapsed() < Duration::from_secs(10));

    assert!(waits.iter().flatten().all(|wait| !wait.is_finished()));
    env.run_task(succeeding, 0, &output).await;
    fail_job(&env, failing, "no").await?;
    let [succeeding_waits, failing_waits] = waits;
    for wait in succeeding_waits {
        assert_eq!(end_of(wait, "success").await, succeeded(&output));
    }
    for wait in failing_waits {
        assert_eq!(end_of(wait, "failure").await, failed("no"));
    }
    assert_eq!(client.get_job_state(given_up).await?, JobState::Running);
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_wait_notices_an_end_right_after_it_read_the_state() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let output = value(1, 0);
    let job_id = env.start_root(&JobShape::ONE_TASK).await;
    let pause = env.pause(HookPoint::JobWaitAfterStateRead, HookFilter::job(job_id));
    let service = env.service.clone();
    let wait = tokio::spawn(async move { service.wait_job(job_id, LONG).await });
    reached(&pause, 1).await;
    assert_eq!(env.run_task(job_id, 0, &output).await, JobState::Succeeded);
    pause.release();
    let progress = tokio::time::timeout(TIMEOUT, join(wait)).await??;
    assert_eq!(progress, succeeded(&output));
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_wait_notices_a_silent_connection() -> anyhow::Result<()> {
    let env = TestEnv::start_keeping_task_instances().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect(proxy.port, 1).await?;
    let output = value(1, 0);
    let job_id = env.start_root(&JobShape::ONE_TASK).await;
    let waits = [Duration::from_secs(3), LONG].map(|wait| spawn_wait(&client, job_id, wait));
    tokio::time::sleep(Duration::from_secs(1)).await;
    proxy.break_connections(Break::Silence);
    assert_eq!(env.run_task(job_id, 0, &output).await, JobState::Succeeded);
    let ends = async {
        for wait in waits {
            assert_eq!(wait.await??, succeeded(&output));
        }
        anyhow::Ok(())
    };
    tokio::time::timeout(Duration::from_secs(45), ends).await??;
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn calls_that_change_nothing_outlive_lost_connections() -> anyhow::Result<()> {
    const NUM_CLIENTS: usize = 512;
    const NUM_CUTS: usize = 20;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect(proxy.port, 8).await?;
    let job_id = env.start_root(&JobShape::ONE_TASK).await;
    // Its large response is often cut in the middle.
    let ended = env.start_root(&JobShape::ONE_TASK).await;
    let output = vec![7; 1 << 20];
    assert_eq!(env.run_task(ended, 0, &output).await, JobState::Succeeded);
    let expected_end = Arc::new(succeeded(&output));
    let is_over = Arc::new(AtomicBool::new(false));
    let mut clients = JoinSet::new();
    for index in 0..NUM_CLIENTS {
        let (client, is_over) = (client.clone(), is_over.clone());
        let expected_end = expected_end.clone();
        clients.spawn(async move {
            while !is_over.load(Ordering::Relaxed) {
                let result = if index % 8 == 0 {
                    let end = client.wait_job(ended, LONG).await;
                    end.map(|end| assert!(end == *expected_end))
                } else if index % 2 == 0 {
                    let end = client.wait_job(job_id, Duration::from_millis(5)).await;
                    end.map(|end| assert_eq!(end.state, JobState::Running))
                } else {
                    let state = client.get_job_state(job_id).await;
                    state.map(|state| assert_eq!(state, JobState::Running))
                };
                match result {
                    Ok(()) => {}
                    Err(error) => return Some((index, error)),
                }
            }
            None
        });
    }
    for _ in 0..NUM_CUTS {
        tokio::time::sleep(Duration::from_millis(150)).await;
        proxy.break_connections(Break::Cut);
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    is_over.store(true, Ordering::Relaxed);
    let errors: Vec<_> = clients.join_all().await.into_iter().flatten().collect();
    assert!(
        errors.is_empty(),
        "{} of {NUM_CLIENTS} clients failed: {:?}",
        errors.len(),
        &errors[..errors.len().min(5)]
    );
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submission_that_was_never_sent_is_repeated() -> anyhow::Result<()> {
    const NUM_CLIENTS: usize = 64;
    const NUM_CUTS: usize = 20;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect(proxy.port, 1).await?;
    let is_over = Arc::new(AtomicBool::new(false));
    let mut clients = JoinSet::new();
    for _ in 0..NUM_CLIENTS {
        let (client, is_over) = (client.clone(), is_over.clone());
        let resource_group_id = env.resource_group_id;
        clients.spawn(async move {
            let (graph, inputs) = JobShape::ONE_TASK.build();
            let (mut num_jobs, mut errors) = (0, Vec::new());
            while !is_over.load(Ordering::Relaxed) {
                match client.submit_job(resource_group_id, &graph, &inputs).await {
                    Ok(_) => num_jobs += 1,
                    Err(error) => errors.push(error),
                }
            }
            (num_jobs, errors)
        });
    }
    for _ in 0..NUM_CUTS {
        tokio::time::sleep(Duration::from_millis(150)).await;
        proxy.break_connections(Break::Cut);
    }
    is_over.store(true, Ordering::Relaxed);
    let (num_jobs, errors): (Vec<usize>, Vec<_>) = clients.join_all().await.into_iter().unzip();
    let errors: Vec<_> = errors.into_iter().flatten().collect();
    println!(
        "{} jobs, {} errors",
        num_jobs.iter().sum::<usize>(),
        errors.len()
    );
    for error in errors {
        assert!(
            matches!(&error, ClientError::Transport(message) if !message.contains("canceled")),
            "{error:?}"
        );
    }
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn waits_that_are_given_up_at_once_keep_the_connection() -> anyhow::Result<()> {
    const NUM_BURSTS: usize = 20;
    const BURST_SIZE: usize = 1000;
    const NUM_WAITS: usize = 32;
    /// One for jobs and one for resource groups.
    const NUM_CONNECTIONS: usize = 2;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect(proxy.port, 1).await?;
    let output = value(1, 0);
    let job_id = env.start_root(&JobShape::ONE_TASK).await;
    let given_up = env.start_root(&JobShape::ONE_TASK).await;
    let waits: Vec<Wait> = (0..NUM_WAITS)
        .map(|_| spawn_wait(&client, job_id, LONG))
        .collect();
    tokio::time::sleep(Duration::from_millis(200)).await;
    for burst in 0..NUM_BURSTS {
        let time = Duration::from_millis((burst % 2) as u64);
        let mut burst = JoinSet::new();
        for _ in 0..BURST_SIZE {
            let client = client.clone();
            burst.spawn(async move {
                let _ = tokio::time::timeout(time, client.wait_job(given_up, LONG)).await;
            });
        }
        burst.join_all().await;
        assert_eq!(client.get_job_state(given_up).await?, JobState::Running);
    }
    assert_eq!(
        proxy.num_connections.load(Ordering::Relaxed),
        NUM_CONNECTIONS
    );
    env.run_task(job_id, 0, &output).await;
    for wait in waits {
        assert_eq!(end_of(wait, "success").await, succeeded(&output));
    }
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_wait_says_that_the_outputs_are_too_large() -> anyhow::Result<()> {
    const OUTPUT_SIZE: usize = 2 << 20;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let job_id = env
        .start_root(&JobShape {
            num_tasks: 2,
            ..JobShape::ONE_TASK
        })
        .await;
    let mut generator = StdRng::seed_from_u64(7);
    for index in 0..2 {
        let output: Vec<u8> = (0..OUTPUT_SIZE).map(|_| generator.random()).collect();
        env.run_task(job_id, index, &output).await;
    }
    assert_eq!(client.get_job_state(job_id).await?, JobState::Succeeded);
    for error in [
        client.wait_job(job_id, LONG).await.map(drop),
        client.get_job_outputs(job_id).await.map(drop),
    ] {
        assert!(
            matches!(&error, Err(ClientError::ResponseTooLarge(_))),
            "{error:?}"
        );
    }
    server.abort();
    env.finish().await;
    Ok(())
}
