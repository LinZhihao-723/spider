//! Calls that change something and whose answers get lost.

use std::num::NonZeroUsize;
use std::time::Duration;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_client::SpiderClient;
use spider_client::error::ClientError;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use tokio::task::JoinHandle;
use tonic::transport::Endpoint;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::wait_job_test::BackgroundProxy;
use crate::wait_job_test::Break;
use crate::wait_job_test::connect;
use crate::wait_job_test::serve;

/// How long a test waits for something that should happen soon.
const TIMEOUT: Duration = Duration::from_secs(60);

async fn connect_with_keep_alive(port: u16) -> anyhow::Result<SpiderClient> {
    const KEEP_ALIVE: Duration = Duration::from_secs(1);

    let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{port}"))?;
    Ok(SpiderClient::builder(endpoint)
        .pool_size(NonZeroUsize::MIN)
        .keep_alive(KEEP_ALIVE, KEEP_ALIVE)
        .connect()
        .await?)
}

async fn job_states(env: &TestEnv) -> anyhow::Result<Vec<JobState>> {
    Ok(
        sqlx::query_scalar("SELECT `state` FROM `jobs` ORDER BY `id`;")
            .fetch_all(&env.pool)
            .await?,
    )
}

/// Submits a job, and also starts it if `is_started`, in a task of its own.
///
/// # Returns
///
/// The handle of the task.
fn spawn_submission(
    env: &TestEnv,
    client: &SpiderClient,
    is_started: bool,
) -> JoinHandle<Result<JobId, ClientError>> {
    let (client, resource_group_id) = (client.clone(), env.resource_group_id);
    tokio::spawn(async move {
        let (graph, inputs) = JobShape::ONE_TASK.build();
        if is_started {
            let mut token = SubmissionToken::generate();
            client
                .submit_and_start_job(resource_group_id, &graph, &inputs, &mut token)
                .await
                .map(|submitted| submitted.job_id)
        } else {
            client.submit_job(resource_group_id, &graph, &inputs).await
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submission_on_a_silent_connection_makes_one_job() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect_with_keep_alive(proxy.port).await?;
    let unknown = JobId::from(u64::from(u32::MAX));
    let mut expected_states = Vec::new();
    for (is_started, state) in [(true, JobState::Running), (false, JobState::Ready)] {
        assert!(matches!(
            client.get_job_state(unknown).await,
            Err(ClientError::JobNotFound)
        ));
        proxy.break_connections(Break::LoseAnswers);
        let result =
            tokio::time::timeout(TIMEOUT, join(spawn_submission(&env, &client, is_started)))
                .await?;
        expected_states.push(state);
        assert_eq!(job_states(&env).await?, expected_states, "{result:?}");
        if is_started {
            assert_eq!(client.get_job_state(result?).await?, state);
        } else {
            assert!(
                matches!(result, Err(ClientError::Transport(_))),
                "{result:?}"
            );
        }
    }
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submission_with_a_token_makes_one_job_after_a_lost_connection() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect(proxy.port, 1).await?;
    for (is_started, point, expected_states) in [
        (
            true,
            HookPoint::CommitterCreateRootAfterInsert,
            &[JobState::Running] as &[_],
        ),
        (
            false,
            HookPoint::RegisterJobAfterInsert,
            &[JobState::Running, JobState::Ready, JobState::Ready],
        ),
    ] {
        let pause = env.pause(point, HookFilter::default());
        let submission = spawn_submission(&env, &client, is_started);
        reached(&pause, 1).await;
        proxy.break_connections(Break::Cut);
        pause.release();
        pause.release();
        let job_id = tokio::time::timeout(TIMEOUT, join(submission)).await??;
        assert_eq!(job_states(&env).await?, expected_states);
        let expected_state = expected_states[expected_states.len() - 1];
        assert_eq!(client.get_job_state(job_id).await?, expected_state);
    }
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_submission_makes_one_job_while_storage_stops() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let pause = env.pause(HookPoint::CommitterCreateRootAfterInsert, HookFilter::default());
    let submission = spawn_submission(&env, &client, true);
    reached(&pause, 1).await;
    env.runtime.get_shutdown_handle().shut_down_gracefully();
    join(server).await?;
    drop(pause);

    // Submissions to a storage server that is away go on as soon as it is back.
    let late = spawn_submission(&env, &client, true);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!late.is_finished());
    let env = env.restart().await;
    let (_, server) = serve(&env, port).await?;
    for submission in [submission, late] {
        let job_id = tokio::time::timeout(TIMEOUT, join(submission)).await??;
        assert_eq!(client.get_job_state(job_id).await?, JobState::Running);
    }
    assert_eq!(
        job_states(&env).await?,
        [JobState::Running, JobState::Running]
    );
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_start_or_cancel_whose_answer_is_lost_is_known_to_have_worked() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect_with_keep_alive(proxy.port).await?;
    let shape = JobShape {
        with_cleanup: true,
        ..JobShape::ONE_TASK
    };
    let (graph, inputs) = shape.build();
    let job_id = env.register_job(&graph, &inputs).await;
    let lose_answer = async || {
        client.get_job_state(job_id).await?;
        proxy.break_connections(Break::LoseAnswers);
        anyhow::Ok(())
    };

    lose_answer().await?;
    assert_eq!(client.start_job(job_id).await?, JobState::Running);
    env.drain_lane(Lane::Task, &shape.ready_tasks(job_id)).await;
    lose_answer().await?;
    assert_eq!(client.cancel_job(job_id).await?, JobState::CleanupReady);
    env.run_cleanups(&[job_id]).await;
    lose_answer().await?;
    let result = client.start_job(job_id).await;
    assert!(
        matches!(result, Err(ClientError::InvalidJobState(_))),
        "{result:?}"
    );

    let failing = env.start_root(&JobShape::ONE_TASK).await;
    let task_id = TaskId::Index(0);
    let instance_id = env.create_instance(failing, task_id).await;
    env.task_failure(failing, task_id, instance_id, "no")
        .await?;
    let unbroken = client.cancel_job(failing).await;
    lose_answer().await?;
    let result = client.cancel_job(failing).await;
    assert_eq!(format!("{result:?}"), format!("{unbroken:?}"));
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_resource_group_whose_answer_is_lost_is_there() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let proxy = BackgroundProxy::start(port).await?;
    let client = connect_with_keep_alive(proxy.port).await?;
    let credentials =
        |name: &str| ExternalResourceGroupCredentials::new(name.to_owned(), b"password".to_vec());
    let warm_up = async || {
        let id = client
            .add_or_verify_resource_group(credentials("other"))
            .await?;
        proxy.break_connections(Break::LoseAnswers);
        anyhow::Ok(id)
    };

    warm_up().await?;
    let id = client
        .add_or_verify_resource_group(credentials("verified"))
        .await?;
    client
        .verify_resource_group(id, b"password".to_vec())
        .await?;
    warm_up().await?;
    let result = client.add_resource_group(credentials("added")).await;
    assert!(
        matches!(result, Err(ClientError::Transport(_))),
        "{result:?}"
    );
    let result = client.add_resource_group(credentials("added")).await;
    assert!(
        matches!(result, Err(ClientError::ResourceGroupAlreadyExists)),
        "{result:?}"
    );
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_submission_that_is_too_large_is_an_invalid_argument() -> anyhow::Result<()> {
    const INPUT_SIZE: usize = 5 << 20;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let (graph, _) = JobShape::ONE_TASK.build();
    let mut generator = StdRng::seed_from_u64(7);
    let input: Vec<u8> = (0..INPUT_SIZE).map(|_| generator.random()).collect();
    let mut inputs = TaskGraphInputBuilder::new();
    inputs.append_task_input(&input)?;
    let inputs = inputs.build();
    for result in [
        client
            .submit_job(env.resource_group_id, &graph, &inputs)
            .await,
        client
            .submit_and_start_job(
                env.resource_group_id,
                &graph,
                &inputs,
                &mut SubmissionToken::generate(),
            )
            .await
            .map(|submitted| submitted.job_id),
    ] {
        assert!(
            matches!(&result, Err(ClientError::InvalidArgument(message)) if message.contains("limit")),
            "{result:?}"
        );
    }
    assert_eq!(job_states(&env).await?, []);
    server.abort();
    env.finish().await;
    Ok(())
}
