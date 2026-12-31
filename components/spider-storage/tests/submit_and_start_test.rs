//! Jobs that are submitted and started in one call.

use std::time::Duration;

use spider_client::JobProgress;
use spider_client::error::ClientError;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::io::TaskGraphInput;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;

use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Report;
use crate::map_aggregator_test::pairs;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::task_outputs;
use crate::runtime_infra::value;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;
use crate::wait_job_test::connect;
use crate::wait_job_test::serve;

const LONG: Duration = Duration::from_secs(600);

fn register_and_start(
    env: &TestEnv,
    (graph, inputs): &(SubmittedTaskGraph, TaskGraphInput),
) -> impl Future<Output = Result<JobId, StorageServerError>> + Send + use<> {
    let (service, resource_group_id) = (env.service.clone(), env.resource_group_id);
    let graph = compress_task_graph(graph).expect("task graph compression should succeed");
    let inputs = compress_job_inputs(inputs).expect("input compression should succeed");
    async move {
        service
            .register_and_start_job(resource_group_id, graph, inputs)
            .await
    }
}

async fn job_rows(env: &TestEnv) -> anyhow::Result<Vec<(JobId, JobState)>> {
    Ok(
        sqlx::query_as("SELECT `id`, `state` FROM `jobs` ORDER BY `id`;")
            .fetch_all(&env.pool)
            .await?,
    )
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_runs_after_one_call() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let client = connect(port, 1).await?;
    let shape = JobShape {
        num_tasks: 3,
        ..JobShape::ONE_TASK
    };
    let (graph, inputs) = shape.build();
    let job_id = client
        .submit_and_start_job(env.resource_group_id, &graph, &inputs)
        .await?;
    env.assert_job_state(job_id, JobState::Running).await;
    env.drain_lane(Lane::Task, &shape.ready_tasks(job_id)).await;
    env.assert_lanes_empty().await;
    assert!(matches!(
        client.start_job(job_id).await,
        Err(ClientError::InvalidJobState(_))
    ));
    let outputs: Vec<_> = (0..3).map(|index| value(1, index)).collect();
    for (index, output) in outputs.iter().enumerate() {
        env.run_task(job_id, index, output).await;
    }
    assert_eq!(
        client.wait_job(job_id, LONG).await?,
        JobProgress {
            state: JobState::Succeeded,
            outputs: Some(task_outputs(&outputs)),
            error: None,
        }
    );

    let shape = JobShape {
        num_tasks: 2,
        is_chain: true,
        with_cleanup: true,
        ..JobShape::ONE_TASK
    };
    let (graph, inputs) = shape.build();
    let job_id = client
        .submit_and_start_job(env.resource_group_id, &graph, &inputs)
        .await?;
    env.drain_lane(Lane::Task, &shape.ready_tasks(job_id)).await;
    assert_eq!(client.cancel_job(job_id).await?, JobState::CleanupReady);
    env.run_cleanups(&[job_id]).await;
    assert_eq!(
        client.wait_job(job_id, LONG).await?.state,
        JobState::Cancelled
    );

    let job_id = client
        .submit_job(env.resource_group_id, &graph, &inputs)
        .await?;
    env.assert_job_state(job_id, JobState::Ready).await;
    env.assert_lanes_empty().await;

    let empty = SubmittedTaskGraph::new(None, None)?;
    assert!(matches!(
        client
            .submit_and_start_job(env.resource_group_id, &empty, &inputs)
            .await,
        Err(ClientError::InvalidArgument(_))
    ));
    assert_eq!(job_rows(&env).await?.len(), 3);
    server.abort();
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_with_maps_runs_after_one_call() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = register_and_start(&env, &MapJob::new(2, &[MAP]).build()).await?;
    env.poll_ready_tasks(job_id, 2).await;
    let report = Report::of(&[(0, &[(b"a", 1), (b"b", 2)])]);
    env.run_map_task(job_id, 0, &report).await;
    env.run_map_task(job_id, 1, &report).await;
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    assert_eq!(
        env.final_pairs(job_id, 0, 0).await,
        pairs(&[(b"a", 2), (b"b", 4)])
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_runs_after_a_crash_right_after_its_registration() -> anyhow::Result<()> {
    for job in [JobShape::ONE_TASK.build(), MapJob::new(1, &[MAP]).build()] {
        let env = TestEnv::start().await;
        let pause = env.pause(HookPoint::RegisterJobAfterInsert, HookFilter::default());
        let paused = tokio::spawn(register_and_start(&env, &job));
        reached(&pause, 1).await;
        let rows = job_rows(&env).await?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, JobState::Running);
        pause.release();
        let first_id = join(paused).await?;
        assert_eq!(first_id, rows[0].0);
        drop(pause);
        env.cancel(first_id).await?;

        let crash = env.hooks.arm(
            HookPoint::RegisterJobAfterInsert,
            HookFilter::default(),
            HookAction::Crash,
            HookCount::Once,
        );
        register_and_start(&env, &job)
            .await
            .expect_err("the crash should fail the call");
        assert!(env.is_fatal());
        drop(crash);
        let env = env.restart().await;
        let rows = job_rows(&env).await?;
        assert_eq!(rows.len(), 2);
        let (job_id, state) = rows[1];
        assert_eq!(state, JobState::Running);
        assert_eq!(env.poll_ready_tasks(job_id, 1).await, [0]);
        env.run_task(job_id, 0, &value(1, 0)).await;
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        env.finish().await;
    }
    Ok(())
}
