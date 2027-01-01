//! Jobs that are submitted and started in one call.

use std::time::Duration;

use spider_client::JobProgress;
use spider_client::error::ClientError;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_storage::state::JobCreationConfig;

use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::task_outputs;
use crate::runtime_infra::value;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::wait_job_test::connect;
use crate::wait_job_test::serve;

const LONG: Duration = Duration::from_secs(600);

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
    for early_publication in [false, true] {
        let env = TestEnv::start_with_config(TestRuntimeConfig {
            job_creation: JobCreationConfig { early_publication },
            ..TestRuntimeConfig::default()
        })
        .await;
        let (port, server) = serve(&env, 0).await?;
        let client = connect(port, 1).await?;
        let shape = JobShape {
            num_tasks: 3,
            ..JobShape::ONE_TASK
        };
        let (graph, inputs) = shape.build();
        let mut token = SubmissionToken::generate();
        let submitted = client
            .submit_and_start_job(env.resource_group_id, &graph, &inputs, &mut token)
            .await?;
        let job_id = submitted.job_id;
        assert_eq!(submitted.state, JobState::Running);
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
        let submitted = client
            .submit_and_start_job(env.resource_group_id, &graph, &inputs, &mut token)
            .await?;
        assert_eq!(
            (submitted.job_id, submitted.state),
            (job_id, JobState::Succeeded)
        );

        let shape = JobShape {
            num_tasks: 2,
            is_chain: true,
            with_cleanup: true,
            ..JobShape::ONE_TASK
        };
        let (graph, inputs) = shape.build();
        let job_id = client
            .submit_and_start_job(
                env.resource_group_id,
                &graph,
                &inputs,
                &mut SubmissionToken::generate(),
            )
            .await?
            .job_id;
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
                .submit_and_start_job(
                    env.resource_group_id,
                    &empty,
                    &inputs,
                    &mut SubmissionToken::generate()
                )
                .await,
            Err(ClientError::InvalidArgument(_))
        ));
        assert_eq!(job_rows(&env).await?.len(), 3);
        server.abort();
        env.finish().await;
    }
    Ok(())
}
