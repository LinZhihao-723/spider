//! Tests of [`SpiderClient::submit_and_start_job`] against a scripted job-orchestration server.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use spider_client::SpiderClient;
use spider_client::SubmittedJob;
use spider_client::error::ClientError;
use spider_core::job::JobState;
use spider_core::task::TaskGraph;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_proto_rust::storage;
use spider_proto_rust::storage::JobOrchestrationService;
use spider_proto_rust::storage::JobOrchestrationServiceServer;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

type SubmitResult = Result<storage::SubmitJobResponse, Status>;

/// A job-orchestration server that answers `SubmitJob` from a script, or never if `holds_answers`,
/// and records its requests.
#[derive(Clone, Default)]
struct ScriptedServer {
    script: Arc<Mutex<VecDeque<SubmitResult>>>,
    requests: Arc<Mutex<Vec<storage::SubmitJobRequest>>>,
    holds_answers: bool,
}

#[tonic::async_trait]
impl JobOrchestrationService for ScriptedServer {
    async fn submit_job(
        &self,
        request: Request<storage::SubmitJobRequest>,
    ) -> Result<Response<storage::SubmitJobResponse>, Status> {
        self.requests
            .lock()
            .expect("requests lock is not poisoned")
            .push(request.into_inner());
        if self.holds_answers {
            std::future::pending::<()>().await;
        }
        self.script
            .lock()
            .expect("script lock is not poisoned")
            .pop_front()
            .expect("the script has an answer for every request")
            .map(Response::new)
    }

    async fn register_job(
        &self,
        _request: Request<storage::RegisterJobRequest>,
    ) -> Result<Response<storage::RegisterJobResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn start_job(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn cancel_job(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_job_state(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_job_outputs(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobOutputsResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_job_error(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobErrorResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_job_aggregator_values(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobAggregatorValuesResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_job_aggregator_map(
        &self,
        _request: Request<storage::JobAggregatorMapRequest>,
    ) -> Result<Response<storage::JobAggregatorMapResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_child_job_ids(
        &self,
        _request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobIdsResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn wait_job(
        &self,
        _request: Request<storage::WaitJobRequest>,
    ) -> Result<Response<storage::WaitJobResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }
}

/// Serves `server` on a free local port.
///
/// # Returns
///
/// A client connected to the served `server` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`tokio::net::TcpListener::bind`]'s errors.
/// * [`tokio::net::TcpListener::local_addr`]'s errors.
/// * [`Endpoint::from_shared`]'s errors.
/// * [`spider_client::SpiderClientBuilder::connect`]'s errors.
async fn serve(server: ScriptedServer) -> anyhow::Result<SpiderClient> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let incoming = TcpIncoming::from(listener);
    let serving = Server::builder()
        .add_service(JobOrchestrationServiceServer::new(server))
        .serve_with_incoming(incoming);
    tokio::spawn(async move {
        serving
            .await
            .expect("scripted server serves until the test ends");
    });
    let client = SpiderClient::builder(Endpoint::from_shared(format!("http://{address}"))?)
        .max_retries(3)
        .max_backoff(Duration::from_millis(1))
        .connect()
        .await?;
    Ok(client)
}

/// # Returns
///
/// A successful `SubmitJob` answer of `job_id` in `state`.
fn submit_response(job_id: u64, state: storage::JobState) -> storage::SubmitJobResponse {
    storage::SubmitJobResponse {
        job_id,
        state: state.into(),
    }
}

/// # Returns
///
/// The [`SubmittedJob`] for an empty task graph of resource group 5 submitted under `token` on
/// success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`SpiderClient::submit_and_start_job`]'s errors.
async fn submit(
    client: &SpiderClient,
    token: &mut SubmissionToken,
) -> Result<SubmittedJob, ClientError> {
    client
        .submit_and_start_job(
            ResourceGroupId::from(5),
            &TaskGraph::default(),
            &TaskGraphInputBuilder::new().build(),
            token,
        )
        .await
}

#[tokio::test]
async fn retries_of_a_submission_repeat_its_token_and_payload() -> anyhow::Result<()> {
    let server = ScriptedServer::default();
    server
        .script
        .lock()
        .expect("script lock is not poisoned")
        .extend([
            Err(Status::unavailable("unconfirmed")),
            Err(Status::unavailable("unconfirmed")),
            Ok(submit_response(7, storage::JobState::Running)),
        ]);
    let client = serve(server.clone()).await?;
    let mut token = SubmissionToken::generate();

    let submitted = submit(&client, &mut token).await?;

    assert_eq!(submitted.job_id.get(), 7);
    assert_eq!(submitted.state, JobState::Running);
    assert!(!token.is_fresh());
    let requests = server
        .requests
        .lock()
        .expect("requests lock is not poisoned");
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests
            .iter()
            .map(|request| request.first_attempt)
            .collect::<Vec<_>>(),
        [true, false, false],
        "only the first RPC of a generated token should be a first attempt"
    );
    let expected_graph = TaskGraph::default().to_zstd_compressed_json()?;
    let expected_input = TaskGraphInputBuilder::new()
        .build()
        .to_zstd_compressed_bytes()?;
    for request in requests.iter() {
        assert_eq!(request.submission_token, token.as_bytes().to_vec());
        assert_eq!(request.resource_group_id, 5);
        assert_eq!(request.compressed_serialized_task_graph, expected_graph);
        assert_eq!(
            request.compressed_serialized_task_graph_input,
            expected_input
        );
    }
    drop(requests);
    Ok(())
}

#[tokio::test]
async fn the_reply_state_is_returned_as_the_server_sent_it() -> anyhow::Result<()> {
    let server = ScriptedServer::default();
    server
        .script
        .lock()
        .expect("script lock is not poisoned")
        .push_back(Ok(submit_response(9, storage::JobState::Succeeded)));
    let client = serve(server).await?;

    let submitted = submit(&client, &mut SubmissionToken::generate()).await?;

    assert_eq!(submitted.job_id.get(), 9);
    assert_eq!(submitted.state, JobState::Succeeded);
    Ok(())
}

#[tokio::test]
async fn statuses_and_states_are_mapped_through_the_shared_job_call_conversions()
-> anyhow::Result<()> {
    let server = ScriptedServer::default();
    server
        .script
        .lock()
        .expect("script lock is not poisoned")
        .extend([
            Err(Status::unauthenticated("unknown resource group")),
            Err(Status::unavailable("a")),
            Err(Status::unavailable("b")),
            Err(Status::unavailable("c")),
            Err(Status::unavailable("d")),
            Ok(submit_response(1, storage::JobState::Unspecified)),
        ]);
    let client = serve(server.clone()).await?;
    let mut token = SubmissionToken::generate();

    assert!(matches!(
        submit(&client, &mut token).await,
        Err(ClientError::Unauthenticated(_))
    ));
    assert_eq!(
        server
            .requests
            .lock()
            .expect("requests lock is not poisoned")
            .len(),
        1
    );

    assert!(matches!(
        submit(&client, &mut token).await,
        Err(ClientError::Transport(_))
    ));
    assert_eq!(
        server
            .requests
            .lock()
            .expect("requests lock is not poisoned")
            .len(),
        5
    );

    assert!(matches!(
        submit(&client, &mut token).await,
        Err(ClientError::UnspecifiedJobState)
    ));
    Ok(())
}

#[tokio::test]
async fn a_token_is_a_first_attempt_only_on_the_first_rpc_of_the_first_call_with_it()
-> anyhow::Result<()> {
    let server = ScriptedServer::default();
    server
        .script
        .lock()
        .expect("script lock is not poisoned")
        .extend([
            Err(Status::unavailable("a")),
            Err(Status::unavailable("b")),
            Err(Status::unavailable("c")),
            Err(Status::unavailable("d")),
            Err(Status::unavailable("e")),
            Ok(submit_response(3, storage::JobState::Running)),
            Ok(submit_response(3, storage::JobState::Running)),
            Ok(submit_response(4, storage::JobState::Running)),
        ]);
    let client = serve(server.clone()).await?;
    let mut token = SubmissionToken::generate();

    assert!(matches!(
        submit(&client, &mut token).await,
        Err(ClientError::Transport(_))
    ));
    assert!(!token.is_fresh());
    assert_eq!(submit(&client, &mut token).await?.job_id.get(), 3);
    let mut stored_token = SubmissionToken::from_bytes(*token.as_bytes());
    assert_eq!(submit(&client, &mut stored_token).await?.job_id.get(), 3);
    let mut repeated_token = SubmissionToken::generate().repeated();
    assert_eq!(submit(&client, &mut repeated_token).await?.job_id.get(), 4);

    let first_attempts: Vec<bool> = server
        .requests
        .lock()
        .expect("requests lock is not poisoned")
        .iter()
        .map(|request| request.first_attempt)
        .collect();
    assert_eq!(
        first_attempts,
        [true, false, false, false, false, false, false, false],
        "only the first RPC of the first call with a generated token should be a first attempt"
    );
    Ok(())
}

#[tokio::test]
async fn a_cancelled_call_leaves_its_token_no_longer_fresh() -> anyhow::Result<()> {
    let server = ScriptedServer {
        holds_answers: true,
        ..ScriptedServer::default()
    };
    let client = serve(server).await?;
    let mut token = SubmissionToken::generate();

    let call = tokio::time::timeout(Duration::from_millis(100), submit(&client, &mut token)).await;

    assert!(call.is_err(), "the call should be cancelled, got {call:?}");
    assert!(!token.is_fresh());
    Ok(())
}
