//! gRPC-backed [`StorageClient`] implementation.
//!
//! Wraps the generated [`TaskInstanceManagementServiceClient`] and adapts its protobuf
//! request/response types to the transport-agnostic [`StorageClient`] trait.

use std::error::Error;
use std::num::NonZeroUsize;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use prost::Message;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_proto_rust::common;
use spider_proto_rust::storage::MAX_TASK_INSTANCE_MESSAGE_SIZE;
use spider_proto_rust::storage::TaskInstanceManagementServiceClient;
use spider_proto_rust::storage::{self};
use spider_utils::grpc::client::ConnectionPool;
use tonic::Code;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::client::storage::StorageClient;
use crate::client::storage::StorageResponseError;
use crate::client::storage::TaskHold;

/// gRPC-backed [`StorageClient`] implementation.
#[derive(Debug, Clone)]
pub struct GrpcStorageClient {
    connection_pool: ConnectionPool<TaskInstanceManagementServiceClient<Channel>>,
}

impl GrpcStorageClient {
    /// Connects a pool of `pool_size` connections to the storage gRPC endpoint. A connection whose
    /// peer stops responding is closed, which fails its open calls.
    ///
    /// # Returns
    ///
    /// A new [`GrpcStorageClient`] connected to `endpoint` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ConnectionPool::connect`]'s errors, as [`StorageResponseError::Transport`], if a
    ///   connection to `endpoint` fails to establish.
    pub async fn connect(
        endpoint: Endpoint,
        pool_size: NonZeroUsize,
    ) -> Result<Self, StorageResponseError> {
        Self::connect_with_keep_alive(endpoint, pool_size, KEEP_ALIVE_INTERVAL, KEEP_ALIVE_TIMEOUT)
            .await
    }

    async fn connect_with_keep_alive(
        endpoint: Endpoint,
        pool_size: NonZeroUsize,
        interval: Duration,
        timeout: Duration,
    ) -> Result<Self, StorageResponseError> {
        let connection_pool = ConnectionPool::connect(
            endpoint
                .http2_keep_alive_interval(interval)
                .keep_alive_timeout(timeout),
            pool_size,
            TaskInstanceManagementServiceClient::new,
        )
        .await
        .map_err(to_transport_error)?;

        Ok(Self { connection_pool })
    }
}

#[async_trait]
impl StorageClient for GrpcStorageClient {
    async fn register_task_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
    ) -> Result<ExecutionContext, StorageResponseError> {
        let request = storage::RegisterTaskInstanceRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            execution_manager_id: em_id.get(),
            session_id,
        };
        let response = self
            .connection_pool
            .get_client()
            .register_task_instance(request)
            .await
            .map_err(|status| status_to_error(&status))?
            .into_inner();

        let execution_context = response.execution_context.ok_or_else(|| {
            StorageResponseError::Transport(
                "register task instance response missing execution context".to_owned(),
            )
        })?;
        ExecutionContext::try_from(execution_context)
            .map_err(|error| StorageResponseError::Transport(error.to_string()))
    }

    async fn hold_task_instance(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        max_wait: Duration,
    ) -> Result<(ExecutionContext, TaskHold), StorageResponseError> {
        use storage::hold_task_instance_request::Request as Control;
        use storage::hold_task_instance_response::Response as Update;

        let (hold, revoker, start_receiver) =
            TaskHold::create(tokio::time::Instant::now() + max_wait);
        let first = Control::Hold(storage::HoldTask {
            registration: Some(storage::RegisterTaskInstanceRequest {
                job_id: job_id.get(),
                task_id: Some(common::TaskId::from(TaskId::Index(task_index))),
                execution_manager_id: em_id.get(),
                session_id,
            }),
            max_wait_ms: u64::try_from(max_wait.as_millis()).unwrap_or(u64::MAX),
        });
        let start = futures_util::stream::once(start_receiver).filter_map(|result| {
            std::future::ready(result.ok().map(|()| Control::Start(common::Void {})))
        });
        let requests = futures_util::stream::iter([first])
            .chain(start)
            .map(|request| storage::HoldTaskInstanceRequest {
                request: Some(request),
            });
        let mut updates = self
            .connection_pool
            .get_client()
            .hold_task_instance(requests)
            .await
            .map_err(|status| status_to_error(&status))?
            .into_inner();
        let Some(storage::HoldTaskInstanceResponse {
            response: Some(Update::ExecutionContext(execution_context)),
        }) = updates
            .message()
            .await
            .map_err(|status| status_to_error(&status))?
        else {
            return Err(StorageResponseError::Transport(
                "hold task instance response missing execution context".to_owned(),
            ));
        };
        tokio::spawn(async move {
            let _ = updates.message().await;
            revoker.revoke();
        });
        let execution_context = ExecutionContext::try_from(execution_context)
            .map_err(|error| StorageResponseError::Transport(error.to_string()))?;
        Ok((execution_context, hold))
    }

    async fn report_task_success(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        outcome: TaskSuccessOutcome,
    ) -> Result<(), StorageResponseError> {
        let (
            serialized_outputs,
            children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        ) = match (task_id, outcome) {
            (
                TaskId::Index(_),
                TaskSuccessOutcome::Regular {
                    serialized_outputs,
                    children,
                    serialized_aggregator_updates,
                    serialized_aggregator_maps,
                },
            ) => (
                serialized_outputs,
                children,
                serialized_aggregator_updates,
                serialized_aggregator_maps,
            ),
            (TaskId::Commit | TaskId::Cleanup, TaskSuccessOutcome::Finalizing) => {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            }
            _ => {
                return Err(StorageResponseError::InvalidInput(
                    "success outcome does not match task kind".to_owned(),
                ));
            }
        };
        let request = storage::ReportTaskSuccessRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            execution_manager_id: em_id.get(),
            session_id,
            serialized_outputs,
            children: children.into_iter().map(Into::into).collect(),
            serialized_aggregator_updates,
            serialized_aggregator_maps,
            task_instance_id,
        };
        let size = request.encoded_len();
        if size > MAX_TASK_INSTANCE_MESSAGE_SIZE {
            return Err(StorageResponseError::ReportTooLarge {
                size: size as u64,
                limit: MAX_TASK_INSTANCE_MESSAGE_SIZE as u64,
            });
        }
        self.connection_pool
            .get_client()
            .report_task_success(request)
            .await
            .map_err(|status| status_to_error(&status))?;
        Ok(())
    }

    async fn report_task_failure(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        error_message: String,
    ) -> Result<(), StorageResponseError> {
        let request = storage::ReportTaskFailureRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(task_id)),
            execution_manager_id: em_id.get(),
            session_id,
            error_message,
            task_instance_id,
        };
        self.connection_pool
            .get_client()
            .report_task_failure(request)
            .await
            .map_err(|status| status_to_error(&status))?;
        Ok(())
    }
}

const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);

const KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(20);

/// Maps a task-instance management gRPC [`Status`] to a [`StorageResponseError`].
///
/// # Returns
///
/// [`StorageResponseError::Transport`] if the status has a source, since then it doesn't come from
/// the server, but from a failure on this side, such as a lost or unestablished connection.
/// Otherwise the [`StorageResponseError`] for `status`'s code:
///
/// * [`StorageResponseError::StaleSession`] for `NOT_FOUND`.
/// * [`StorageResponseError::CacheStale`] for `FAILED_PRECONDITION`.
/// * [`StorageResponseError::InvalidInput`] for `INVALID_ARGUMENT`.
/// * [`StorageResponseError::Busy`] for `RESOURCE_EXHAUSTED`.
/// * [`StorageResponseError::Transport`] for `UNAVAILABLE`, and for `CANCELLED`,
///   `DEADLINE_EXCEEDED` and `UNKNOWN`, which storage never sends.
/// * [`StorageResponseError::Server`] for any other code.
fn status_to_error(status: &Status) -> StorageResponseError {
    if status.source().is_some() {
        return to_transport_error(status);
    }
    match status.code() {
        Code::NotFound => StorageResponseError::StaleSession(status.message().to_owned()),
        Code::FailedPrecondition => StorageResponseError::CacheStale(status.message().to_owned()),
        Code::InvalidArgument => StorageResponseError::InvalidInput(status.message().to_owned()),
        Code::ResourceExhausted => StorageResponseError::Busy(status.message().to_owned()),
        Code::Unavailable | Code::Cancelled | Code::DeadlineExceeded | Code::Unknown => {
            to_transport_error(status.message())
        }
        _ => StorageResponseError::Server(status.message().to_owned()),
    }
}

/// Converts a displayable transport-layer error into [`StorageResponseError::Transport`].
///
/// # Returns
///
/// A [`StorageResponseError::Transport`] containing `error`'s display string.
fn to_transport_error(error: impl std::fmt::Display) -> StorageResponseError {
    StorageResponseError::Transport(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use spider_core::job::submission::ChildJobSubmission;
    use spider_core::job::submission::CompressedJobSubmission;
    use spider_proto_rust::storage::TaskInstanceManagementService;
    use spider_proto_rust::storage::TaskInstanceManagementServiceServer;
    use tokio::net::TcpListener;
    use tokio::net::TcpStream;
    use tokio::sync::Mutex;
    use tokio_util::sync::CancellationToken;
    use tonic::Request;
    use tonic::Response;
    use tonic::transport::Server;
    use tonic::transport::server::TcpIncoming;

    use super::*;

    #[derive(Clone, Default)]
    struct RecordingService {
        successes: Arc<Mutex<Vec<storage::ReportTaskSuccessRequest>>>,
        failures: Arc<Mutex<Vec<storage::ReportTaskFailureRequest>>>,
    }

    #[async_trait]
    impl TaskInstanceManagementService for RecordingService {
        type HoldTaskInstanceStream = tonic::codegen::BoxStream<storage::HoldTaskInstanceResponse>;

        async fn hold_task_instance(
            &self,
            _request: Request<tonic::Streaming<storage::HoldTaskInstanceRequest>>,
        ) -> Result<Response<Self::HoldTaskInstanceStream>, Status> {
            unreachable!("the test holds no task")
        }

        async fn register_task_instance(
            &self,
            _request: Request<storage::RegisterTaskInstanceRequest>,
        ) -> Result<Response<storage::RegisterTaskInstanceResponse>, Status> {
            Err(Status::unimplemented("task registration is unused"))
        }

        async fn report_task_success(
            &self,
            request: Request<storage::ReportTaskSuccessRequest>,
        ) -> Result<Response<common::Void>, Status> {
            self.successes.lock().await.push(request.into_inner());
            Ok(Response::new(common::Void {}))
        }

        async fn report_task_failure(
            &self,
            request: Request<storage::ReportTaskFailureRequest>,
        ) -> Result<Response<common::Void>, Status> {
            self.failures.lock().await.push(request.into_inner());
            Ok(Response::new(common::Void {}))
        }
    }

    #[tokio::test]
    async fn success_reports_preserve_payloads_and_identifiers_over_grpc() -> anyhow::Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        let incoming = futures_util::stream::unfold(listener, |listener| async {
            let connection = listener.accept().await.map(|(stream, _address)| stream);
            Some((connection, listener))
        });
        let service = RecordingService::default();
        let shutdown = CancellationToken::new();
        let shutdown_guard = shutdown.clone().drop_guard();
        let server = tokio::spawn(
            Server::builder()
                .add_service(
                    TaskInstanceManagementServiceServer::new(service.clone())
                        .max_decoding_message_size(MAX_TASK_INSTANCE_MESSAGE_SIZE),
                )
                .serve_with_incoming_shutdown(incoming, shutdown.cancelled_owned()),
        );
        let client = GrpcStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
        let children = vec![
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![0xff; 3 * 1024 * 1024],
                    compressed_serialized_job_inputs: vec![0, 0xfe],
                },
                is_continuation: false,
            },
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![0xfe; 2 * 1024 * 1024],
                    compressed_serialized_job_inputs: vec![0xfd, 0],
                },
                is_continuation: true,
            },
        ];
        let outputs = vec![0, 0xff, 7];
        let aggregator_updates = vec![0xfc, 0, 9];
        let aggregator_maps = vec![0xfb; 10 * 1024 * 1024];
        let expected = storage::ReportTaskSuccessRequest {
            job_id: 11,
            task_id: Some(common::TaskId::from(TaskId::Index(7))),
            task_instance_id: 13,
            execution_manager_id: 17,
            session_id: 19,
            serialized_outputs: outputs.clone(),
            children: children.clone().into_iter().map(Into::into).collect(),
            serialized_aggregator_updates: aggregator_updates.clone(),
            serialized_aggregator_maps: aggregator_maps.clone(),
        };
        client
            .report_task_success(
                JobId::from(expected.job_id),
                TaskId::Index(7),
                expected.task_instance_id,
                ExecutionManagerId::from(expected.execution_manager_id),
                expected.session_id,
                TaskSuccessOutcome::Regular {
                    serialized_outputs: outputs.clone(),
                    children: children.clone(),
                    serialized_aggregator_updates: aggregator_updates.clone(),
                    serialized_aggregator_maps: aggregator_maps.clone(),
                },
            )
            .await?;
        assert_eq!(*service.successes.lock().await, vec![expected]);

        for (task_id, outcome) in [
            (
                TaskId::Commit,
                TaskSuccessOutcome::Regular {
                    serialized_outputs: outputs.clone(),
                    children: Vec::new(),
                    serialized_aggregator_updates: Vec::new(),
                    serialized_aggregator_maps: Vec::new(),
                },
            ),
            (
                TaskId::Cleanup,
                TaskSuccessOutcome::Regular {
                    serialized_outputs: Vec::new(),
                    children: children.clone(),
                    serialized_aggregator_updates: Vec::new(),
                    serialized_aggregator_maps: Vec::new(),
                },
            ),
            (TaskId::Index(7), TaskSuccessOutcome::Finalizing),
        ] {
            let error = client
                .report_task_success(
                    JobId::from(11),
                    task_id,
                    13,
                    ExecutionManagerId::from(17),
                    19,
                    outcome,
                )
                .await
                .expect_err("mismatched outcome must be rejected locally");
            assert!(matches!(error, StorageResponseError::InvalidInput(_)));
        }
        assert_eq!(service.successes.lock().await.len(), 1);
        assert_oversized_success_is_rejected(&client, &service).await;
        drop(client);
        drop(shutdown_guard);
        server.await??;
        Ok(())
    }

    /// Verifies that an oversized success request returns an error without sending a report.
    async fn assert_oversized_success_is_rejected(
        client: &GrpcStorageClient,
        service: &RecordingService,
    ) {
        // The output buffer fits the limit, but protobuf fields make the request exceed it.
        let error = client
            .report_task_success(
                JobId::from(11),
                TaskId::Index(7),
                13,
                ExecutionManagerId::from(17),
                19,
                TaskSuccessOutcome::Regular {
                    serialized_outputs: vec![0; MAX_TASK_INSTANCE_MESSAGE_SIZE],
                    children: Vec::new(),
                    serialized_aggregator_updates: Vec::new(),
                    serialized_aggregator_maps: Vec::new(),
                },
            )
            .await
            .expect_err("oversized reports must be rejected locally");
        let StorageResponseError::ReportTooLarge { size, limit } = error else {
            panic!("expected report size error, got {error:?}");
        };
        assert!(size > limit);
        assert_eq!(limit, MAX_TASK_INSTANCE_MESSAGE_SIZE as u64);
        assert_eq!(service.successes.lock().await.len(), 1);
        assert_eq!(
            *service.failures.lock().await,
            [] as [storage::ReportTaskFailureRequest; 0]
        );
    }

    /// Accepts reports without ever answering them.
    #[derive(Clone, Default)]
    struct SilentService {
        num_reports: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl TaskInstanceManagementService for SilentService {
        type HoldTaskInstanceStream = tonic::codegen::BoxStream<storage::HoldTaskInstanceResponse>;

        async fn hold_task_instance(
            &self,
            _request: Request<tonic::Streaming<storage::HoldTaskInstanceRequest>>,
        ) -> Result<Response<Self::HoldTaskInstanceStream>, Status> {
            unreachable!("the test holds no task")
        }

        async fn register_task_instance(
            &self,
            _request: Request<storage::RegisterTaskInstanceRequest>,
        ) -> Result<Response<storage::RegisterTaskInstanceResponse>, Status> {
            Err(Status::unimplemented("task registration is unused"))
        }

        async fn report_task_success(
            &self,
            _request: Request<storage::ReportTaskSuccessRequest>,
        ) -> Result<Response<common::Void>, Status> {
            self.num_reports.fetch_add(1, Ordering::Relaxed);
            std::future::pending().await
        }

        async fn report_task_failure(
            &self,
            _request: Request<storage::ReportTaskFailureRequest>,
        ) -> Result<Response<common::Void>, Status> {
            Err(Status::resource_exhausted("no memory for reports"))
        }
    }

    /// Reports the success of a task, which must succeed at the first or at a later attempt.
    async fn report_success(client: &GrpcStorageClient) -> Result<(), StorageResponseError> {
        client
            .report_task_success(
                JobId::from(11),
                TaskId::Index(7),
                13,
                ExecutionManagerId::from(17),
                19,
                TaskSuccessOutcome::Regular {
                    serialized_outputs: Vec::new(),
                    children: Vec::new(),
                    serialized_aggregator_updates: Vec::new(),
                    serialized_aggregator_maps: vec![1; 1024 * 1024],
                },
            )
            .await
    }

    /// Forwards one connection at a time to `target` until `silence` is cancelled. Then all
    /// connections stay open, but nothing is forwarded any more.
    async fn run_proxy(listener: TcpListener, target: SocketAddr, silence: CancellationToken) {
        let mut connections = Vec::new();
        loop {
            let (mut client, _address) = listener.accept().await.expect("accept should succeed");
            let mut server = TcpStream::connect(target)
                .await
                .expect("the server should accept connections");
            tokio::select! {
                () = silence.cancelled() => {}
                _ = tokio::io::copy_bidirectional(&mut client, &mut server) => {}
            }
            connections.push((client, server));
        }
    }

    #[tokio::test]
    async fn lost_connections_are_transport_errors_and_heal() -> anyhow::Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let endpoint = Endpoint::from_shared(format!("http://{address}"))?;
        let silent = SilentService::default();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let listener = listener.into_std()?;
        let service = silent.clone();
        runtime.spawn(async move {
            let listener = TcpListener::from_std(listener).expect("the listener should be valid");
            Server::builder()
                .add_service(TaskInstanceManagementServiceServer::new(service))
                .serve_with_incoming(TcpIncoming::from(listener))
                .await
        });
        let client = GrpcStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;

        let busy = client
            .report_task_failure(
                JobId::from(11),
                TaskId::Index(7),
                13,
                ExecutionManagerId::from(17),
                19,
                "failure".to_owned(),
            )
            .await;
        assert!(
            matches!(&busy, Err(StorageResponseError::Busy(message)) if message == "no memory for reports"),
            "unexpected result {busy:?}"
        );

        let report = {
            let client = client.clone();
            tokio::spawn(async move { report_success(&client).await })
        };
        while silent.num_reports.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Dropping the runtime closes the connections, as the death of the process does.
        runtime.shutdown_background();
        let lost = report.await?;
        assert!(
            matches!(lost, Err(StorageResponseError::Transport(_))),
            "unexpected result {lost:?}"
        );
        let refused = report_success(&client).await;
        assert!(
            matches!(refused, Err(StorageResponseError::Transport(_))),
            "unexpected result {refused:?}"
        );

        let service = RecordingService::default();
        let server = tokio::spawn(
            Server::builder()
                .add_service(
                    TaskInstanceManagementServiceServer::new(service.clone())
                        .max_decoding_message_size(MAX_TASK_INSTANCE_MESSAGE_SIZE),
                )
                .serve(address),
        );
        let mut num_failures = 0;
        while let Err(error) = report_success(&client).await {
            assert!(matches!(error, StorageResponseError::Transport(_)));
            num_failures += 1;
            assert!(num_failures < 100, "the client should connect again");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(service.successes.lock().await.len(), 1);
        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn a_silent_connection_is_noticed() -> anyhow::Result<()> {
        const KEEP_ALIVE: Duration = Duration::from_millis(200);

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let server_address = listener.local_addr()?;
        let silent = SilentService::default();
        let server = tokio::spawn(
            Server::builder()
                .add_service(TaskInstanceManagementServiceServer::new(silent.clone()))
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", proxy_listener.local_addr()?))?;
        let silence = CancellationToken::new();
        let proxy = tokio::spawn(run_proxy(proxy_listener, server_address, silence.clone()));
        let client = GrpcStorageClient::connect_with_keep_alive(
            endpoint,
            NonZeroUsize::MIN,
            KEEP_ALIVE,
            KEEP_ALIVE,
        )
        .await?;

        let mut report = std::pin::pin!(report_success(&client));
        // A storage service that only takes long keeps the connection.
        assert!(
            tokio::time::timeout(10 * KEEP_ALIVE, &mut report)
                .await
                .is_err()
        );
        assert_eq!(silent.num_reports.load(Ordering::Relaxed), 1);
        silence.cancel();
        let result = tokio::time::timeout(Duration::from_secs(10), report).await?;
        assert!(
            matches!(result, Err(StorageResponseError::Transport(_))),
            "unexpected result {result:?}"
        );
        proxy.abort();
        server.abort();
        Ok(())
    }

    #[test]
    fn status_maps_resource_exhausted_to_busy() {
        assert!(matches!(
            status_to_error(&Status::resource_exhausted("busy")),
            StorageResponseError::Busy(message) if message == "busy"
        ));
    }

    #[test]
    fn status_maps_failures_on_this_side_to_transport() {
        for code in [Code::Internal, Code::Unknown, Code::ResourceExhausted] {
            let mut status = Status::new(code, "broken pipe");
            status.set_source(Arc::new(std::io::Error::other("broken pipe")));
            assert!(matches!(
                status_to_error(&status),
                StorageResponseError::Transport(_)
            ));
        }
        assert!(matches!(
            status_to_error(&Status::internal("storage service internal error")),
            StorageResponseError::Server(_)
        ));
    }

    #[test]
    fn status_maps_not_found_to_stale_session() {
        match status_to_error(&Status::not_found("storage session is 9")) {
            StorageResponseError::StaleSession(message) => assert!(message.contains('9')),
            error => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn status_maps_unavailable_to_transport() {
        const MESSAGE: &str = "connection lost";
        match status_to_error(&Status::unavailable(MESSAGE)) {
            StorageResponseError::Transport(message) => {
                assert!(message.contains(MESSAGE));
            }
            error => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn status_maps_invalid_argument_to_invalid_input() {
        const MESSAGE: &str = "bad task id";
        match status_to_error(&Status::invalid_argument(MESSAGE)) {
            StorageResponseError::InvalidInput(message) => assert!(message.contains(MESSAGE)),
            error => panic!("unexpected error: {error:?}"),
        }
    }
}
