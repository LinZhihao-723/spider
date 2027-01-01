//! gRPC-backed [`SchedulerStorageClient`] implementation.

use std::error::Error as _;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use spider_core::job::JobState;
use spider_core::task::TaskClass;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_proto_rust::storage::InboundQueueServiceClient;
use spider_proto_rust::storage::JobOrchestrationServiceClient;
use spider_proto_rust::storage::SchedulerRegistrationServiceClient;
use spider_proto_rust::storage::{self};
use spider_utils::config::Host;
use spider_utils::grpc::client::ConnectionPool;
use tokio::sync::watch;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::WatchStream;
use tonic::Code;
use tonic::Request;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::error::StorageClientError;
use crate::storage_client::SchedulerStorageClient;
use crate::types::InboundBatch;
use crate::types::InboundBatchStream;
use crate::types::InboundControl;
use crate::types::InboundEntry;

const POLL_INBOUND_DEADLINE_MARGIN: Duration = Duration::from_secs(5);

const POLL_INBOUND_CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

const POLL_INBOUND_KEEP_ALIVE: Duration = Duration::from_secs(2);

const STREAM_KEEP_ALIVE: Duration = Duration::from_secs(10);

/// gRPC-backed [`SchedulerStorageClient`] implementation.
#[derive(Debug, Clone)]
pub struct GrpcSchedulerStorageClient {
    inbound_queue: ConnectionPool<InboundQueueServiceClient<Channel>>,
    job_orchestration: ConnectionPool<JobOrchestrationServiceClient<Channel>>,
    scheduler_registration: ConnectionPool<SchedulerRegistrationServiceClient<Channel>>,
    inbound_poll: InboundQueueServiceClient<Channel>,
    scheduler_id: Arc<OnceLock<SchedulerId>>,
    endpoint: Endpoint,
}

impl GrpcSchedulerStorageClient {
    /// Connects pools of `pool_size` connections to the storage gRPC endpoint. Inbound polls use a
    /// connection of their own, which is only established by the first one.
    ///
    /// # Returns
    ///
    /// A new [`GrpcSchedulerStorageClient`] connected to `endpoint` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ConnectionPool::connect`]'s errors, as [`StorageClientError::Transport`], if tonic
    ///   cannot create or connect to the endpoint.
    pub async fn connect(
        endpoint: Endpoint,
        pool_size: NonZeroUsize,
    ) -> Result<Self, StorageClientError> {
        let inbound_queue =
            ConnectionPool::connect(endpoint.clone(), pool_size, InboundQueueServiceClient::new)
                .await
                .map_err(to_transport_error)?;
        let job_orchestration = ConnectionPool::connect(
            endpoint.clone(),
            pool_size,
            JobOrchestrationServiceClient::new,
        )
        .await
        .map_err(to_transport_error)?;
        let scheduler_registration = ConnectionPool::connect(
            endpoint.clone(),
            pool_size,
            SchedulerRegistrationServiceClient::new,
        )
        .await
        .map_err(to_transport_error)?;

        let inbound_poll = InboundQueueServiceClient::new(
            endpoint
                .clone()
                .connect_timeout(POLL_INBOUND_CONNECT_TIMEOUT)
                .http2_keep_alive_interval(POLL_INBOUND_KEEP_ALIVE)
                .keep_alive_timeout(POLL_INBOUND_KEEP_ALIVE)
                .connect_lazy(),
        );

        Ok(Self {
            inbound_queue,
            job_orchestration,
            scheduler_registration,
            inbound_poll,
            scheduler_id: Arc::default(),
            endpoint,
        })
    }

    /// # Returns
    ///
    /// The ID assigned by the storage service on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageClientError::InvalidInput`] if this client has not registered a scheduler.
    fn registered_id(&self) -> Result<SchedulerId, StorageClientError> {
        self.scheduler_id.get().copied().ok_or_else(|| {
            StorageClientError::InvalidInput("scheduler is not registered".to_owned())
        })
    }
}

#[async_trait]
impl SchedulerStorageClient for GrpcSchedulerStorageClient {
    async fn register(&self, host: Host, port: u16) -> Result<SchedulerId, StorageClientError> {
        let request = storage::RegisterSchedulerRequest {
            host: host.into_inner(),
            port: u32::from(port),
        };
        let response = self
            .scheduler_registration
            .get_client()
            .register_scheduler(request)
            .await
            .map_err(|status| match status.code() {
                Code::Unavailable => to_transport_error(status.message()),
                _ => StorageClientError::Server(status.message().to_owned()),
            })?
            .into_inner();
        let registration = response.registration.ok_or_else(|| {
            StorageClientError::Transport(
                "register scheduler response missing `registration` message".to_owned(),
            )
        })?;
        let scheduler_id = SchedulerId::from(registration.scheduler_id);
        self.scheduler_id.set(scheduler_id).map_err(|_| {
            StorageClientError::InvalidInput("scheduler is already registered".to_owned())
        })?;
        Ok(scheduler_id)
    }

    async fn poll_ready(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        let request = poll_ready_tasks_request(max_items, wait)?;
        let response = self
            .inbound_queue
            .get_client()
            .poll_ready_tasks(request)
            .await
            .map_err(|status| inbound_status_to_error(&status))?
            .into_inner();
        poll_ready_tasks_response_to_result(response)
    }

    async fn poll_commit_ready(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        let request = poll_ready_tasks_request(max_items, wait)?;
        let response = self
            .inbound_queue
            .get_client()
            .poll_ready_commit_tasks(request)
            .await
            .map_err(|status| inbound_status_to_error(&status))?
            .into_inner();
        poll_ready_tasks_response_to_result(response)
    }

    async fn poll_cleanup_ready(
        &self,
        max_items: usize,
        wait: Duration,
    ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
        let request = poll_ready_tasks_request(max_items, wait)?;
        let response = self
            .inbound_queue
            .get_client()
            .poll_ready_cleanup_tasks(request)
            .await
            .map_err(|status| inbound_status_to_error(&status))?
            .into_inner();
        poll_ready_tasks_response_to_result(response)
    }

    async fn poll_inbound(
        &self,
        session_id: SessionId,
        acked_seq: u64,
        max_ready: usize,
        wait: Duration,
    ) -> Result<InboundBatch, StorageClientError> {
        let mut request = Request::new(storage::PollInboundRequest {
            scheduler_id: self.registered_id()?.get(),
            session_id,
            acked_seq,
            max_ready: u64::try_from(max_ready).map_err(to_invalid_input_error)?,
            wait_ms: u64::try_from(wait.as_millis()).map_err(to_invalid_input_error)?,
        });
        let timeout = wait.saturating_add(POLL_INBOUND_DEADLINE_MARGIN);
        request.set_timeout(timeout);
        let response =
            tokio::time::timeout(timeout, self.inbound_poll.clone().poll_inbound(request))
                .await
                .map_err(to_transport_error)?
                .map_err(|status| inbound_status_to_error(&status))?
                .into_inner();
        inbound_batch_to_result(response)
    }

    async fn stream_inbound(
        &self,
        controls: watch::Receiver<InboundControl>,
    ) -> Result<InboundBatchStream, StorageClientError> {
        let scheduler_id = self.registered_id()?.get();
        let channel = self
            .endpoint
            .clone()
            .http2_keep_alive_interval(STREAM_KEEP_ALIVE)
            .keep_alive_timeout(STREAM_KEEP_ALIVE)
            .keep_alive_while_idle(true)
            .connect()
            .await
            .map_err(to_transport_error)?;
        let controls = WatchStream::new(controls).map(move |control| -> storage::InboundControl {
            storage::InboundControl {
                scheduler_id,
                session_id: control.session_id,
                acked_seq: control.acked_seq,
                ready_limit: control.ready_limit,
            }
        });
        let batches = InboundQueueServiceClient::new(channel)
            .stream_inbound(controls)
            .await
            .map_err(|status| inbound_status_to_error(&status))?
            .into_inner();
        Ok(Box::pin(batches.map(
            |batch| -> Result<InboundBatch, StorageClientError> {
                inbound_batch_to_result(batch.map_err(|status| inbound_status_to_error(&status))?)
            },
        )))
    }

    async fn job_state(&self, job_id: JobId) -> Result<JobState, StorageClientError> {
        let request = storage::JobIdRequest {
            job_id: job_id.get(),
        };
        let response = self
            .job_orchestration
            .get_client()
            .get_job_state(request)
            .await
            .map_err(|status| match status.code() {
                Code::NotFound => StorageClientError::JobNotFound(job_id),
                Code::Unavailable => to_transport_error(status.message()),
                _ => StorageClientError::Server(status.message().to_owned()),
            })?
            .into_inner();
        job_state_response_to_result(response)
    }
}

/// Maps an inbound-queue gRPC [`Status`] to a [`StorageClientError`].
///
/// # Returns
///
/// The [`StorageClientError`] for `status`'s code:
///
/// * [`StorageClientError::Transport`] for:
///   * `UNAVAILABLE` (a lost or unestablished connection).
///   * `DEADLINE_EXCEEDED` or `CANCELLED` (an expired deadline, which tonic reports as the latter).
///   * `ABORTED` (a call replaced by a newer one of the same scheduler).
///   * Any code that the client derived from a local transport failure.
/// * [`StorageClientError::InvalidInput`] for `INVALID_ARGUMENT`.
/// * [`StorageClientError::Unsupported`] for `UNIMPLEMENTED`.
/// * [`StorageClientError::Server`] for any other code.
fn inbound_status_to_error(status: &Status) -> StorageClientError {
    match status.code() {
        Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Aborted => {
            to_transport_error(status.message())
        }
        _ if status.source().is_some() => to_transport_error(status.message()),
        Code::InvalidArgument => to_invalid_input_error(status.message()),
        Code::Unimplemented => StorageClientError::Unsupported,
        _ => StorageClientError::Server(status.message().to_owned()),
    }
}

/// # Returns
///
/// A [`storage::PollReadyTasksRequest`] carrying `max_items` and `wait` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`u64::try_from`]'s errors, as [`StorageClientError::InvalidInput`], if either value cannot
///   fit in the protobuf field type.
fn poll_ready_tasks_request(
    max_items: usize,
    wait: Duration,
) -> Result<storage::PollReadyTasksRequest, StorageClientError> {
    Ok(storage::PollReadyTasksRequest {
        max_items: u64::try_from(max_items).map_err(to_invalid_input_error)?,
        wait_ms: u64::try_from(wait.as_millis()).map_err(to_invalid_input_error)?,
    })
}

/// # Returns
///
/// A tuple on success, containing:
///
/// * The session ID of `response`'s ready tasks.
/// * `response`'s ready tasks, each converted into an [`InboundEntry`].
fn poll_ready_tasks_response_to_result(
    response: storage::PollReadyTasksResponse,
) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
    let tasks = response.tasks.ok_or_else(|| {
        StorageClientError::Transport(
            "poll ready tasks response missing `tasks` message".to_owned(),
        )
    })?;
    ready_tasks_to_result(tasks)
}

/// # Returns
///
/// A tuple on success, containing:
///
/// * The session ID of `tasks`.
/// * The tasks of `tasks`, each converted into an [`InboundEntry`].
fn ready_tasks_to_result(
    tasks: storage::ReadyTasks,
) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
    let session_id = tasks.session_id;
    let entries = tasks
        .tasks
        .into_iter()
        .map(ready_task_to_inbound_entry)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((session_id, entries))
}

/// # Returns
///
/// `batch` converted into an [`InboundBatch`] on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`ready_task_to_inbound_entry`]'s errors.
fn inbound_batch_to_result(
    batch: storage::InboundBatch,
) -> Result<InboundBatch, StorageClientError> {
    Ok(InboundBatch {
        session_id: batch.session_id,
        seq: batch.seq,
        terminated_job_ids: batch
            .terminated_job_ids
            .into_iter()
            .map(JobId::from)
            .collect(),
        entries: batch
            .tasks
            .into_iter()
            .map(ready_task_to_inbound_entry)
            .collect::<Result<Vec<_>, _>>()?,
    })
}

/// # Returns
///
/// `task` converted into an [`InboundEntry`] on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`StorageClientError::Transport`] if `task` is missing its task ID.
///
/// ## Forwarded from calls
///
/// * [`TaskId::try_from`]'s errors, as [`StorageClientError::Transport`], if `task` has an invalid
///   task ID.
fn ready_task_to_inbound_entry(
    task: storage::ReadyTask,
) -> Result<InboundEntry, StorageClientError> {
    let task_id = task
        .task_id
        .ok_or_else(|| StorageClientError::Transport("ready task missing task ID".to_owned()))
        .and_then(|task_id| {
            TaskId::try_from(task_id)
                .map_err(|error| StorageClientError::Transport(error.to_string()))
        })?;
    Ok(InboundEntry {
        resource_group_id: ResourceGroupId::from(task.resource_group_id),
        job_id: JobId::from(task.job_id),
        task_id,
        class: if task.is_control && matches!(task_id, TaskId::Index(_)) {
            TaskClass::Control
        } else {
            TaskClass::Regular
        },
    })
}

/// # Returns
///
/// [`storage::JobStateResponse`] converted into a [`JobState`] on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`storage::JobState::try_from`]'s errors, as [`StorageClientError::Transport`], if the
///   response carries an unrecognized job state.
/// * [`JobState::try_from`]'s errors, as [`StorageClientError::Transport`], if the response's job
///   state is unspecified.
fn job_state_response_to_result(
    response: storage::JobStateResponse,
) -> Result<JobState, StorageClientError> {
    let proto_state = storage::JobState::try_from(response.state)
        .map_err(|error| StorageClientError::Transport(error.to_string()))?;
    JobState::try_from(proto_state)
        .map_err(|error| StorageClientError::Transport(error.to_string()))
}

/// Converts a displayable transport-layer error into [`StorageClientError::Transport`].
///
/// # Returns
///
/// A [`StorageClientError::Transport`] containing `error`'s display string.
fn to_transport_error(error: impl std::fmt::Display) -> StorageClientError {
    StorageClientError::Transport(error.to_string())
}

/// Converts a displayable out-of-range error into [`StorageClientError::InvalidInput`].
///
/// # Returns
///
/// A [`StorageClientError::InvalidInput`] containing `error`'s display string.
fn to_invalid_input_error(error: impl std::fmt::Display) -> StorageClientError {
    StorageClientError::InvalidInput(error.to_string())
}

#[cfg(test)]
mod tests {
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::TaskId;
    use spider_proto_rust::common;
    use spider_proto_rust::storage;
    use spider_proto_rust::storage::InboundQueueService;
    use spider_proto_rust::storage::InboundQueueServiceServer;
    use spider_proto_rust::storage::SchedulerRegistrationService;
    use spider_proto_rust::storage::SchedulerRegistrationServiceServer;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;
    use tokio::net::TcpSocket;
    use tokio::net::TcpStream;
    use tonic::Response;
    use tonic::Streaming;
    use tonic::codegen::BoxStream;
    use tonic::transport::Server;
    use tonic::transport::server::TcpIncoming;

    use super::*;

    const SESSION_ID: SessionId = 11;
    const RESOURCE_GROUP_ID: u64 = 3;
    const JOB_ID: u64 = 5;
    const TASK_INDEX: usize = 7;
    const SCHEDULER_ID: u64 = 13;
    const WAIT: Duration = Duration::from_millis(17);

    #[derive(Clone)]
    struct MockStorage;

    #[async_trait]
    impl SchedulerRegistrationService for MockStorage {
        async fn register_scheduler(
            &self,
            _request: Request<storage::RegisterSchedulerRequest>,
        ) -> Result<Response<storage::RegisterSchedulerResponse>, Status> {
            Ok(Response::new(storage::RegisterSchedulerResponse {
                registration: Some(storage::SchedulerRegistration {
                    scheduler_id: SCHEDULER_ID,
                    session_id: SESSION_ID,
                }),
            }))
        }

        async fn get_schedulers(
            &self,
            _request: Request<common::Void>,
        ) -> Result<Response<storage::GetSchedulersResponse>, Status> {
            Err(Status::internal("unexpected call"))
        }
    }

    #[async_trait]
    impl InboundQueueService for MockStorage {
        type StreamInboundStream = BoxStream<storage::InboundBatch>;

        async fn poll_ready_tasks(
            &self,
            _request: Request<storage::PollReadyTasksRequest>,
        ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
            Err(Status::internal("unexpected call"))
        }

        async fn poll_ready_commit_tasks(
            &self,
            _request: Request<storage::PollReadyTasksRequest>,
        ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
            Err(Status::internal("unexpected call"))
        }

        async fn poll_ready_cleanup_tasks(
            &self,
            _request: Request<storage::PollReadyTasksRequest>,
        ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
            Err(Status::internal("unexpected call"))
        }

        async fn poll_inbound(
            &self,
            request: Request<storage::PollInboundRequest>,
        ) -> Result<Response<storage::InboundBatch>, Status> {
            let expected = storage::PollInboundRequest {
                scheduler_id: SCHEDULER_ID,
                session_id: SESSION_ID,
                acked_seq: 1,
                max_ready: 19,
                wait_ms: 17,
            };
            if request.into_inner() != expected {
                return Err(Status::internal("unexpected request"));
            }
            Ok(Response::new(storage::InboundBatch {
                session_id: SESSION_ID,
                seq: 2,
                terminated_job_ids: vec![JOB_ID],
                tasks: [TaskId::Index(TASK_INDEX), TaskId::Commit, TaskId::Cleanup]
                    .map(|task_id| storage::ReadyTask {
                        resource_group_id: RESOURCE_GROUP_ID,
                        job_id: JOB_ID,
                        task_id: Some(common::TaskId::from(task_id)),
                        is_control: false,
                    })
                    .to_vec(),
            }))
        }

        async fn stream_inbound(
            &self,
            request: Request<Streaming<storage::InboundControl>>,
        ) -> Result<Response<Self::StreamInboundStream>, Status> {
            let mut controls = request.into_inner();
            let expected = storage::InboundControl {
                scheduler_id: SCHEDULER_ID,
                session_id: SESSION_ID,
                acked_seq: 1,
                ready_limit: 19,
            };
            if controls.message().await? != Some(expected) {
                return Err(Status::internal("unexpected request"));
            }
            Ok(Response::new(Box::pin(controls.map(|control| {
                Ok(storage::InboundBatch {
                    session_id: SESSION_ID,
                    seq: control?.acked_seq + 1,
                    terminated_job_ids: vec![JOB_ID],
                    tasks: Vec::new(),
                })
            }))))
        }
    }

    /// # Returns
    ///
    /// A client connected to a server that runs the services of [`MockStorage`], where the inbound
    /// queue service is only available if `has_inbound_queue` is set.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TcpListener::bind`]'s errors.
    /// * [`TcpListener::local_addr`]'s errors.
    /// * [`Endpoint::from_shared`]'s errors.
    /// * [`GrpcSchedulerStorageClient::connect`]'s errors.
    async fn connect_to_mock_storage(
        has_inbound_queue: bool,
    ) -> anyhow::Result<GrpcSchedulerStorageClient> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        let router = Server::builder()
            .add_service(SchedulerRegistrationServiceServer::new(MockStorage))
            .add_optional_service(
                has_inbound_queue.then(|| InboundQueueServiceServer::new(MockStorage)),
            );
        tokio::spawn(router.serve_with_incoming(TcpIncoming::from(listener)));
        Ok(GrpcSchedulerStorageClient::connect(endpoint, NonZeroUsize::MIN).await?)
    }

    #[tokio::test]
    async fn poll_inbound_sends_registered_id_and_converts_batch() -> anyhow::Result<()> {
        let client = connect_to_mock_storage(true).await?;
        assert!(matches!(
            client.poll_inbound(SESSION_ID, 1, 19, WAIT).await,
            Err(StorageClientError::InvalidInput(_))
        ));

        client
            .clone()
            .register(
                Host::new("localhost".to_owned()).expect("host should be valid"),
                1,
            )
            .await?;
        let batch = client.poll_inbound(SESSION_ID, 1, 19, WAIT).await?;

        assert_eq!(
            batch,
            InboundBatch {
                session_id: SESSION_ID,
                seq: 2,
                terminated_job_ids: vec![JobId::from(JOB_ID)],
                entries: [TaskId::Index(TASK_INDEX), TaskId::Commit, TaskId::Cleanup]
                    .map(|task_id| InboundEntry {
                        resource_group_id: ResourceGroupId::from(RESOURCE_GROUP_ID),
                        job_id: JobId::from(JOB_ID),
                        task_id,
                        class: TaskClass::Regular,
                    })
                    .to_vec(),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn stream_inbound_sends_each_control_and_converts_batches() -> anyhow::Result<()> {
        const TIMEOUT: Duration = Duration::from_secs(5);

        let client = connect_to_mock_storage(true).await?;
        client
            .register(
                Host::new("localhost".to_owned()).expect("host should be valid"),
                1,
            )
            .await?;
        let mut control = InboundControl {
            session_id: SESSION_ID,
            acked_seq: 1,
            ready_limit: 19,
        };
        let (control_sender, control_receiver) = watch::channel(control);
        let mut batches = client.stream_inbound(control_receiver).await?;
        for acked_seq in [2, 3] {
            control.acked_seq = acked_seq;
            control_sender.send(control)?;
            let batch = tokio::time::timeout(TIMEOUT, batches.next())
                .await?
                .ok_or_else(|| anyhow::anyhow!("the stream ended"))??;
            assert_eq!(
                batch,
                InboundBatch {
                    session_id: SESSION_ID,
                    seq: acked_seq + 1,
                    terminated_job_ids: vec![JobId::from(JOB_ID)],
                    entries: Vec::new(),
                }
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn poll_inbound_is_unsupported_if_server_does_not_implement_it() -> anyhow::Result<()> {
        let client = connect_to_mock_storage(false).await?;
        client
            .register(
                Host::new("localhost".to_owned()).expect("host should be valid"),
                1,
            )
            .await?;

        assert!(matches!(
            client.poll_inbound(SESSION_ID, 1, 19, WAIT).await,
            Err(StorageClientError::Unsupported)
        ));
        Ok(())
    }

    #[tokio::test]
    async fn poll_inbound_reports_dropped_connection_as_transport_error() -> anyhow::Result<()> {
        const MAX_REQUEST_SIZE: usize = 4096;

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let _ = stream.read(&mut [0; MAX_REQUEST_SIZE]).await;
                tokio::time::sleep(WAIT).await;
            }
        });
        let client = GrpcSchedulerStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
        client
            .scheduler_id
            .set(SchedulerId::from(SCHEDULER_ID))
            .expect("the client should not be registered");

        for _ in 0..3 {
            let result = client.poll_inbound(SESSION_ID, 1, 19, WAIT).await;
            assert!(
                matches!(result, Err(StorageClientError::Transport(_))),
                "unexpected poll result: {result:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn poll_inbound_gives_up_connecting_to_a_silent_host() -> anyhow::Result<()> {
        const MAX_POLL_DURATION: Duration = Duration::from_secs(8);
        const SILENCE: Duration = Duration::from_millis(300);

        let socket = TcpSocket::new_v4()?;
        socket.bind("127.0.0.1:0".parse()?)?;
        let listener = socket.listen(4)?;
        let address = listener.local_addr()?;
        let endpoint = Endpoint::from_shared(format!("http://{address}"))?;
        let client = GrpcSchedulerStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
        client
            .scheduler_id
            .set(SchedulerId::from(SCHEDULER_ID))
            .expect("the client should not be registered");

        // Once the accept queue is full, the kernel drops further connection attempts.
        for _ in 0..3 {
            drop(listener.accept().await?);
        }
        let mut connections = Vec::new();
        while let Ok(connection) = tokio::time::timeout(SILENCE, TcpStream::connect(address)).await
        {
            connections.push(connection?);
        }

        for _ in 0..2 {
            let result = tokio::time::timeout(
                MAX_POLL_DURATION,
                client.poll_inbound(SESSION_ID, 1, 19, WAIT),
            )
            .await?;
            assert!(
                matches!(result, Err(StorageClientError::Transport(_))),
                "unexpected poll result: {result:?}"
            );
        }
        drop(connections);
        Ok(())
    }

    #[tokio::test]
    async fn poll_inbound_replaces_a_connection_that_went_silent() -> anyhow::Result<()> {
        const RECOVERY_TIMEOUT: Duration = Duration::from_secs(15);

        let backend = TcpListener::bind("127.0.0.1:0").await?;
        let backend_address = backend.local_addr()?;
        tokio::spawn(
            Server::builder()
                .add_service(InboundQueueServiceServer::new(MockStorage))
                .serve_with_incoming(TcpIncoming::from(backend)),
        );
        let proxy = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Endpoint::from_shared(format!("http://{}", proxy.local_addr()?))?;
        // Every connection accepted before the generation changes stays open but goes silent.
        let (generation, _) = watch::channel(0);
        tokio::spawn({
            let generation = generation.clone();
            async move {
                while let Ok((mut client, _)) = proxy.accept().await {
                    let mut silenced = generation.subscribe();
                    tokio::spawn(async move {
                        let mut server = TcpStream::connect(backend_address).await?;
                        tokio::select! {
                            result = tokio::io::copy_bidirectional(&mut client, &mut server) => {
                                result.map(|_| ())
                            }
                            _ = silenced.changed() => std::future::pending().await,
                        }
                    });
                }
            }
        });

        let client = GrpcSchedulerStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
        client
            .scheduler_id
            .set(SchedulerId::from(SCHEDULER_ID))
            .expect("the client should not be registered");
        client.poll_inbound(SESSION_ID, 1, 19, WAIT).await?;
        generation.send(1)?;
        tokio::time::timeout(RECOVERY_TIMEOUT, async {
            while client.poll_inbound(SESSION_ID, 1, 19, WAIT).await.is_err() {}
        })
        .await?;
        Ok(())
    }

    #[test]
    fn inbound_status_maps_expired_deadline_and_replaced_call_to_transport() {
        for status in [
            Status::cancelled("Timeout expired"),
            Status::deadline_exceeded("deadline exceeded"),
            Status::aborted("superseded"),
        ] {
            assert!(matches!(
                inbound_status_to_error(&status),
                StorageClientError::Transport(_)
            ));
        }
    }

    #[test]
    fn poll_ready_tasks_response_converts_entries() {
        let response = storage::PollReadyTasksResponse {
            tasks: Some(storage::ReadyTasks {
                session_id: SESSION_ID,
                tasks: vec![storage::ReadyTask {
                    resource_group_id: RESOURCE_GROUP_ID,
                    job_id: JOB_ID,
                    task_id: Some(common::TaskId::from(TaskId::Index(TASK_INDEX))),
                    is_control: false,
                }],
            }),
        };

        let (session_id, entries) = poll_ready_tasks_response_to_result(response)
            .expect("poll response conversion should succeed");

        assert_eq!(session_id, SESSION_ID);
        assert_eq!(
            entries,
            vec![InboundEntry {
                resource_group_id: ResourceGroupId::from(RESOURCE_GROUP_ID),
                job_id: JobId::from(JOB_ID),
                task_id: TaskId::Index(TASK_INDEX),
                class: TaskClass::Regular,
            }]
        );
    }

    #[test]
    fn poll_ready_tasks_response_rejects_missing_task_id() {
        const MISSING_TASK_ID_MESSAGE: &str = "missing task ID";

        let response = storage::PollReadyTasksResponse {
            tasks: Some(storage::ReadyTasks {
                session_id: SESSION_ID,
                tasks: vec![storage::ReadyTask {
                    resource_group_id: RESOURCE_GROUP_ID,
                    job_id: JOB_ID,
                    task_id: None,
                    is_control: false,
                }],
            }),
        };

        match poll_ready_tasks_response_to_result(response) {
            Err(StorageClientError::Transport(message)) => {
                assert!(message.contains(MISSING_TASK_ID_MESSAGE));
            }
            result => panic!("unexpected poll response conversion result: {result:?}"),
        }
    }

    #[test]
    fn poll_ready_tasks_response_rejects_missing_tasks() {
        let response = storage::PollReadyTasksResponse { tasks: None };

        assert!(matches!(
            poll_ready_tasks_response_to_result(response),
            Err(StorageClientError::Transport(_))
        ));
    }

    #[test]
    fn inbound_status_maps_unavailable_to_transport() {
        const MESSAGE: &str = "inbound queue is closed";
        let status = tonic::Status::unavailable(MESSAGE);

        match inbound_status_to_error(&status) {
            StorageClientError::Transport(message) => assert_eq!(message, MESSAGE),
            error => panic!("unexpected inbound status mapping: {error:?}"),
        }
    }

    #[test]
    fn inbound_status_maps_invalid_argument_to_invalid_input() {
        const MESSAGE: &str = "bad max_items";
        let status = tonic::Status::invalid_argument(MESSAGE);

        match inbound_status_to_error(&status) {
            StorageClientError::InvalidInput(message) => assert_eq!(message, MESSAGE),
            error => panic!("unexpected inbound status mapping: {error:?}"),
        }
    }

    #[test]
    fn inbound_status_maps_other_codes_to_server() {
        let status = tonic::Status::internal("boom");

        assert!(matches!(
            inbound_status_to_error(&status),
            StorageClientError::Server(_)
        ));
    }
}
