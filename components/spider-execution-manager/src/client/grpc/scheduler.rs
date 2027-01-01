//! gRPC-backed [`SchedulerClient`] implementation.

use std::num::NonZeroUsize;

use async_trait::async_trait;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_proto_rust::scheduler::SchedulerServiceClient;
use spider_proto_rust::scheduler::{self};
use spider_utils::grpc::client::ConnectionPool;
use tonic::Code;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::client::SchedulerClient;
use crate::client::SchedulerError;
use crate::client::SchedulerResponse;
use crate::client::grpc::keep_alive;

/// gRPC-backed [`SchedulerClient`] implementation.
#[derive(Debug, Clone)]
pub struct GrpcSchedulerClient {
    connection_pool: ConnectionPool<SchedulerServiceClient<Channel>>,
    is_control_only: bool,
}

impl GrpcSchedulerClient {
    /// Connects a pool of `pool_size` connections to the scheduler gRPC endpoint. A connection
    /// whose peer stops responding is closed, which fails its open calls. If `is_control_only` is
    /// set, the scheduler is asked only for control tasks.
    ///
    /// # Returns
    ///
    /// A new [`GrpcSchedulerClient`] connected to `endpoint` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ConnectionPool::connect`]'s errors, as [`SchedulerError::Transport`], if a connection to
    ///   `endpoint` fails to establish.
    pub async fn connect(
        endpoint: Endpoint,
        pool_size: NonZeroUsize,
        is_control_only: bool,
    ) -> Result<Self, SchedulerError> {
        let connection_pool =
            ConnectionPool::connect(keep_alive(endpoint), pool_size, SchedulerServiceClient::new)
                .await
                .map_err(to_transport_error)?;

        Ok(Self {
            connection_pool,
            is_control_only,
        })
    }
}

#[async_trait]
impl SchedulerClient for GrpcSchedulerClient {
    async fn next_task(
        &self,
        em_id: ExecutionManagerId,
        resource_group_id: Option<ResourceGroupId>,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
        wait_time_ms: u64,
    ) -> Result<SchedulerResponse, SchedulerError> {
        let RequestProgress {
            requests,
            prev_assignments,
        } = progress;
        let mut prev_assignments: Vec<_> = prev_assignments.into_iter().map(Into::into).collect();
        // A poll without a task hasn't ended the request, so all polls have the same number. A lost
        // answer ends it.
        loop {
            let response = self
                .connection_pool
                .get_client()
                .next_task(scheduler::NextTaskRequest {
                    execution_manager_id: em_id.get(),
                    prev_assignments: std::mem::take(&mut prev_assignments),
                    wait_time_ms,
                    resource_group_id: resource_group_id.map(|id| id.get()),
                    is_ahead: false,
                    is_control_only: self.is_control_only,
                    num_requests: requests.num_requests,
                    open_requests: requests.open_requests.clone(),
                    num_executors: Some(to_u32(num_executors)),
                })
                .await
                .map_err(|status| status_to_error(&status))?
                .into_inner();

            let assignment: Option<SchedulerResponse> =
                response.try_into().map_err(to_protocol_error)?;
            if let Some(assignment) = assignment {
                return Ok(assignment);
            }
        }
    }

    async fn next_task_ahead(
        &self,
        em_id: ExecutionManagerId,
        resource_group_id: Option<ResourceGroupId>,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
    ) -> Result<Option<SchedulerResponse>, SchedulerError> {
        self.connection_pool
            .get_client()
            .next_task(scheduler::NextTaskRequest {
                execution_manager_id: em_id.get(),
                prev_assignments: progress
                    .prev_assignments
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                wait_time_ms: 0,
                resource_group_id: resource_group_id.map(|id| id.get()),
                is_ahead: true,
                is_control_only: self.is_control_only,
                num_requests: progress.requests.num_requests,
                open_requests: progress.requests.open_requests,
                num_executors: Some(to_u32(num_executors)),
            })
            .await
            .map_err(|status| status_to_error(&status))?
            .into_inner()
            .try_into()
            .map_err(to_protocol_error)
    }

    async fn heartbeat(
        &self,
        em_id: ExecutionManagerId,
        num_executors: NonZeroUsize,
        progress: RequestProgress,
    ) -> Result<(), SchedulerError> {
        self.connection_pool
            .get_client()
            .heartbeat(scheduler::HeartbeatRequest {
                execution_manager_id: em_id.get(),
                num_executors: Some(to_u32(num_executors)),
                prev_assignments: progress
                    .prev_assignments
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                is_control_only: self.is_control_only,
                num_requests: progress.requests.num_requests,
                open_requests: progress.requests.open_requests,
            })
            .await
            .map_err(|status| status_to_error(&status))?;
        Ok(())
    }

    async fn shutdown(
        &self,
        em_id: ExecutionManagerId,
        prev_assignments: Vec<TaskAssignmentRecord>,
    ) {
        if let Err(error) = self
            .connection_pool
            .get_client()
            .shutdown(scheduler::ShutdownRequest {
                execution_manager_id: em_id.get(),
                prev_assignments: prev_assignments.into_iter().map(Into::into).collect(),
            })
            .await
        {
            tracing::warn!(
                em_id = ? em_id,
                error = ? error,
                "Failed to notify scheduler shutdown."
            );
        }
    }
}

fn to_u32(num_executors: NonZeroUsize) -> u32 {
    u32::try_from(num_executors.get()).unwrap_or(u32::MAX)
}

/// Maps a scheduler gRPC [`Status`] to a [`SchedulerError`].
///
/// # Returns
///
/// The [`SchedulerError`] for `status`'s code:
///
/// * [`SchedulerError::Transport`] for `UNAVAILABLE` (a lost or unestablished connection).
/// * [`SchedulerError::Server`] for any other code (the scheduler returned an error response).
fn status_to_error(status: &Status) -> SchedulerError {
    match status.code() {
        Code::Unavailable => to_transport_error(status.message()),
        _ => SchedulerError::Server(status.message().to_owned()),
    }
}

/// Converts a displayable transport-layer error into [`SchedulerError::Transport`].
///
/// # Returns
///
/// A [`SchedulerError::Transport`] containing `error`'s display string.
fn to_transport_error(error: impl std::fmt::Display) -> SchedulerError {
    SchedulerError::Transport(error.to_string())
}

/// Converts a displayable protocol-layer error into [`SchedulerError::Protocol`].
///
/// # Returns
///
/// A [`SchedulerError::Protocol`] containing `error`'s display string.
fn to_protocol_error(error: impl std::fmt::Display) -> SchedulerError {
    SchedulerError::Protocol(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::Mutex;

    use spider_core::types::scheduler::RequestNumbers;
    use spider_proto_rust::common;
    use spider_proto_rust::scheduler::SchedulerService;
    use spider_proto_rust::scheduler::SchedulerServiceServer;
    use spider_proto_rust::scheduler::next_task_response;
    use tonic::Request;
    use tonic::Response;
    use tonic::transport::Server;
    use tonic::transport::server::TcpIncoming;

    use super::*;

    /// What a request or a heartbeat says: the numbers of its requests and of its executors, and
    /// whether the execution manager takes only control tasks.
    type Message = (RequestNumbers, Option<u32>, bool);

    /// Records the messages and has no task.
    #[derive(Clone, Default)]
    struct RecordingScheduler {
        messages: Arc<Mutex<Vec<Message>>>,
    }

    impl RecordingScheduler {
        fn record(
            &self,
            num_requests: u64,
            open_requests: Vec<u64>,
            num_executors: Option<u32>,
            is_control_only: bool,
        ) {
            let requests = RequestNumbers {
                num_requests,
                open_requests,
            };
            self.messages
                .lock()
                .expect("no test panics with the lock")
                .push((requests, num_executors, is_control_only));
        }
    }

    #[async_trait]
    impl SchedulerService for RecordingScheduler {
        async fn next_task(
            &self,
            request: Request<scheduler::NextTaskRequest>,
        ) -> Result<Response<scheduler::NextTaskResponse>, Status> {
            let request = request.into_inner();
            self.record(
                request.num_requests,
                request.open_requests,
                request.num_executors,
                request.is_control_only,
            );
            // A poll is repeated until there is a task.
            if !request.is_ahead {
                return Err(Status::internal("no task"));
            }
            Ok(Response::new(scheduler::NextTaskResponse {
                result: Some(next_task_response::Result::NoTask(common::Void {})),
            }))
        }

        async fn heartbeat(
            &self,
            request: Request<scheduler::HeartbeatRequest>,
        ) -> Result<Response<common::Void>, Status> {
            let request = request.into_inner();
            self.record(
                request.num_requests,
                request.open_requests,
                request.num_executors,
                request.is_control_only,
            );
            Ok(Response::new(common::Void {}))
        }

        async fn shutdown(
            &self,
            _request: Request<scheduler::ShutdownRequest>,
        ) -> Result<Response<common::Void>, Status> {
            Ok(Response::new(common::Void {}))
        }
    }

    #[tokio::test]
    async fn every_message_tells_the_executors_and_the_open_requests() -> anyhow::Result<()> {
        for is_control_only in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
            let server = RecordingScheduler::default();
            tokio::spawn(
                Server::builder()
                    .add_service(SchedulerServiceServer::new(server.clone()))
                    .serve_with_incoming(TcpIncoming::from(listener)),
            );
            let client =
                GrpcSchedulerClient::connect(endpoint, NonZeroUsize::MIN, is_control_only).await?;
            let em_id = ExecutionManagerId::random();
            let num_executors = NonZeroUsize::MIN.saturating_add(3);
            let progress = RequestProgress {
                requests: RequestNumbers {
                    num_requests: 5,
                    open_requests: vec![2, 5],
                },
                prev_assignments: Vec::new(),
            };
            assert!(
                client
                    .next_task(em_id, None, num_executors, progress.clone(), 1)
                    .await
                    .is_err()
            );
            assert!(
                client
                    .next_task_ahead(em_id, None, num_executors, progress.clone())
                    .await?
                    .is_none()
            );
            client
                .heartbeat(em_id, num_executors, progress.clone())
                .await?;
            let messages = server.messages.lock().expect("no test panics").clone();
            assert_eq!(
                messages,
                vec![(progress.requests, Some(4), is_control_only); 3]
            );
        }
        Ok(())
    }

    #[test]
    fn status_maps_unavailable_to_transport() {
        const MESSAGE: &str = "connection lost";
        match status_to_error(&Status::unavailable(MESSAGE)) {
            SchedulerError::Transport(message) => assert!(message.contains(MESSAGE)),
            error => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn status_maps_internal_to_server() {
        const MESSAGE: &str = "boom";
        match status_to_error(&Status::internal(MESSAGE)) {
            SchedulerError::Server(message) => assert!(message.contains(MESSAGE)),
            error => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn status_maps_not_found_to_server() {
        match status_to_error(&Status::not_found("execution manager not found")) {
            SchedulerError::Server(_) => {}
            error => panic!("unexpected error: {error:?}"),
        }
    }
}
