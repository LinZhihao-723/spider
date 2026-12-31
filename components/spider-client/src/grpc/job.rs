//! gRPC client implementation wrapping [`JobOrchestrationServiceClient`].

use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use spider_core::job::JobProgress;
use spider_core::job::JobState;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorValue;
use spider_core::task::PairOrder;
use spider_core::task::TaskGraph;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskOutput;
use spider_proto_rust::error::Error as ProtoError;
use spider_proto_rust::storage::JobOrchestrationServiceClient;
use spider_proto_rust::storage::{self};
use spider_utils::grpc::client::ConnectionPool;
use spider_utils::grpc::retry::RetryConfig;
use spider_utils::grpc::retry::call_with_retry;
use spider_utils::grpc::retry::is_client_failure;
use spider_utils::grpc::retry::read_with_retry;
use spider_utils::grpc::retry::send_once_with_retry;
use spider_utils::grpc::retry::was_never_sent;
use tokio::time::Instant;
use tonic::Code;
use tonic::Response;
use tonic::Status;
use tonic::transport::Channel;
use tonic::transport::Endpoint;

use crate::error::ClientError;
use crate::error::to_transport_error;

/// gRPC client for the storage server's job-orchestration service.
#[derive(Debug, Clone)]
pub struct JobOrchestrationClient {
    connection_pool: ConnectionPool<JobOrchestrationServiceClient<Channel>>,
    retry_config: RetryConfig,
}

impl JobOrchestrationClient {
    /// Connects a pool of `pool_size` connections to the job-orchestration gRPC endpoint.
    ///
    /// # Returns
    ///
    /// A new [`JobOrchestrationClient`] connected to `endpoint` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ConnectionPool::connect`]'s errors, as [`ClientError::Transport`], if tonic cannot
    ///   create or connect to the endpoint.
    pub async fn connect(
        endpoint: Endpoint,
        pool_size: NonZeroUsize,
        retry_config: RetryConfig,
    ) -> Result<Self, ClientError> {
        let connection_pool =
            ConnectionPool::connect(endpoint, pool_size, JobOrchestrationServiceClient::new)
                .await
                .map_err(to_transport_error)?;

        Ok(Self {
            connection_pool,
            retry_config,
        })
    }

    /// Serializes and zstd-compresses the task graph and task graph input, registers the job, and
    /// returns its assigned job ID.
    ///
    /// If the connection is lost before the answer, or the storage server stops, registers the job
    /// again, which can leave behind another job that nobody starts.
    ///
    /// # Returns
    ///
    /// The [`JobId`] the storage server assigned to the registered job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::register_job`]'s errors.
    pub async fn submit_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<JobId, ClientError> {
        let response = self
            .register_job(resource_group_id, task_graph, task_graph_input, false)
            .await?;
        Ok(JobId::from(response.job_id))
    }

    /// Like [`Self::submit_job`], but also starts the job, with a second call if the storage server
    /// is too old to do it in one. Never registers more than one job.
    ///
    /// # Returns
    ///
    /// The [`JobId`] the storage server assigned to the started job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::register_job`]'s errors.
    /// * [`Self::start_job`]'s errors, except [`ClientError::InvalidJobState`], which means that an
    ///   earlier try has started the job.
    pub async fn submit_and_start_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<JobId, ClientError> {
        let response = self
            .register_job(resource_group_id, task_graph, task_graph_input, true)
            .await?;
        let job_id = JobId::from(response.job_id);
        if response.is_started {
            return Ok(job_id);
        }
        match self.start_job(job_id).await {
            Ok(_) | Err(ClientError::InvalidJobState(_)) => Ok(job_id),
            Err(error) => Err(error),
        }
    }

    /// Starts a registered job.
    ///
    /// # Returns
    ///
    /// The job's [`JobState`] after the start request is accepted on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::change_job_state`]'s errors.
    pub async fn start_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let call = async |mut client: JobOrchestrationServiceClient<Channel>, request| {
            client.start_job(request).await
        };
        let has_worked = |state| {
            !matches!(
                state,
                JobState::Ready | JobState::CleanupReady | JobState::Cancelled
            )
        };
        self.change_job_state(job_id, call, has_worked).await
    }

    /// Cancels a job.
    ///
    /// # Returns
    ///
    /// The job's [`JobState`] after the cancellation request is accepted on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::change_job_state`]'s errors.
    pub async fn cancel_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let call = async |mut client: JobOrchestrationServiceClient<Channel>, request| {
            client.cancel_job(request).await
        };
        let has_worked = |state| matches!(state, JobState::CleanupReady | JobState::Cancelled);
        self.change_job_state(job_id, call, has_worked).await
    }

    /// Gets the current state of a job.
    ///
    /// # Returns
    ///
    /// The job's current [`JobState`] on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`job_state_response_to_result`]'s errors.
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_state`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_state(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.get_job_state(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        job_state_response_to_result(response)
    }

    /// Gets a job's task outputs.
    ///
    /// # Returns
    ///
    /// The job's outputs, deserialized from the storage wire format into opaque msgpack payloads,
    /// on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_outputs`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`SerializedTaskOutputs::deserialize_from_raw`]'s errors, as
    ///   [`ClientError::Deserialization`].
    pub async fn get_job_outputs(&self, job_id: JobId) -> Result<Vec<TaskOutput>, ClientError> {
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.get_job_outputs(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        SerializedTaskOutputs::deserialize_from_raw(&response.serialized_outputs)
            .map_err(|error| ClientError::Deserialization(error.to_string()))
    }

    /// Gets the final values of the aggregators that a job defines.
    ///
    /// # Returns
    ///
    /// The ID and the final value of each aggregator that the job defines, in ascending order of
    /// the IDs, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`job_aggregator_values_response_to_result`]'s errors.
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_aggregator_values`]'s errors, mapped by their
    ///   gRPC status code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_aggregator_values(
        &self,
        job_id: JobId,
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, ClientError> {
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.get_job_aggregator_values(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        job_aggregator_values_response_to_result(response)
    }

    /// Gets pairs of an aggregator that adds up maps.
    ///
    /// # Returns
    ///
    /// The page that answers `query` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`AggregatorMapQuery::validate`]'s errors, as [`ClientError::InvalidArgument`].
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_aggregator_map`]'s errors, mapped by their gRPC
    ///   status code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_aggregator_map_page(
        &self,
        job_id: JobId,
        aggregator: AggregatorId,
        query: AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, ClientError> {
        query
            .validate()
            .map_err(|error| ClientError::InvalidArgument(error.to_string()))?;
        let request = storage::JobAggregatorMapRequest {
            job_id: job_id.get(),
            aggregator_id: aggregator.get(),
            order: storage::AggregatorPairOrder::from(query.order).into(),
            limit: query.limit,
            after_key: query.after_key,
            with_num_keys: query.with_num_keys,
        };
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = request.clone();
            async move { client.get_job_aggregator_map(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        Ok(response.into())
    }

    /// Gets all pairs of an aggregator that adds up maps, page by page.
    ///
    /// # Returns
    ///
    /// The pairs, in ascending order of their keys, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::Deserialization`] if a page doesn't get further than the one before it.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::get_job_aggregator_map_page`]'s errors.
    pub async fn get_job_aggregator_map(
        &self,
        job_id: JobId,
        aggregator: AggregatorId,
    ) -> Result<Vec<(Vec<u8>, i64)>, ClientError> {
        let mut pairs = Vec::new();
        let mut after_key = None;
        loop {
            let query = AggregatorMapQuery {
                order: PairOrder::KeyAscending,
                limit: None,
                after_key: after_key.clone(),
                with_num_keys: false,
            };
            let mut page = self
                .get_job_aggregator_map_page(job_id, aggregator, query)
                .await?;
            pairs.append(&mut page.pairs);
            if page.next_after_key.is_none() {
                return Ok(pairs);
            }
            if page.next_after_key <= after_key {
                return Err(ClientError::Deserialization(
                    "a page of an aggregator's map doesn't get further than the one before it"
                        .to_owned(),
                ));
            }
            after_key = page.next_after_key;
        }
    }

    /// Gets a job's error message.
    ///
    /// # Returns
    ///
    /// The job's error message on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_error`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_error(&self, job_id: JobId) -> Result<String, ClientError> {
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.get_job_error(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        Ok(response.error_message)
    }

    /// Waits until a root job has ended, but at most for `wait`, unless the storage server is
    /// unavailable. If the storage server is too old for this, asks for the job's state again and
    /// again.
    ///
    /// # Returns
    ///
    /// The job's state, with its outputs if it has succeeded, or its error message if it has
    /// failed, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`wait_job_response_to_result`]'s errors.
    /// * [`Self::poll_job`]'s errors.
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn wait_job(
        &self,
        job_id: JobId,
        wait: Duration,
    ) -> Result<JobProgress, ClientError> {
        let deadline = Instant::now().checked_add(wait);
        loop {
            let pool = self.connection_pool.clone();
            let result = read_with_retry(self.retry_config, move || {
                let mut client = pool.get_client();
                let wait_ms = time_until(deadline).as_nanos().div_ceil(1_000_000);
                let request = storage::WaitJobRequest {
                    job_id: job_id.get(),
                    wait_ms: u64::try_from(wait_ms).unwrap_or(u64::MAX),
                };
                async move { client.wait_job(request).await }
            })
            .await;
            let progress = match result {
                Ok(response) => wait_job_response_to_result(response.into_inner())?,
                Err(status) if status.code() == Code::Unimplemented => {
                    return self.poll_job(job_id, deadline).await;
                }
                Err(status) => return Err(job_status_to_error(&status)),
            };
            if progress.state.is_terminal() || time_until(deadline).is_zero() {
                return Ok(progress);
            }
        }
    }

    /// Gets the IDs of a job's direct children.
    ///
    /// # Returns
    ///
    /// The IDs of the children created so far, in ascending order, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidArgument`],
    ///   [`ClientError::Unauthenticated`], [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_child_job_ids`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidArgument`],
    ///   [`ClientError::Unauthenticated`], [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_child_job_ids(&self, job_id: JobId) -> Result<Vec<JobId>, ClientError> {
        let pool = self.connection_pool.clone();
        let response = read_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.get_child_job_ids(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        Ok(response.job_ids.into_iter().map(JobId::from).collect())
    }

    /// Serializes and zstd-compresses the task graph and task graph input, and registers the job.
    /// If `start`, asks the storage server to start it too.
    ///
    /// # Returns
    ///
    /// The storage server's response on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`call_with_retry`]'s errors, and [`send_once_with_retry`]'s if `start`, mapped by their
    ///   gRPC status code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::register_job`]'s errors, mapped by their gRPC status code
    ///   into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`TaskGraph::to_zstd_compressed_json`]'s errors, as [`ClientError::Serialization`].
    /// * [`TaskGraphInput::to_zstd_compressed_bytes`]'s errors, as [`ClientError::Serialization`].
    async fn register_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
        start: bool,
    ) -> Result<storage::RegisterJobResponse, ClientError> {
        let compressed_serialized_task_graph = task_graph
            .to_zstd_compressed_json()
            .map_err(|error| ClientError::Serialization(error.to_string()))?;
        let compressed_serialized_task_graph_input = task_graph_input
            .to_zstd_compressed_bytes()
            .map_err(|error| ClientError::Serialization(error.to_string()))?;
        let pool = self.connection_pool.clone();
        let register = move || {
            let mut client = pool.get_client();
            let request = storage::RegisterJobRequest {
                resource_group_id: resource_group_id.get(),
                compressed_serialized_task_graph: compressed_serialized_task_graph.clone(),
                compressed_serialized_task_graph_input: compressed_serialized_task_graph_input
                    .clone(),
                start,
            };
            async move { client.register_job(request).await }
        };
        let result = if start {
            send_once_with_retry(self.retry_config, register).await
        } else {
            call_with_retry(self.retry_config, register).await
        };
        result
            .map(Response::into_inner)
            .map_err(|status| match status.code() {
                Code::OutOfRange if !is_client_failure(&status) => {
                    ClientError::InvalidArgument(status.message().to_owned())
                }
                _ => job_status_to_error(&status),
            })
    }

    /// Makes a call that changes the state of a job, until the storage server has answered it.
    ///
    /// # Type Parameters
    ///
    /// * `FutureType` - The `Send` future returned by `call`.
    ///
    /// # Returns
    ///
    /// On success, the job's [`JobState`] after the call. If the storage server refuses the call
    /// because of the job's state, but an earlier try may have arrived, this is the job's current
    /// state, if it shows by `has_worked` that the job's state was changed.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`job_state_response_to_result`]'s errors.
    /// * [`Self::get_job_state`]'s errors.
    /// * [`read_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    async fn change_job_state<
        FutureType: Future<Output = Result<Response<storage::JobStateResponse>, Status>> + Send,
    >(
        &self,
        job_id: JobId,
        call: impl Fn(JobOrchestrationServiceClient<Channel>, storage::JobIdRequest) -> FutureType
        + Send,
        has_worked: impl Fn(JobState) -> bool + Send,
    ) -> Result<JobState, ClientError> {
        let may_have_arrived = &AtomicBool::new(false);
        let pool = self.connection_pool.clone();
        let result = read_with_retry(self.retry_config, move || {
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            let response = call(pool.get_client(), request);
            async move {
                response.await.inspect_err(|status| {
                    if status.code() != Code::FailedPrecondition && !was_never_sent(status) {
                        may_have_arrived.store(true, Ordering::Relaxed);
                    }
                })
            }
        })
        .await;
        match result {
            Ok(response) => job_state_response_to_result(response.into_inner()),
            Err(status)
                if status.code() == Code::FailedPrecondition
                    && may_have_arrived.load(Ordering::Relaxed) =>
            {
                let state = self.get_job_state(job_id).await?;
                if has_worked(state) {
                    Ok(state)
                } else {
                    Err(job_status_to_error(&status))
                }
            }
            Err(status) => Err(job_status_to_error(&status)),
        }
    }

    async fn poll_job(
        &self,
        job_id: JobId,
        deadline: Option<Instant>,
    ) -> Result<JobProgress, ClientError> {
        const POLL_INTERVAL: Duration = Duration::from_millis(10);

        loop {
            let state = self.get_job_state(job_id).await?;
            let rest = time_until(deadline);
            if state.is_terminal() || rest.is_zero() {
                return Ok(JobProgress {
                    state,
                    outputs: match state {
                        JobState::Succeeded => Some(self.get_job_outputs(job_id).await?),
                        _ => None,
                    },
                    error: match state {
                        JobState::Failed => Some(self.get_job_error(job_id).await?),
                        _ => None,
                    },
                });
            }
            tokio::time::sleep(rest.min(POLL_INTERVAL)).await;
        }
    }
}

/// Converts a [`storage::JobStateResponse`] into a [`JobState`].
///
/// # Returns
///
/// The [`JobState`] carried by `response` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`JobState::try_from`]'s errors, mapped into [`ClientError::UnspecifiedJobState`] if the
///   server reports an unspecified job state, and into [`ClientError::Transport`] for any other
///   conversion error.
/// * [`storage::JobState::try_from`]'s errors, as [`ClientError::Transport`], if `response` carries
///   an unrecognized job state.
fn job_state_response_to_result(
    response: storage::JobStateResponse,
) -> Result<JobState, ClientError> {
    let proto_state = storage::JobState::try_from(response.state)
        .map_err(|error| ClientError::Transport(error.to_string()))?;
    JobState::try_from(proto_state).map_err(|error| match error {
        ProtoError::JobStateUnspecified => ClientError::UnspecifiedJobState,
        other => ClientError::Transport(other.to_string()),
    })
}

/// Converts a [`storage::WaitJobResponse`] into a [`JobProgress`].
///
/// # Returns
///
/// The [`JobProgress`] carried by `response` on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`ClientError::Deserialization`] if the job has succeeded, but `response` has no outputs.
///
/// ## Forwarded from calls
///
/// * [`job_state_response_to_result`]'s errors.
/// * [`SerializedTaskOutputs::deserialize_from_raw`]'s errors, as [`ClientError::Deserialization`].
fn wait_job_response_to_result(
    response: storage::WaitJobResponse,
) -> Result<JobProgress, ClientError> {
    let state = job_state_response_to_result(storage::JobStateResponse {
        state: response.state,
    })?;
    let outputs = response
        .serialized_outputs
        .map(|serialized_outputs| SerializedTaskOutputs::deserialize_from_raw(&serialized_outputs))
        .transpose()
        .map_err(|error| ClientError::Deserialization(error.to_string()))?;
    if state == JobState::Succeeded && outputs.is_none() {
        return Err(ClientError::Deserialization(
            "the job has succeeded, but its outputs are missing".to_owned(),
        ));
    }
    Ok(JobProgress {
        state,
        outputs,
        error: response.error_message,
    })
}

/// # Returns
///
/// The time that is left until `deadline`, or [`Duration::MAX`] without one.
fn time_until(deadline: Option<Instant>) -> Duration {
    deadline.map_or(Duration::MAX, |deadline| -> Duration {
        deadline.saturating_duration_since(Instant::now())
    })
}

/// Converts a [`storage::JobAggregatorValuesResponse`] into the [`AggregatorValue`]s it carries.
///
/// # Returns
///
/// The values carried by `response`, in order, with the IDs of their aggregators, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`ClientError::Deserialization`] if the ID of an aggregator doesn't fit in [`AggregatorId`].
///
/// ## Forwarded from calls
///
/// * [`AggregatorValue::try_from`]'s errors, as [`ClientError::Deserialization`].
fn job_aggregator_values_response_to_result(
    response: storage::JobAggregatorValuesResponse,
) -> Result<Vec<(AggregatorId, AggregatorValue)>, ClientError> {
    let first_id = response.first_aggregator_id;
    (0..)
        .zip(response.values)
        .map(|(offset, value)| {
            let raw_id = first_id.checked_add(offset).ok_or_else(|| {
                ClientError::Deserialization(format!(
                    "no aggregator ID is {offset} above the first ID {first_id}"
                ))
            })?;
            let value = AggregatorValue::try_from(value)
                .map_err(|error| ClientError::Deserialization(error.to_string()))?;
            Ok((AggregatorId::new(raw_id), value))
        })
        .collect()
}

/// Maps a job-orchestration gRPC [`Status`] to a [`ClientError`].
///
/// # Returns
///
/// The [`ClientError`] for `status`'s code:
///
/// * [`ClientError::JobNotFound`] for `NOT_FOUND`.
/// * [`ClientError::InvalidJobState`] for `FAILED_PRECONDITION`.
/// * [`ClientError::InvalidArgument`] for `INVALID_ARGUMENT`.
/// * [`ClientError::Unauthenticated`] for `UNAUTHENTICATED`.
/// * [`ClientError::Transport`] for `UNAVAILABLE` (an unestablished connection or an unavailable
///   server), and for any code if the failure is on the client's side, such as a dropped
///   connection.
/// * [`ClientError::ResponseTooLarge`] for `OUT_OF_RANGE`, which tonic uses for a message above its
///   limit.
/// * [`ClientError::Server`] for any other code.
fn job_status_to_error(status: &Status) -> ClientError {
    match status.code() {
        _ if is_client_failure(status) => ClientError::Transport(status.message().to_owned()),
        Code::NotFound => ClientError::JobNotFound,
        Code::FailedPrecondition => ClientError::InvalidJobState(status.message().to_owned()),
        Code::InvalidArgument => ClientError::InvalidArgument(status.message().to_owned()),
        Code::Unauthenticated => ClientError::Unauthenticated(status.message().to_owned()),
        Code::Unavailable => ClientError::Transport(status.message().to_owned()),
        Code::OutOfRange => ClientError::ResponseTooLarge(status.message().to_owned()),
        _ => ClientError::Server(status.message().to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::num::NonZeroUsize;
    use std::ops::Bound;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use async_trait::async_trait;
    use spider_core::job::JobProgress;
    use spider_core::job::JobState;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorMapPage;
    use spider_core::task::AggregatorMapQuery;
    use spider_core::task::AggregatorValue;
    use spider_core::task::PairOrder;
    use spider_core::task::TaskGraph;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::io::SerializedTaskOutputs;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_proto_rust::storage;
    use spider_proto_rust::storage::JobIdRequest;
    use spider_proto_rust::storage::JobOrchestrationService;
    use spider_proto_rust::storage::JobOrchestrationServiceServer;
    use spider_proto_rust::unpack::RequestUnpack;
    use spider_utils::grpc::retry::RetryConfig;
    use tokio::net::TcpListener;
    use tonic::Request;
    use tonic::Response;
    use tonic::Status;
    use tonic::transport::Endpoint;
    use tonic::transport::Server;
    use tonic::transport::server::TcpIncoming;

    use super::JobOrchestrationClient;
    use super::job_aggregator_values_response_to_result;
    use crate::error::ClientError;

    /// Serves `pairs`, which are sorted by their keys, as aggregator 3 of job 7.
    #[derive(Clone, Default)]
    struct MapService {
        pairs: Arc<Vec<(Vec<u8>, i64)>>,
        num_requests: Arc<AtomicUsize>,
        is_stuck: bool,

        /// What the next requests for the state of the job get, or for its progress if
        /// `is_waiting_supported`.
        states: Arc<Mutex<VecDeque<storage::JobState>>>,
        is_waiting_supported: bool,

        /// How many jobs were registered with a wish to start them, and how many were started by a
        /// call of their own.
        num_start_wishes: Arc<AtomicUsize>,
        num_starts: Arc<AtomicUsize>,
        is_starting_supported: bool,
    }

    impl MapService {
        fn next_state(&self, job_id: u64) -> Result<i32, Status> {
            self.num_requests.fetch_add(1, Ordering::Relaxed);
            if job_id != 7 {
                return Err(Status::not_found("no such job"));
            }
            let mut states = self.states.lock().expect("the states should be readable");
            Ok(states.pop_front().expect("a state should be left").into())
        }

        async fn connect(self) -> anyhow::Result<JobOrchestrationClient> {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr()?))?;
            tokio::spawn(
                Server::builder()
                    .add_service(JobOrchestrationServiceServer::new(self))
                    .serve_with_incoming(TcpIncoming::from(listener)),
            );
            let retry_config = RetryConfig {
                max_retries: 0,
                ..RetryConfig::default()
            };
            Ok(JobOrchestrationClient::connect(endpoint, NonZeroUsize::MIN, retry_config).await?)
        }
    }

    #[async_trait]
    impl JobOrchestrationService for MapService {
        async fn register_job(
            &self,
            request: Request<storage::RegisterJobRequest>,
        ) -> Result<Response<storage::RegisterJobResponse>, Status> {
            let start = request.into_inner().start;
            self.num_start_wishes
                .fetch_add(usize::from(start), Ordering::Relaxed);
            Ok(Response::new(storage::RegisterJobResponse {
                job_id: 7,
                is_started: start && self.is_starting_supported,
            }))
        }

        async fn start_job(
            &self,
            request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobStateResponse>, Status> {
            assert_eq!(request.into_inner().job_id, 7);
            self.num_starts.fetch_add(1, Ordering::Relaxed);
            Ok(Response::new(storage::JobStateResponse {
                state: storage::JobState::Running.into(),
            }))
        }

        async fn cancel_job(
            &self,
            _request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobStateResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_job_state(
            &self,
            request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobStateResponse>, Status> {
            Ok(Response::new(storage::JobStateResponse {
                state: self.next_state(request.into_inner().job_id)?,
            }))
        }

        async fn get_job_outputs(
            &self,
            request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobOutputsResponse>, Status> {
            assert_eq!(request.into_inner().job_id, 7);
            Ok(Response::new(storage::JobOutputsResponse {
                serialized_outputs: serialized_outputs(),
            }))
        }

        async fn get_job_aggregator_values(
            &self,
            _request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobAggregatorValuesResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_job_aggregator_map(
            &self,
            request: Request<storage::JobAggregatorMapRequest>,
        ) -> Result<Response<storage::JobAggregatorMapResponse>, Status> {
            self.num_requests.fetch_add(1, Ordering::Relaxed);
            let (job_id, aggregator, query) = request.into_inner().unpack()?;
            if (job_id, aggregator) != (JobId::from(7), AggregatorId::new(3)) {
                return Err(Status::not_found("no such job"));
            }
            let mut pairs = self.pairs.as_ref().clone();
            if query.order == PairOrder::ValueDescending {
                pairs.sort_by_key(|(_, value)| std::cmp::Reverse(*value));
            }
            let start = match &query.after_key {
                Some(after_key) if !self.is_stuck => Bound::Excluded(after_key.clone()),
                _ => Bound::Unbounded,
            };
            let selected = pairs.into_iter().filter(|(key, _)| match &start {
                Bound::Excluded(after_key) => key > after_key,
                _ => true,
            });
            let num_keys = query.with_num_keys.then_some(self.pairs.len() as u64);
            Ok(Response::new(
                AggregatorMapPage::collect(&query, selected, num_keys).into(),
            ))
        }

        async fn get_job_error(
            &self,
            request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobErrorResponse>, Status> {
            assert_eq!(request.into_inner().job_id, 7);
            Ok(Response::new(storage::JobErrorResponse {
                error_message: "an error".to_owned(),
            }))
        }

        async fn get_child_job_ids(
            &self,
            _request: Request<JobIdRequest>,
        ) -> Result<Response<storage::JobIdsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn wait_job(
            &self,
            request: Request<storage::WaitJobRequest>,
        ) -> Result<Response<storage::WaitJobResponse>, Status> {
            if !self.is_waiting_supported {
                return Err(Status::unimplemented("too old"));
            }
            let request = request.into_inner();
            assert!(request.wait_ms > 0);
            let state = self.next_state(request.job_id)?;
            Ok(Response::new(storage::WaitJobResponse {
                state,
                serialized_outputs: (state == storage::JobState::Succeeded as i32)
                    .then(serialized_outputs),
                error_message: (state == storage::JobState::Failed as i32)
                    .then(|| "an error".to_owned()),
            }))
        }
    }

    fn create_pairs(num_pairs: u32, key_size: usize) -> Vec<(Vec<u8>, i64)> {
        (0..num_pairs)
            .map(|index| {
                let mut key = index.to_be_bytes().to_vec();
                key.resize(key_size, 0xab);
                (key, i64::from(index % 10) - 5)
            })
            .collect()
    }

    #[tokio::test]
    async fn a_map_is_read_page_by_page() -> anyhow::Result<()> {
        // The last map has 10 MB, which no single message can carry.
        for (num_pairs, key_size, expected_num_requests) in
            [(0, 4, 1), (3, 4, 1), (200_000, 4, 4), (10_000, 1000, 5)]
        {
            let service = MapService {
                pairs: Arc::new(create_pairs(num_pairs, key_size)),
                ..MapService::default()
            };
            let client = service.clone().connect().await?;
            let pairs = client
                .get_job_aggregator_map(JobId::from(7), AggregatorId::new(3))
                .await?;
            assert!(
                pairs == *service.pairs,
                "the pairs of the map with {num_pairs} pairs differ"
            );
            assert_eq!(
                service.num_requests.load(Ordering::Relaxed),
                expected_num_requests
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn queries_travel_unchanged() -> anyhow::Result<()> {
        let service = MapService {
            pairs: Arc::new(create_pairs(25, 4)),
            ..MapService::default()
        };
        let client = service.clone().connect().await?;
        let get_page = async |query| {
            client
                .get_job_aggregator_map_page(JobId::from(7), AggregatorId::new(3), query)
                .await
        };
        let by_value = AggregatorMapQuery {
            order: PairOrder::ValueDescending,
            limit: Some(3),
            after_key: None,
            with_num_keys: true,
        };
        let key = |index: u32| index.to_be_bytes().to_vec();
        assert_eq!(
            get_page(by_value.clone()).await?,
            AggregatorMapPage {
                pairs: vec![(key(9), 4), (key(19), 4), (key(8), 3)],
                next_after_key: None,
                num_keys: Some(25),
            }
        );
        let only_count = AggregatorMapQuery {
            limit: Some(0),
            ..by_value.clone()
        };
        assert_eq!(
            get_page(only_count).await?,
            AggregatorMapPage {
                num_keys: Some(25),
                ..AggregatorMapPage::default()
            }
        );
        let by_key = AggregatorMapQuery {
            order: PairOrder::KeyAscending,
            limit: Some(2),
            after_key: Some(key(4)),
            with_num_keys: false,
        };
        assert_eq!(
            get_page(by_key).await?,
            AggregatorMapPage {
                pairs: vec![(key(5), 0), (key(6), 1)],
                next_after_key: Some(key(6)),
                num_keys: None,
            }
        );
        let invalid = AggregatorMapQuery {
            limit: None,
            ..by_value
        };
        assert!(matches!(
            get_page(invalid).await,
            Err(ClientError::InvalidArgument(_))
        ));
        assert!(matches!(
            client
                .get_job_aggregator_map(JobId::from(8), AggregatorId::new(3))
                .await,
            Err(ClientError::JobNotFound)
        ));
        Ok(())
    }

    #[tokio::test]
    async fn pages_that_do_not_get_further_are_an_error() -> anyhow::Result<()> {
        let client = MapService {
            pairs: Arc::new(create_pairs(3000, 1000)),
            is_stuck: true,
            ..MapService::default()
        }
        .connect()
        .await?;
        assert!(matches!(
            client
                .get_job_aggregator_map(JobId::from(7), AggregatorId::new(3))
                .await,
            Err(ClientError::Deserialization(_))
        ));
        Ok(())
    }

    fn serialized_outputs() -> Vec<u8> {
        SerializedTaskOutputs::serialize_with_size_hint(&vec![vec![1, 2], vec![3]])
            .expect("serialization should succeed")
            .to_raw()
    }

    #[tokio::test]
    async fn a_job_is_started_once_by_old_and_new_servers() -> anyhow::Result<()> {
        for (is_starting_supported, expected_num_starts) in [(true, 0), (false, 1)] {
            let service = MapService {
                is_starting_supported,
                ..MapService::default()
            };
            let client = service.clone().connect().await?;
            let (group, graph) = (ResourceGroupId::random(), TaskGraph::new(None, None)?);
            let inputs = TaskGraphInputBuilder::new().build();
            assert_eq!(
                client.submit_and_start_job(group, &graph, &inputs).await?,
                JobId::from(7)
            );
            let counts = || {
                [&service.num_start_wishes, &service.num_starts]
                    .map(|count| count.load(Ordering::Relaxed))
            };
            assert_eq!(counts(), [1, expected_num_starts]);
            client.submit_job(group, &graph, &inputs).await?;
            assert_eq!(counts(), [1, expected_num_starts]);
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_wait_goes_on_until_the_end_also_without_support_of_the_server() -> anyhow::Result<()>
    {
        const LONG: Duration = Duration::from_secs(600);

        for is_waiting_supported in [true, false] {
            for (end, outputs, error) in [
                (JobState::Succeeded, Some(vec![vec![1, 2], vec![3]]), None),
                (JobState::Failed, None, Some("an error".to_owned())),
                (JobState::Cancelled, None, None),
            ] {
                let states = [JobState::Ready, JobState::Running, end];
                let service = MapService {
                    states: Arc::new(Mutex::new(states.map(storage::JobState::from).into())),
                    is_waiting_supported,
                    ..MapService::default()
                };
                let client = service.clone().connect().await?;
                assert_eq!(
                    client.wait_job(JobId::from(7), LONG).await?,
                    JobProgress {
                        state: end,
                        outputs,
                        error
                    }
                );
                assert_eq!(service.num_requests.load(Ordering::Relaxed), states.len());
                assert!(matches!(
                    client.wait_job(JobId::from(8), LONG).await,
                    Err(ClientError::JobNotFound)
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn aggregator_values_are_paired_with_the_ids_of_their_aggregators() {
        let values = [
            (AggregatorId::new(2), AggregatorValue::Int64(3)),
            (AggregatorId::new(3), AggregatorValue::Null),
            (AggregatorId::new(4), AggregatorValue::Float64(0.5)),
        ];
        let response = storage::JobAggregatorValuesResponse {
            first_aggregator_id: 2,
            values: values.map(|(_, value)| value.into()).to_vec(),
        };
        assert_eq!(
            job_aggregator_values_response_to_result(response)
                .expect("known aggregator values should be accepted"),
            values
        );
    }

    #[test]
    fn aggregator_ids_that_overflow_are_a_deserialization_error() {
        let response = |num_values| storage::JobAggregatorValuesResponse {
            first_aggregator_id: u32::MAX,
            values: vec![AggregatorValue::Null.into(); num_values],
        };
        assert_eq!(
            job_aggregator_values_response_to_result(response(1))
                .expect("the largest ID should be accepted"),
            [(AggregatorId::new(u32::MAX), AggregatorValue::Null)]
        );
        let result = job_aggregator_values_response_to_result(response(2));
        assert!(
            matches!(result, Err(ClientError::Deserialization(_))),
            "unexpected result {result:?}"
        );
    }

    #[test]
    fn unset_aggregator_value_is_a_deserialization_error() {
        let response = storage::JobAggregatorValuesResponse {
            first_aggregator_id: 0,
            values: vec![
                AggregatorValue::Int64(3).into(),
                storage::AggregatorValue { value: None },
            ],
        };
        assert!(matches!(
            job_aggregator_values_response_to_result(response),
            Err(ClientError::Deserialization(_))
        ));
    }
}
