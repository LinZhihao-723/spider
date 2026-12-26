//! gRPC client implementation wrapping [`JobOrchestrationServiceClient`].

use std::num::NonZeroUsize;

use spider_core::job::JobState;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorValue;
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
use tonic::Code;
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
    /// # Returns
    ///
    /// The [`JobId`] the storage server assigned to the registered job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::register_job`]'s errors, mapped by their gRPC status code
    ///   into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`TaskGraph::to_zstd_compressed_json`]'s errors, as [`ClientError::Serialization`].
    /// * [`TaskGraphInput::to_zstd_compressed_bytes`]'s errors, as [`ClientError::Serialization`].
    pub async fn submit_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<JobId, ClientError> {
        let compressed_serialized_task_graph = task_graph
            .to_zstd_compressed_json()
            .map_err(|error| ClientError::Serialization(error.to_string()))?;
        let compressed_serialized_task_graph_input = task_graph_input
            .to_zstd_compressed_bytes()
            .map_err(|error| ClientError::Serialization(error.to_string()))?;
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::RegisterJobRequest {
                resource_group_id: resource_group_id.get(),
                compressed_serialized_task_graph: compressed_serialized_task_graph.clone(),
                compressed_serialized_task_graph_input: compressed_serialized_task_graph_input
                    .clone(),
            };
            async move { client.register_job(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        Ok(JobId::from(response.job_id))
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
    /// * [`job_state_response_to_result`]'s errors.
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::start_job`]'s errors, mapped by their gRPC status code
    ///   into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn start_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.start_job(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        job_state_response_to_result(response)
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
    /// * [`job_state_response_to_result`]'s errors.
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::cancel_job`]'s errors, mapped by their gRPC status code
    ///   into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn cancel_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
            let mut client = pool.get_client();
            let request = storage::JobIdRequest {
                job_id: job_id.get(),
            };
            async move { client.cancel_job(request).await }
        })
        .await
        .map_err(|status| job_status_to_error(&status))?
        .into_inner();

        job_state_response_to_result(response)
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
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_state`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_state(&self, job_id: JobId) -> Result<JobState, ClientError> {
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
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
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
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
        let response = call_with_retry(self.retry_config, move || {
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
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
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
        let response = call_with_retry(self.retry_config, move || {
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
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_job_error`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidJobState`],
    ///   [`ClientError::InvalidArgument`], [`ClientError::Unauthenticated`],
    ///   [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_job_error(&self, job_id: JobId) -> Result<String, ClientError> {
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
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
    /// * [`call_with_retry`]'s errors, mapped by their gRPC status code into
    ///   [`ClientError::JobNotFound`], [`ClientError::InvalidArgument`],
    ///   [`ClientError::Unauthenticated`], [`ClientError::Transport`] or [`ClientError::Server`].
    /// * [`JobOrchestrationServiceClient::get_child_job_ids`]'s errors, mapped by their gRPC status
    ///   code into [`ClientError::JobNotFound`], [`ClientError::InvalidArgument`],
    ///   [`ClientError::Unauthenticated`], [`ClientError::Transport`] or [`ClientError::Server`].
    pub async fn get_child_job_ids(&self, job_id: JobId) -> Result<Vec<JobId>, ClientError> {
        let pool = self.connection_pool.clone();
        let response = call_with_retry(self.retry_config, move || {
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
///   server).
/// * [`ClientError::Server`] for any other code, including `UNKNOWN`, which tonic uses for a
///   client-side transport failure such as a dropped connection.
fn job_status_to_error(status: &Status) -> ClientError {
    match status.code() {
        Code::NotFound => ClientError::JobNotFound,
        Code::FailedPrecondition => ClientError::InvalidJobState(status.message().to_owned()),
        Code::InvalidArgument => ClientError::InvalidArgument(status.message().to_owned()),
        Code::Unauthenticated => ClientError::Unauthenticated(status.message().to_owned()),
        Code::Unavailable => ClientError::Transport(status.message().to_owned()),
        _ => ClientError::Server(status.message().to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorValue;
    use spider_proto_rust::storage;

    use super::job_aggregator_values_response_to_result;
    use crate::error::ClientError;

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
