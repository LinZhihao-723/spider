//! [`SpiderClient`] — the top-level handle holding the gRPC connection pools.

use std::num::NonZeroUsize;
use std::time::Duration;

pub use spider_core::job::JobProgress;
use spider_core::job::JobState;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorValue;
use spider_core::task::PairOrder;
use spider_core::task::TaskGraph;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskOutput;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_utils::grpc::retry::RetryConfig;
use tonic::transport::Endpoint;

use crate::error::ClientError;
use crate::grpc::job::JobOrchestrationClient;
use crate::grpc::resource_group::ResourceGroupManagementClient;

/// User-facing client for the Spider storage gRPC services.
#[derive(Debug, Clone)]
pub struct SpiderClient {
    job_orchestration: JobOrchestrationClient,
    resource_group: ResourceGroupManagementClient,
}

impl SpiderClient {
    /// Creates a builder for connecting a [`SpiderClient`] to `endpoint`.
    ///
    /// # Returns
    ///
    /// A [`SpiderClientBuilder`] for `endpoint` with default pool size and retry configuration.
    pub fn builder(endpoint: Endpoint) -> SpiderClientBuilder {
        SpiderClientBuilder {
            endpoint,
            pool_size: DEFAULT_POOL_SIZE,
            retry_config: RetryConfig::default(),
        }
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
    /// ## Returned directly
    ///
    /// * [`ClientError::Serialization`] if the task graph or task graph input cannot be serialized
    ///   or compressed.
    /// * [`ClientError::JobNotFound`] if the storage server reports a missing job.
    /// * [`ClientError::InvalidJobState`] if the storage server rejects the request on a failed
    ///   precondition.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the task graph or task
    ///   graph input.
    /// * [`ClientError::Unauthenticated`] if the resource group is unknown or unauthorized.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn submit_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<JobId, ClientError> {
        self.job_orchestration
            .submit_job(resource_group_id, task_graph, task_graph_input)
            .await
    }

    /// Like [`Self::submit_job`], but also starts the job: the storage server stores it as started,
    /// so it runs even if the server crashes right afterwards. If the server is too old for this,
    /// starts the job with a second call.
    ///
    /// # Returns
    ///
    /// The [`JobId`] the storage server assigned to the started job on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::Serialization`] if the task graph or task graph input cannot be serialized
    ///   or compressed.
    /// * [`ClientError::JobNotFound`] if the storage server reports a missing job.
    /// * [`ClientError::InvalidJobState`] if the storage server rejects the request on a failed
    ///   precondition.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the task graph or task
    ///   graph input.
    /// * [`ClientError::Unauthenticated`] if the resource group is unknown or unauthorized.
    /// * [`ClientError::UnspecifiedJobState`] if the server reports an unspecified job state.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn submit_and_start_job(
        &self,
        resource_group_id: ResourceGroupId,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<JobId, ClientError> {
        self.job_orchestration
            .submit_and_start_job(resource_group_id, task_graph, task_graph_input)
            .await
    }

    /// Starts a registered job.
    ///
    /// # Returns
    ///
    /// The job's [`JobState`] after the start request is accepted on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job is not in a state that allows starting.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid,
    ///   e.g., because the job is a child job.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::UnspecifiedJobState`] if the server reports an unspecified job state.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   the server is unavailable, or the server reports an unrecognized job state.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn start_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        self.job_orchestration.start_job(job_id).await
    }

    /// Cancels a job.
    ///
    /// # Returns
    ///
    /// The job's [`JobState`] after the cancellation request is accepted on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job is not in a state that allows cancellation.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid,
    ///   e.g., because the job is a child job.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::UnspecifiedJobState`] if the server reports an unspecified job state.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   the server is unavailable, or the server reports an unrecognized job state.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn cancel_job(&self, job_id: JobId) -> Result<JobState, ClientError> {
        self.job_orchestration.cancel_job(job_id).await
    }

    /// Gets the current state of a job.
    ///
    /// # Returns
    ///
    /// The job's current [`JobState`] on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the storage server rejects the request on a failed
    ///   precondition.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::UnspecifiedJobState`] if the server reports an unspecified job state.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   the server is unavailable, or the server reports an unrecognized job state.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_state(&self, job_id: JobId) -> Result<JobState, ClientError> {
        self.job_orchestration.get_job_state(job_id).await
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
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job has not yet succeeded.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid,
    ///   e.g., because the job is a child job.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Deserialization`] if the serialized outputs buffer:
    ///   * is empty (a buffer that encodes zero outputs isn't an error and returns an empty
    ///     vector);
    ///   * has an unknown serialize option; or
    ///   * has a payload that can't be decompressed or unframed.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_outputs(&self, job_id: JobId) -> Result<Vec<TaskOutput>, ClientError> {
        self.job_orchestration.get_job_outputs(job_id).await
    }

    /// Gets the final values of the aggregators that a job defines, for a root or a child job. The
    /// values of its ancestors' aggregators are left out. They are read from the jobs that define
    /// them.
    ///
    /// # Returns
    ///
    /// The ID and the final value of each aggregator that the job defines, in ascending order of
    /// the IDs, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job has not yet succeeded.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Deserialization`] if the server returned a kind of value that this client
    ///   doesn't know.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_aggregator_values(
        &self,
        job_id: JobId,
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, ClientError> {
        self.job_orchestration
            .get_job_aggregator_values(job_id)
            .await
    }

    /// Gets pairs of an aggregator that a job defines and that adds up maps, for a root or a child
    /// job.
    ///
    /// # Returns
    ///
    /// The page that answers `query` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job has not yet succeeded, or if what it leaves
    ///   behind for the aggregator can't answer `query`.
    /// * [`ClientError::InvalidArgument`] if `query` is invalid or the storage server rejects the
    ///   request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_aggregator_map_page(
        &self,
        job_id: JobId,
        aggregator: AggregatorId,
        query: AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, ClientError> {
        self.job_orchestration
            .get_job_aggregator_map_page(job_id, aggregator, query)
            .await
    }

    /// Gets all pairs of an aggregator that a job defines and that adds up maps, with as many
    /// requests as needed.
    ///
    /// # Returns
    ///
    /// The pairs, in ascending order of their keys, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job has not yet succeeded, or if it does not leave
    ///   behind all pairs of the aggregator.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Deserialization`] if a response doesn't get further than the one before it.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_aggregator_map(
        &self,
        job_id: JobId,
        aggregator: AggregatorId,
    ) -> Result<Vec<(Vec<u8>, i64)>, ClientError> {
        self.job_orchestration
            .get_job_aggregator_map(job_id, aggregator)
            .await
    }

    /// Gets a job's error message.
    ///
    /// # Returns
    ///
    /// The job's error message on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidJobState`] if the job has not yet failed.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_job_error(&self, job_id: JobId) -> Result<String, ClientError> {
        self.job_orchestration.get_job_error(job_id).await
    }

    /// Waits until a root job has ended, but at most for `wait`, unless the storage server is
    /// unavailable.
    ///
    /// # Returns
    ///
    /// The job's state, with its outputs if it has succeeded, or its error message if it has
    /// failed, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid,
    ///   e.g., because the job is a child job.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Deserialization`] if the job has succeeded, but its outputs are missing or
    ///   can't be deserialized (see [`Self::get_job_outputs`]).
    /// * [`ClientError::UnspecifiedJobState`] if the server reports an unspecified job state.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   the server is unavailable, or the server reports an unrecognized job state.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn wait_job(
        &self,
        job_id: JobId,
        wait: Duration,
    ) -> Result<JobProgress, ClientError> {
        self.job_orchestration.wait_job(job_id, wait).await
    }

    /// Gets the IDs of a job's direct children, for a root or a child job in any state.
    ///
    /// # Returns
    ///
    /// The IDs of the children created so far, in ascending order, on success. They are complete
    /// once the job has succeeded.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::JobNotFound`] if no job with `job_id` exists.
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the storage server rejects the request as
    ///   unauthenticated.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn get_child_job_ids(&self, job_id: JobId) -> Result<Vec<JobId>, ClientError> {
        self.job_orchestration.get_child_job_ids(job_id).await
    }

    /// Registers an external resource group and returns its server-assigned id.
    ///
    /// # Returns
    ///
    /// The [`ResourceGroupId`] the storage server assigned to the registered resource group on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the resource group is unknown or the password is
    ///   invalid.
    /// * [`ClientError::ResourceGroupAlreadyExists`] if a resource group with the given external
    ///   resource group ID already exists.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn add_resource_group(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, ClientError> {
        self.resource_group.add_resource_group(credentials).await
    }

    /// Registers an external resource group, or verifies the existing registration if one already
    /// exists.
    ///
    /// # Returns
    ///
    /// The [`ResourceGroupId`] the storage server assigned to the resource group on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the existing resource group's password is invalid.
    /// * [`ClientError::ResourceGroupAlreadyExists`] if the storage server reports that the
    ///   resource group already exists.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn add_or_verify_resource_group(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, ClientError> {
        self.resource_group
            .add_or_verify_resource_group(credentials)
            .await
    }

    /// Verifies a resource group's password.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ClientError::InvalidArgument`] if the storage server rejects the request as invalid.
    /// * [`ClientError::Unauthenticated`] if the resource group is unknown or the password is
    ///   invalid.
    /// * [`ClientError::ResourceGroupAlreadyExists`] if the storage server reports that the
    ///   resource group already exists.
    /// * [`ClientError::Transport`] if the connection to the storage server can't be established,
    ///   or the server is unavailable.
    /// * [`ClientError::Server`] for any other error status, including a client-side transport
    ///   failure (such as a dropped connection) that tonic reports as `UNKNOWN`.
    // yscope-linter: allow-item(DOC002): callers can't see the crate-private gRPC client
    pub async fn verify_resource_group(
        &self,
        resource_group_id: ResourceGroupId,
        password: Vec<u8>,
    ) -> Result<(), ClientError> {
        self.resource_group
            .verify_resource_group(resource_group_id, password)
            .await
    }
}

/// Builder for configuring and connecting a [`SpiderClient`].
pub struct SpiderClientBuilder {
    endpoint: Endpoint,
    pool_size: NonZeroUsize,
    retry_config: RetryConfig,
}

impl SpiderClientBuilder {
    /// Sets the size of each gRPC connection pool.
    ///
    /// # Returns
    ///
    /// The builder with `pool_size` set.
    #[must_use]
    pub const fn pool_size(mut self, pool_size: NonZeroUsize) -> Self {
        self.pool_size = pool_size;
        self
    }

    /// Sets the number of retries allowed after the initial attempt.
    ///
    /// # Returns
    ///
    /// The builder with `max_retries` set.
    #[must_use]
    pub const fn max_retries(mut self, max_retries: usize) -> Self {
        self.retry_config.max_retries = max_retries;
        self
    }

    /// Sets the upper bound on the exponential backoff between attempts.
    ///
    /// # Returns
    ///
    /// The builder with `max_backoff` set.
    #[must_use]
    pub const fn max_backoff(mut self, max_backoff: Duration) -> Self {
        self.retry_config.max_backoff = max_backoff;
        self
    }

    /// Connects pools of the configured size to the storage gRPC endpoint.
    ///
    /// # Returns
    ///
    /// A new [`SpiderClient`] connected to the configured endpoint on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobOrchestrationClient::connect`]'s errors, which are [`ClientError::Transport`] if
    ///   tonic cannot create or connect to the endpoint.
    /// * [`ResourceGroupManagementClient::connect`]'s errors, which are [`ClientError::Transport`]
    ///   if tonic cannot create or connect to the endpoint.
    pub async fn connect(self) -> Result<SpiderClient, ClientError> {
        let (job_orchestration, resource_group) = tokio::try_join!(
            JobOrchestrationClient::connect(
                self.endpoint.clone(),
                self.pool_size,
                self.retry_config
            ),
            ResourceGroupManagementClient::connect(
                self.endpoint,
                self.pool_size,
                self.retry_config
            ),
        )?;

        Ok(SpiderClient {
            job_orchestration,
            resource_group,
        })
    }
}

const DEFAULT_POOL_SIZE: NonZeroUsize = NonZeroUsize::new(8).unwrap();

/// Compile-time assertion that the public client handles are `Send + Sync`.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SpiderClient>();
    assert_send_sync::<SpiderClientBuilder>();
};

/// Compile-time assertion that every public [`SpiderClient`] async method returns a `Send` future.
///
/// This function is never called; it exists only to type-check the `Send` bound on each returned
/// future. The arguments are taken as parameters (never constructed) so no real values are needed.
#[expect(dead_code, reason = "compile-time-only `Send` assertion; never called")]
fn assert_client_futures_send(
    client: &SpiderClient,
    resource_group_id: ResourceGroupId,
    job_id: JobId,
    aggregator: AggregatorId,
    task_graph: &TaskGraph,
    task_graph_input: &TaskGraphInput,
    credentials: ExternalResourceGroupCredentials,
) {
    const fn assert_send<FutureType: Send>(_: &FutureType) {}
    assert_send(&client.submit_job(resource_group_id, task_graph, task_graph_input));
    assert_send(&client.submit_and_start_job(resource_group_id, task_graph, task_graph_input));
    assert_send(&client.start_job(job_id));
    assert_send(&client.cancel_job(job_id));
    assert_send(&client.get_job_state(job_id));
    assert_send(&client.get_job_outputs(job_id));
    assert_send(&client.get_job_aggregator_values(job_id));
    assert_send(&client.get_job_aggregator_map_page(
        job_id,
        aggregator,
        AggregatorMapQuery {
            order: PairOrder::KeyAscending,
            limit: None,
            after_key: None,
            with_num_keys: false,
        },
    ));
    assert_send(&client.get_job_aggregator_map(job_id, aggregator));
    assert_send(&client.get_child_job_ids(job_id));
    assert_send(&client.get_job_error(job_id));
    assert_send(&client.wait_job(job_id, Duration::ZERO));
    assert_send(&client.add_resource_group(credentials.clone()));
    assert_send(&client.add_or_verify_resource_group(credentials));
    assert_send(&client.verify_resource_group(resource_group_id, Vec::new()));
}
