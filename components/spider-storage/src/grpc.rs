//! gRPC service adapters for the storage service.

use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use spider_core::job::JobProgress;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_proto_rust::common;
use spider_proto_rust::storage::ExecutionManagerLivenessService;
use spider_proto_rust::storage::InboundQueueService;
use spider_proto_rust::storage::JobOrchestrationService;
use spider_proto_rust::storage::ResourceGroupManagementService;
use spider_proto_rust::storage::SchedulerRegistration;
use spider_proto_rust::storage::SchedulerRegistrationService;
use spider_proto_rust::storage::SessionManagementService;
use spider_proto_rust::storage::TaskInstanceManagementService;
use spider_proto_rust::storage::{self};
use spider_proto_rust::unpack::PollInboundRequestPayload;
use spider_proto_rust::unpack::RequestUnpack;
use spider_proto_rust::unpack::SubmitJobRequestPayload;
use spider_utils::shutdown::ShutdownHandle;
use tonic::Request;
use tonic::Response;
use tonic::Status;
use tonic::Streaming;
use tonic::codegen::BoxStream;
use tonic::transport::Server;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::db::DbError;
use crate::db::DbStorage;
use crate::inbound_queue::InboundQueueEntry;
use crate::inbound_queue::InboundQueueSender;
use crate::state::HeldTaskRequest;
use crate::state::ServiceState;
use crate::state::StorageServerError;
use crate::state::SubmittedJob;
use crate::task_instance_pool::TaskInstancePoolConnector;

fn make_execution_context(execution_context: ExecutionContext) -> storage::ExecutionContext {
    storage::ExecutionContext {
        task_instance_id: execution_context.task_instance_id,
        tdl_context: Some(storage::TdlContext {
            package: execution_context.tdl_context.package,
            task_func: execution_context.tdl_context.task_func,
        }),
        timeout_policy: Some(storage::TimeoutPolicy {
            soft_timeout_ms: execution_context.timeout_policy.soft_timeout_ms,
            hard_timeout_ms: execution_context.timeout_policy.hard_timeout_ms,
        }),
        serialized_task_io: execution_context.serialized_task_io,
        num_aggregators: execution_context.num_aggregators,
    }
}

/// # Returns
///
/// A gRPC server without services, which keeps a connection with up to `max_pending_reset_streams`
/// calls that were given up before the server looked at them.
pub fn create_server(max_pending_reset_streams: usize) -> Server {
    Server::builder().http2_max_pending_accept_reset_streams(Some(max_pending_reset_streams))
}

/// gRPC adapter over a storage [`ServiceState`].
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The inbound queue sender type.
/// * `DbConnectorType` - The database connector type.
/// * `TaskInstancePoolConnectorType` - The task instance pool connector type.
#[derive(Clone)]
pub struct GrpcServiceState<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> {
    inner: ServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>,
    shutdown_handle: ShutdownHandle,
}

impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A new [`GrpcServiceState`] wrapping [`ServiceState`].
    #[must_use]
    pub const fn new(
        inner: ServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>,
        shutdown_handle: ShutdownHandle,
    ) -> Self {
        Self {
            inner,
            shutdown_handle,
        }
    }

    /// Error handler for job orchestration service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `INTERNAL` for:
    ///   * A fatal error (the service will restart): a cache-internal error, a corrupted database,
    ///     or a storage session fenced off by a newer one.
    ///   * Any other (database or otherwise unexpected) error.
    /// * `UNAUTHENTICATED` for an unknown or unauthorized resource group.
    /// * `NOT_FOUND` for a missing job.
    /// * `FAILED_PRECONDITION` for operations on an invalid job state, or for a request issued
    ///   against a stale cache state.
    /// * `INVALID_ARGUMENT` for a malformed task graph, inputs, or request.
    pub fn job_orchestration_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "JobOrchestration";
        match error {
            error @ StorageServerError::Db(
                DbError::ResourceGroupNotFound(_) | DbError::InvalidPassword(_),
            ) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid resource group."
                );
                Status::unauthenticated("invalid resource group")
            }

            error @ StorageServerError::Db(DbError::JobNotFound(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Job not found."
                );
                Status::not_found("job not found")
            }

            error @ StorageServerError::Db(DbError::UnexpectedJobState { .. }) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid job state."
                );
                Status::failed_precondition(error.to_string())
            }

            error @ StorageServerError::Db(
                DbError::AggregatorMapNotFinal { .. }
                | DbError::AggregatorMapOverflow { .. }
                | DbError::AggregatorMapUnanswerable { .. },
            ) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "The aggregator map can't be read."
                );
                Status::failed_precondition(error.to_string())
            }

            StorageServerError::Cache(CacheError::StaleState(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "The request was issued against a stale cache state."
                );
                Status::failed_precondition(error.to_string())
            }

            StorageServerError::JobNotFound(_) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Job not found."
                );
                Status::not_found("job not found")
            }

            error @ (StorageServerError::Tdl(_) | StorageServerError::BadRequest(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid argument."
                );
                Status::invalid_argument(error.to_string())
            }

            _ => self.default_error_handler(SERVICE_NAME, tag, &error, false),
        }
    }

    /// Error handler for task instance management service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `INTERNAL` for:
    ///   * A fatal cache-internal error (the service will restart).
    ///   * Any other unexpected error (the service will restart).
    /// * `NOT_FOUND` for a request issued from a stale session.
    /// * `FAILED_PRECONDITION` for a request issued against a stale cache state.
    /// * `INVALID_ARGUMENT` for malformed inputs or a malformed request.
    pub fn task_instance_management_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "TaskInstanceManagement";
        match error {
            StorageServerError::StaleSession(storage_session) => {
                tracing::warn!(
                    storage_session,
                    service = SERVICE_NAME,
                    tag,
                    "The request was issued from a stale session."
                );
                Status::not_found(format!(
                    "stale session; current storage session is {storage_session}"
                ))
            }

            StorageServerError::Cache(CacheError::Busy) => {
                tracing::debug!(
                    service = SERVICE_NAME,
                    tag,
                    "There is no memory for the report at the moment."
                );
                Status::resource_exhausted(error.to_string())
            }

            StorageServerError::Cache(CacheError::StaleState(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "The request was issued from a stale cache state."
                );
                Status::failed_precondition(format!("cache stale: {error}"))
            }

            StorageServerError::JobNotFound(job_id) => {
                tracing::warn!(
                    job_id = job_id.get(),
                    service = SERVICE_NAME,
                    tag,
                    "The request attempts to access a job that does not exist in the cache."
                );
                // The absence of the job is considered a stale cache state.
                Status::failed_precondition(format!("cache stale: {error}"))
            }

            error @ (StorageServerError::Tdl(_) | StorageServerError::BadRequest(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid argument."
                );
                Status::invalid_argument(error.to_string())
            }

            _ => self.default_error_handler(SERVICE_NAME, tag, &error, true),
        }
    }

    /// Error handler for inbound queue service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `FAILED_PRECONDITION` if the polling scheduler has been replaced by a newer one.
    /// * `ABORTED` if the poll has been superseded by a newer one of the same scheduler.
    /// * `INTERNAL` for any other failure, which should never happen under the service's
    ///   assumption.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    pub fn inbound_queue_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "InboundQueue";
        match error {
            error @ StorageServerError::SchedulerReplaced { .. } => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Rejected a poll of a replaced scheduler."
                );
                Status::failed_precondition(error.to_string())
            }
            error @ StorageServerError::InboundPollSuperseded => {
                tracing::debug!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Ended a superseded poll."
                );
                Status::aborted(error.to_string())
            }
            error => self.default_error_handler(SERVICE_NAME, tag, &error, false),
        }
    }

    /// Error handler for resource group management service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `UNAUTHENTICATED` for an unknown or unauthorized resource group.
    /// * `ALREADY_EXISTS` for a duplicate external resource group ID.
    /// * `INTERNAL` for:
    ///   * A fatal error (the service will restart): a cache-internal error, a corrupted database,
    ///     or a storage session fenced off by a newer one.
    ///   * Any other unexpected failure.
    pub fn resource_group_management_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "ResourceGroupManagement";
        match error {
            error @ StorageServerError::Db(
                DbError::ResourceGroupNotFound(_) | DbError::InvalidPassword(_),
            ) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid resource group."
                );
                Status::unauthenticated("invalid resource group")
            }

            error @ StorageServerError::Db(DbError::ResourceGroupAlreadyExists(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Resource group already exists."
                );
                Status::already_exists(error.to_string())
            }

            error => self.default_error_handler(SERVICE_NAME, tag, &error, false),
        }
    }

    /// Error handler for execution manager liveness service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `UNAUTHENTICATED` for an unknown resource group or an invalid password.
    /// * `FAILED_PRECONDITION` when the execution manager has already been reaped.
    /// * `INVALID_ARGUMENT` for an illegal execution manager ID.
    /// * `INTERNAL` for:
    ///   * A fatal error (the service will restart): a cache-internal error, a corrupted database,
    ///     or a storage session fenced off by a newer one.
    ///   * Any other unexpected failure.
    pub fn execution_manager_liveness_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "ExecutionManagerLiveness";
        match error {
            error @ StorageServerError::Db(
                DbError::ExternalResourceGroupNotFound(_) | DbError::InvalidPassword(_),
            ) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Invalid resource group."
                );
                Status::unauthenticated("invalid resource group")
            }

            error @ StorageServerError::Db(DbError::ExecutionManagerAlreadyDead(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Execution manager already marked dead."
                );
                Status::failed_precondition(error.to_string())
            }

            error @ StorageServerError::Db(DbError::IllegalExecutionManagerId(_)) => {
                tracing::warn!(
                    error = % error,
                    service = SERVICE_NAME,
                    tag,
                    "Illegal execution manager ID."
                );
                Status::invalid_argument(error.to_string())
            }

            error => self.default_error_handler(SERVICE_NAME, tag, &error, false),
        }
    }

    /// Error handler for scheduler registration service errors.
    ///
    /// This function maps the given [`StorageServerError`] to a [`Status`] that can be sent to the
    /// client. The errors are logged for observability.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `INTERNAL` for any failure happened on the server side.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    fn scheduler_registration_service_error_handler(
        &self,
        error: StorageServerError,
        tag: &'static str,
    ) -> Status {
        const SERVICE_NAME: &str = "SchedulerRegistration";
        self.default_error_handler(SERVICE_NAME, tag, &error, false)
    }

    /// Handles generic storage server errors.
    ///
    /// This handler maps [`StorageServerError::Stopping`] to an `UNAVAILABLE` [`Status`], and every
    /// other [`StorageServerError`] to an `INTERNAL` [`Status`] with a generic error message.
    /// Errors are treated as fatal, and the storage service is shut down fatally in any of the
    /// following cases:
    ///
    /// * The error is [`CacheError::Internal`].
    /// * The error is [`DbError::CorruptedDbState`].
    /// * The error is [`DbError::Fenced`].
    /// * `strict_mode` is enabled and the error is not [`StorageServerError::Stopping`].
    ///
    /// Non-fatal errors are logged as warnings. Fatal errors are logged as errors before the
    /// shutdown.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the service is shutting down.
    /// * `INTERNAL` with a generic storage service error message, otherwise.
    #[must_use]
    fn default_error_handler(
        &self,
        service: &'static str,
        tag: &'static str,
        error: &StorageServerError,
        strict_mode: bool,
    ) -> Status {
        match error {
            StorageServerError::Stopping(e) => {
                tracing::warn!(
                    error = % e,
                    service,
                    tag,
                    "The service is shutting down."
                );
                return Status::unavailable("storage service is shutting down");
            }

            StorageServerError::Cache(CacheError::Internal(e)) => {
                tracing::error!(
                    error = % e,
                    service,
                    tag,
                    "Internal error in the cache layer. Cancelling service."
                );
                self.shutdown_handle.shut_down_fatally();
            }

            StorageServerError::Db(DbError::CorruptedDbState(e)) => {
                tracing::error!(
                    error = % e,
                    service,
                    tag,
                    "Internal error in the database layer. Cancelling service."
                );
                self.shutdown_handle.shut_down_fatally();
            }

            StorageServerError::Db(e @ DbError::Fenced { .. }) => {
                tracing::error!(
                    error = % e,
                    service,
                    tag,
                    "The storage session is fenced off by a newer session. Cancelling service."
                );
                self.shutdown_handle.shut_down_fatally();
            }

            e => {
                if strict_mode {
                    tracing::error!(
                        error = % e,
                        service,
                        tag,
                        "Unexpected internal error. Cancelling service."
                    );
                    self.shutdown_handle.shut_down_fatally();
                } else {
                    tracing::warn!(
                        error = % e,
                        service,
                        tag,
                        "Unexpected internal error."
                    );
                }
            }
        }

        Status::internal("storage service internal error")
    }

    /// Serializes the outputs of a job for the client. `tag` names the call for the error handler.
    ///
    /// # Returns
    ///
    /// The serialized outputs on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SerializedTaskOutputs::serialize_with_size_hint`]'s errors, as the [`Status`] of
    ///   [`Self::job_orchestration_service_error_handler`].
    fn serialize_job_outputs(
        &self,
        outputs: &Vec<TaskOutput>,
        tag: &'static str,
    ) -> Result<Vec<u8>, Status> {
        SerializedTaskOutputs::serialize_with_size_hint(outputs)
            .map(|serialized_outputs| serialized_outputs.to_raw())
            .map_err(|error| {
                let storage_error = StorageServerError::Serde(Box::new(error));
                self.job_orchestration_service_error_handler(storage_error, tag)
            })
    }

    /// Builds a [`storage::ReadyTasks`] message from a batch of inbound-queue entries.
    ///
    /// # Type Parameters
    ///
    /// * `TaskKindType` - The kind of inbound-queue task carried by each entry:
    ///   * [`spider_core::task::TaskIndex`] for the regular lane.
    ///   * [`crate::inbound_queue::CommitTaskMarker`] for the commit lane.
    ///   * [`crate::inbound_queue::CleanupTaskMarker`] for the cleanup lane.
    ///
    /// # Returns
    ///
    /// A [`storage::ReadyTasks`] carrying the storage session and the flattened ready tasks.
    fn build_ready_tasks<TaskKindType>(
        &self,
        entries: Vec<InboundQueueEntry<TaskKindType>>,
        to_task_id: impl Fn(TaskKindType) -> common::TaskId,
    ) -> storage::ReadyTasks {
        let tasks = entries
            .into_iter()
            .map(|entry| {
                let resource_group_id = entry.resource_group_id.get();
                let job_id = entry.job_id.get();
                let task_id = to_task_id(entry.task_kind);
                storage::ReadyTask {
                    resource_group_id,
                    job_id,
                    task_id: Some(task_id),
                    is_control: false,
                }
            })
            .collect();
        storage::ReadyTasks {
            session_id: self.inner.session_id(),
            tasks,
        }
    }

    /// Error handler for job submission errors.
    ///
    /// This function maps the given [`StorageServerError`] as
    /// [`Self::job_orchestration_service_error_handler`] does, with its logging and its fatal
    /// shutdown, except that an unconfirmed submission (see [`is_unconfirmed_submission`]) is
    /// answered `UNAVAILABLE`, so that the client retries it with its submission token.
    ///
    /// # Returns
    ///
    /// The [`Status`] to send to the client:
    ///
    /// * `UNAVAILABLE` if the submission is unconfirmed: the job may exist, or the service rather
    ///   than the request failed.
    /// * `INTERNAL` for a fatal error before the submission's job was handed to its committer,
    ///   which created nothing and which a retry would meet again.
    /// * `UNAUTHENTICATED` for an unknown resource group.
    /// * `INVALID_ARGUMENT` for a malformed task graph, inputs, or request, a submission too large
    ///   for the database, a job without a ready task, or a submission token of another resource
    ///   group.
    fn submit_job_error_handler(&self, error: StorageServerError) -> Status {
        let is_unconfirmed = is_unconfirmed_submission(&error);
        let status = self.job_orchestration_service_error_handler(error, "submit_job");
        if is_unconfirmed {
            return Status::unavailable(
                "the submission was not confirmed; retry it with the same submission token",
            );
        }
        status
    }
}

/// Implementation of [`JobOrchestrationService`].
///
/// All possible errors that can occur during job orchestration can be found in
/// [`GrpcServiceState::job_orchestration_service_error_handler`].
#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> JobOrchestrationService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    async fn register_job(
        &self,
        request: Request<storage::RegisterJobRequest>,
    ) -> Result<Response<storage::RegisterJobResponse>, Status> {
        let (rg_id, serialized_task_graph, serialized_task_graph_input) =
            request.into_inner().unpack()?;
        tracing::info!(rg_id = rg_id.get(), "Job submission request received.");

        match self
            .inner
            .register_job(rg_id, serialized_task_graph, serialized_task_graph_input)
            .await
        {
            Ok(job_id) => Ok(Response::new(storage::RegisterJobResponse {
                job_id: job_id.get(),
            })),
            Err(error) => Err(self.job_orchestration_service_error_handler(error, "register_job")),
        }
    }

    async fn submit_job(
        &self,
        request: Request<storage::SubmitJobRequest>,
    ) -> Result<Response<storage::SubmitJobResponse>, Status> {
        let SubmitJobRequestPayload {
            resource_group_id,
            compressed_serialized_task_graph,
            compressed_serialized_task_graph_input,
            submission_token,
            first_attempt,
        } = request.into_inner().unpack()?;
        tracing::info!(
            rg_id = resource_group_id.get(),
            first_attempt,
            "Job submission request received."
        );

        match self
            .inner
            .submit_job(
                resource_group_id,
                compressed_serialized_task_graph,
                compressed_serialized_task_graph_input,
                submission_token,
                first_attempt,
            )
            .await
        {
            Ok(SubmittedJob { job_id, state }) => Ok(Response::new(storage::SubmitJobResponse {
                job_id: job_id.get(),
                state: storage::JobState::from(state).into(),
            })),
            Err(error) => Err(self.submit_job_error_handler(error)),
        }
    }

    async fn start_job(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job start request received.");

        match self.inner.start_job(job_id).await {
            Ok(()) => Ok(make_job_state_response(spider_core::job::JobState::Running)),
            Err(error) => Err(self.job_orchestration_service_error_handler(error, "start_job")),
        }
    }

    async fn cancel_job(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job cancellation request received.");

        match self.inner.cancel_job(job_id).await {
            Ok(state) => Ok(make_job_state_response(state)),
            Err(error) => Err(self.job_orchestration_service_error_handler(error, "cancel_job")),
        }
    }

    async fn get_job_state(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobStateResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job state request received.");

        match self.inner.get_job_state(job_id).await {
            Ok(state) => Ok(make_job_state_response(state)),
            Err(error) => Err(self.job_orchestration_service_error_handler(error, "get_job_state")),
        }
    }

    async fn get_job_outputs(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobOutputsResponse>, Status> {
        const TAG: &str = "get_job_outputs";

        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job outputs request received.");

        let job_outputs = self
            .inner
            .get_job_outputs(job_id)
            .await
            .map_err(|error| self.job_orchestration_service_error_handler(error, TAG))?;

        Ok(Response::new(storage::JobOutputsResponse {
            serialized_outputs: self.serialize_job_outputs(&job_outputs, TAG)?,
        }))
    }

    async fn get_job_aggregator_values(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobAggregatorValuesResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(
            job_id = job_id.get(),
            "Job aggregator values request received."
        );

        match self.inner.get_job_aggregator_values(job_id).await {
            Ok(values) => Ok(Response::new(storage::JobAggregatorValuesResponse {
                first_aggregator_id: values
                    .first()
                    .map_or(0, |(aggregator_id, _)| aggregator_id.get()),
                values: values
                    .into_iter()
                    .map(|(_, value)| storage::AggregatorValue::from(value))
                    .collect(),
            })),
            Err(error) => {
                Err(self
                    .job_orchestration_service_error_handler(error, "get_job_aggregator_values"))
            }
        }
    }

    async fn get_job_aggregator_map(
        &self,
        request: Request<storage::JobAggregatorMapRequest>,
    ) -> Result<Response<storage::JobAggregatorMapResponse>, Status> {
        let (job_id, aggregator_id, query) = request.into_inner().unpack()?;
        tracing::info!(
            job_id = job_id.get(),
            aggregator_id = aggregator_id.get(),
            "Job aggregator map request received."
        );

        match self
            .inner
            .get_job_aggregator_map(job_id, aggregator_id, &query)
            .await
        {
            Ok(page) => Ok(Response::new(page.into())),
            Err(error) => {
                Err(self.job_orchestration_service_error_handler(error, "get_job_aggregator_map"))
            }
        }
    }

    async fn get_child_job_ids(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobIdsResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Child job IDs request received.");

        match self.inner.get_child_job_ids(job_id).await {
            Ok(child_ids) => Ok(Response::new(storage::JobIdsResponse {
                job_ids: child_ids.iter().map(JobId::get).collect(),
            })),
            Err(error) => {
                Err(self.job_orchestration_service_error_handler(error, "get_child_job_ids"))
            }
        }
    }

    async fn get_job_error(
        &self,
        request: Request<storage::JobIdRequest>,
    ) -> Result<Response<storage::JobErrorResponse>, Status> {
        let job_id = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job error request received.");

        match self.inner.get_job_error(job_id).await {
            Ok(error_message) => Ok(Response::new(storage::JobErrorResponse { error_message })),
            Err(error) => Err(self.job_orchestration_service_error_handler(error, "get_job_error")),
        }
    }

    async fn wait_job(
        &self,
        request: Request<storage::WaitJobRequest>,
    ) -> Result<Response<storage::WaitJobResponse>, Status> {
        const TAG: &str = "wait_job";

        let (job_id, wait) = request.into_inner().unpack()?;
        tracing::info!(job_id = job_id.get(), "Job wait request received.");

        let JobProgress {
            state,
            outputs,
            error,
        } = self
            .inner
            .wait_job(job_id, wait.min(MAX_JOB_WAIT))
            .await
            .map_err(|error| self.job_orchestration_service_error_handler(error, TAG))?;

        Ok(Response::new(storage::WaitJobResponse {
            state: storage::JobState::from(state).into(),
            serialized_outputs: outputs
                .map(|outputs| self.serialize_job_outputs(&outputs, TAG))
                .transpose()?,
            error_message: error,
        }))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> TaskInstanceManagementService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    type HoldTaskInstanceStream = BoxStream<storage::HoldTaskInstanceResponse>;

    async fn register_task_instance(
        &self,
        request: Request<storage::RegisterTaskInstanceRequest>,
    ) -> Result<Response<storage::RegisterTaskInstanceResponse>, Status> {
        let (session_id, job_id, task_id, em_id) = request.into_inner().unpack()?;
        tracing::info!(
            session_id = session_id,
            job_id = job_id.get(),
            task_id = % task_id,
            em_id = em_id.get(),
            "Task instance registration request received."
        );

        let execution_context = self
            .inner
            .create_task_instance(session_id, job_id, task_id, em_id)
            .await
            .map_err(|error| {
                self.task_instance_management_service_error_handler(error, "register_task_instance")
            })?;

        Ok(Response::new(storage::RegisterTaskInstanceResponse {
            execution_context: Some(make_execution_context(execution_context)),
        }))
    }

    async fn hold_task_instance(
        &self,
        request: Request<Streaming<storage::HoldTaskInstanceRequest>>,
    ) -> Result<Response<Self::HoldTaskInstanceStream>, Status> {
        use storage::hold_task_instance_request::Request as Control;
        use storage::hold_task_instance_response::Response as Update;

        let mut requests = request.into_inner();
        let (session_id, job_id, task_index, em_id, max_wait) = requests
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("no task to hold"))?
            .unpack()?;
        tracing::info!(
            session_id = session_id,
            job_id = job_id.get(),
            task_index,
            em_id = em_id.get(),
            "Task instance hold request received."
        );

        let start = async move {
            matches!(
                requests.message().await,
                Ok(Some(storage::HoldTaskInstanceRequest {
                    request: Some(Control::Start(_)),
                }))
            )
        };
        let (execution_context, mut revoked) = self
            .inner
            .hold_task_instance(
                HeldTaskRequest {
                    session_id,
                    job_id,
                    task_index,
                    execution_manager_id: em_id,
                    max_wait,
                },
                start,
            )
            .await
            .map_err(|error| {
                self.task_instance_management_service_error_handler(error, "hold_task_instance")
            })?;

        let context = Update::ExecutionContext(make_execution_context(execution_context));
        let revocations = futures_util::stream::poll_fn(move |cx| revoked.poll_recv(cx))
            .map(|()| Update::Revoked(common::Void {}));
        let updates = futures_util::stream::iter([context])
            .chain(revocations)
            .map(|update| {
                Ok(storage::HoldTaskInstanceResponse {
                    response: Some(update),
                })
            });
        Ok(Response::new(Box::pin(updates)))
    }

    /// Reports the success of a task instance.
    ///
    /// A regular task's report may include outputs and child jobs. The service rejects the report
    /// if its outputs or child jobs exceed an applicable limit (see [`crate::limits`]), a child job
    /// is invalid, or the output count doesn't match the task's. A rejected report fails its task
    /// instance (see [`ServiceState::succeed_task_instance`]). If the service records that failure,
    /// the RPC succeeds without telling the caller that the report was rejected.
    ///
    /// Commit and cleanup reports that include outputs or child jobs return
    /// [`tonic::Code::InvalidArgument`].
    async fn report_task_success(
        &self,
        request: Request<storage::ReportTaskSuccessRequest>,
    ) -> Result<Response<common::Void>, Status> {
        let (session_id, job_id, task_id, task_instance_id, outcome) =
            request.into_inner().unpack()?;
        tracing::info!(
            session_id = session_id,
            job_id = job_id.get(),
            task_id = % task_id,
            task_instance_id,
            "Task instance completion request (success) received."
        );

        let _job_state = match (task_id, outcome) {
            (
                TaskId::Index(task_index),
                TaskSuccessOutcome::Regular {
                    serialized_outputs,
                    children,
                    serialized_aggregator_updates,
                    serialized_aggregator_maps,
                },
            ) => {
                self.inner
                    .succeed_task_instance(
                        session_id,
                        job_id,
                        task_instance_id,
                        task_index,
                        serialized_outputs,
                        children,
                        serialized_aggregator_updates,
                        serialized_aggregator_maps,
                    )
                    .await
            }
            (TaskId::Commit, TaskSuccessOutcome::Finalizing) => {
                self.inner
                    .succeed_commit_task_instance(session_id, job_id, task_instance_id)
                    .await
            }
            (TaskId::Cleanup, TaskSuccessOutcome::Finalizing) => {
                self.inner
                    .succeed_cleanup_task_instance(session_id, job_id, task_instance_id)
                    .await
            }
            _ => unreachable!("unpacked success outcome matches its task kind"),
        }
        .map_err(|error| {
            self.task_instance_management_service_error_handler(error, "report_task_success")
        })?;

        Ok(Response::new(common::Void {}))
    }

    async fn report_task_failure(
        &self,
        request: Request<storage::ReportTaskFailureRequest>,
    ) -> Result<Response<common::Void>, Status> {
        let (session_id, job_id, task_id, task_instance_id, error_message) =
            request.into_inner().unpack()?;
        tracing::info!(
            session_id = session_id,
            job_id = job_id.get(),
            task_id = % task_id,
            task_instance_id,
            "Task instance completion request (failure) received."
        );

        let _job_state = self
            .inner
            .fail_task_instance(session_id, job_id, task_instance_id, task_id, error_message)
            .await
            .map_err(|error| {
                self.task_instance_management_service_error_handler(error, "report_task_failure")
            })?;
        Ok(Response::new(common::Void {}))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> InboundQueueService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    type StreamInboundStream = BoxStream<storage::InboundBatch>;

    async fn poll_ready_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        let (max_items, wait) = request.into_inner().unpack()?;
        tracing::debug!(max_items, "Poll ready tasks request received.");
        let entries = self
            .inner
            .poll_ready_tasks(max_items, wait)
            .await
            .map_err(|error| self.inbound_queue_service_error_handler(error, "poll_ready_tasks"))?;
        Ok(Response::new(storage::PollReadyTasksResponse {
            tasks: Some(self.build_ready_tasks(entries, |task_index| {
                common::TaskId::from(TaskId::Index(task_index))
            })),
        }))
    }

    async fn poll_ready_commit_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        let (max_items, wait) = request.into_inner().unpack()?;
        tracing::debug!(max_items, "Poll ready commit tasks request received.");
        let entries = self
            .inner
            .poll_commit_ready_tasks(max_items, wait)
            .await
            .map_err(|error| {
                self.inbound_queue_service_error_handler(error, "poll_ready_commit_tasks")
            })?;
        Ok(Response::new(storage::PollReadyTasksResponse {
            tasks: Some(self.build_ready_tasks(entries, |_| common::TaskId::from(TaskId::Commit))),
        }))
    }

    async fn poll_ready_cleanup_tasks(
        &self,
        request: Request<storage::PollReadyTasksRequest>,
    ) -> Result<Response<storage::PollReadyTasksResponse>, Status> {
        let (max_items, wait) = request.into_inner().unpack()?;
        tracing::debug!(max_items, "Poll ready cleanup tasks request received.");
        let entries = self
            .inner
            .poll_cleanup_ready_tasks(max_items, wait)
            .await
            .map_err(|error| {
                self.inbound_queue_service_error_handler(error, "poll_ready_cleanup_tasks")
            })?;
        Ok(Response::new(storage::PollReadyTasksResponse {
            tasks: Some(self.build_ready_tasks(entries, |_| common::TaskId::from(TaskId::Cleanup))),
        }))
    }

    async fn poll_inbound(
        &self,
        request: Request<storage::PollInboundRequest>,
    ) -> Result<Response<storage::InboundBatch>, Status> {
        let PollInboundRequestPayload {
            scheduler_id,
            session_id,
            acked_seq,
            max_ready,
            wait,
        } = request.into_inner().unpack()?;
        tracing::debug!(
            scheduler_id = ? scheduler_id,
            acked_seq,
            max_ready,
            "Poll inbound request received."
        );
        let batch = self
            .inner
            .poll_inbound(scheduler_id, session_id, acked_seq, max_ready, wait)
            .await
            .map_err(|error| self.inbound_queue_service_error_handler(error, "poll_inbound"))?;
        Ok(Response::new(storage::InboundBatch {
            session_id: self.inner.session_id(),
            seq: batch.seq,
            terminated_job_ids: batch.terminated_job_ids.iter().map(JobId::get).collect(),
            tasks: batch
                .control_tasks
                .iter()
                .map(|entry| storage::ReadyTask {
                    resource_group_id: entry.resource_group_id.get(),
                    job_id: entry.job_id.get(),
                    task_id: Some(common::TaskId::from(TaskId::Index(entry.task_kind))),
                    is_control: true,
                })
                .chain(batch.tasks.iter().map(|entry| storage::ReadyTask {
                    resource_group_id: entry.resource_group_id.get(),
                    job_id: entry.job_id.get(),
                    task_id: Some(common::TaskId::from(entry.task_kind)),
                    is_control: false,
                }))
                .collect(),
        }))
    }

    async fn stream_inbound(
        &self,
        _request: Request<Streaming<storage::InboundControl>>,
    ) -> Result<Response<Self::StreamInboundStream>, Status> {
        Err(Status::unimplemented("`StreamInbound` is not implemented"))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> ResourceGroupManagementService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    async fn add_resource_group(
        &self,
        request: Request<storage::AddResourceGroupRequest>,
    ) -> Result<Response<storage::ResourceGroupIdResponse>, Status> {
        let credentials = request.into_inner().unpack()?;
        tracing::info!(
            external_id = % credentials.get_external_resource_group_id(),
            "Add resource group request received."
        );
        let rg_id = self
            .inner
            .add_resource_group(credentials)
            .await
            .map_err(|error| {
                self.resource_group_management_service_error_handler(error, "add_resource_group")
            })?;
        Ok(Response::new(storage::ResourceGroupIdResponse {
            resource_group_id: rg_id.get(),
        }))
    }

    async fn add_or_verify_resource_group(
        &self,
        request: Request<storage::AddResourceGroupRequest>,
    ) -> Result<Response<storage::ResourceGroupIdResponse>, Status> {
        let credentials = request.into_inner().unpack()?;
        tracing::info!(
            external_id = % credentials.get_external_resource_group_id(),
            "Add or verify resource group request received."
        );
        let rg_id = self
            .inner
            .add_or_verify_resource_group(credentials)
            .await
            .map_err(|error| {
                self.resource_group_management_service_error_handler(
                    error,
                    "add_or_verify_resource_group",
                )
            })?;
        Ok(Response::new(storage::ResourceGroupIdResponse {
            resource_group_id: rg_id.get(),
        }))
    }

    async fn verify_resource_group(
        &self,
        request: Request<storage::VerifyResourceGroupRequest>,
    ) -> Result<Response<common::Void>, Status> {
        let (rg_id, password) = request.into_inner().unpack()?;
        tracing::info!(
            rg_id = rg_id.get(),
            "Verify resource group request received."
        );
        self.inner
            .verify_resource_group(rg_id, &password)
            .await
            .map_err(|error| {
                self.resource_group_management_service_error_handler(error, "verify_resource_group")
            })?;
        Ok(Response::new(common::Void {}))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> ExecutionManagerLivenessService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    async fn register_execution_manager(
        &self,
        request: Request<storage::RegisterExecutionManagerRequest>,
    ) -> Result<Response<storage::RegisterExecutionManagerResponse>, Status> {
        let (ip_address, resource_group_credentials) = request.into_inner().unpack()?;
        tracing::info!(% ip_address, "Execution manager registration request received.");
        let (em_id, resource_group_id) = self
            .inner
            .register_execution_manager(ip_address, resource_group_credentials)
            .await
            .map_err(|error| {
                self.execution_manager_liveness_service_error_handler(
                    error,
                    "register_execution_manager",
                )
            })?;
        Ok(Response::new(storage::RegisterExecutionManagerResponse {
            registration: Some(storage::ExecutionManagerRegistration {
                execution_manager_id: em_id.get(),
                session_id: self.inner.session_id(),
                resource_group_id: resource_group_id
                    .map(|resource_group_id| resource_group_id.get()),
            }),
        }))
    }

    async fn update_execution_manager_heartbeat(
        &self,
        request: Request<storage::ExecutionManagerIdRequest>,
    ) -> Result<Response<storage::UpdateExecutionManagerHeartbeatResponse>, Status> {
        let em_id = request.into_inner().unpack()?;
        tracing::info!(
            em_id = em_id.get(),
            "Execution manager heartbeat request received."
        );
        self.inner
            .update_execution_manager_heartbeat(em_id)
            .await
            .map_err(|error| {
                self.execution_manager_liveness_service_error_handler(
                    error,
                    "update_execution_manager_heartbeat",
                )
            })?;
        Ok(Response::new(
            storage::UpdateExecutionManagerHeartbeatResponse {
                session_id: self.inner.session_id(),
            },
        ))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> SchedulerRegistrationService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    async fn register_scheduler(
        &self,
        request: Request<storage::RegisterSchedulerRequest>,
    ) -> Result<Response<storage::RegisterSchedulerResponse>, Status> {
        let (host, port) = request.into_inner().unpack()?;
        tracing::info!(host = % host, port, "Scheduler registration request received.");
        let scheduler_id = self
            .inner
            .register_scheduler(host, port)
            .await
            .map_err(|error| {
                self.scheduler_registration_service_error_handler(error, "register_scheduler")
            })?;
        Ok(Response::new(storage::RegisterSchedulerResponse {
            registration: Some(SchedulerRegistration {
                scheduler_id: scheduler_id.get(),
                session_id: self.inner.session_id(),
            }),
        }))
    }

    async fn get_schedulers(
        &self,
        _request: Request<common::Void>,
    ) -> Result<Response<storage::GetSchedulersResponse>, Status> {
        Err(Status::unimplemented("not implemented"))
    }
}

#[async_trait]
impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> SessionManagementService
    for GrpcServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    async fn get_session(
        &self,
        _request: Request<common::Void>,
    ) -> Result<Response<storage::GetSessionResponse>, Status> {
        let session_id = self.inner.session_id();
        tracing::info!(session_id, "Get session request received.");
        Ok(Response::new(storage::GetSessionResponse { session_id }))
    }
}

const MAX_JOB_WAIT: Duration = Duration::from_secs(60);

/// # Returns
///
/// Whether `error`, the failure of a job submission, leaves the submission unconfirmed, so that the
/// client must retry it with its submission token to learn its outcome:
///
/// * The service is shutting down, or has been fenced off by a newer storage session.
/// * The job's creation round failed, after which the job may exist.
/// * A non-fatal database error, including the failure to allocate the job's ID and a pooled
///   connection's timeout.
///
/// Every other failure is a property of the request, or a fatal error before the job was handed to
/// its committer, which created nothing and which a retry would meet again.
const fn is_unconfirmed_submission(error: &StorageServerError) -> bool {
    match error {
        StorageServerError::Stopping(_)
        | StorageServerError::Cache(CacheError::Internal(InternalError::TreePoisoned)) => true,
        StorageServerError::Db(error) => match error {
            DbError::Fenced { .. }
            | DbError::Sql(_)
            | DbError::JobIdReservationFailed(_)
            | DbError::JobNotFound(_) => true,
            DbError::CorruptedDbState(_)
            | DbError::ResourceGroupNotFound(_)
            | DbError::ExternalResourceGroupNotFound(_)
            | DbError::ResourceGroupAlreadyExists(_)
            | DbError::InvalidPassword(_)
            | DbError::IllegalExecutionManagerId(_)
            | DbError::ExecutionManagerAlreadyDead(_)
            | DbError::UnexpectedJobState { .. }
            | DbError::TaskGraphSerializationFailure(_)
            | DbError::TaskGraphDeserializationFailure(_)
            | DbError::ValueSerializationFailure(_)
            | DbError::ValueDeserializationFailure(_)
            | DbError::PayloadRejected(_)
            | DbError::OutputsTooLarge { .. }
            | DbError::ChildTooLarge { .. }
            | DbError::ErrorMessageTooLarge { .. }
            | DbError::ChildIdCountMismatch { .. }
            | DbError::AggregatorMapNotFinal { .. }
            | DbError::AggregatorMapOverflow { .. }
            | DbError::AggregatorMapUnanswerable { .. } => false,
        },
        StorageServerError::Cache(_)
        | StorageServerError::Tdl(_)
        | StorageServerError::StaleSession(_)
        | StorageServerError::JobNotFound(_)
        | StorageServerError::BadRequest(_)
        | StorageServerError::Serde(_)
        | StorageServerError::SchedulerReplaced { .. }
        | StorageServerError::InboundPollSuperseded => false,
    }
}

/// # Returns
///
/// A [`storage::JobStateResponse`] carrying the given job state.
fn make_job_state_response(
    state: spider_core::job::JobState,
) -> Response<storage::JobStateResponse> {
    Response::new(storage::JobStateResponse {
        state: storage::JobState::from(state).into(),
    })
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::time::Duration;

    use spider_core::job::JobState;
    use spider_core::task::AggregatorDescriptor;
    use spider_core::task::AggregatorOperation;
    use spider_core::task::AggregatorUpdates;
    use spider_core::task::AggregatorValue;
    use spider_core::task::AggregatorValueType;
    use spider_core::task::ExecutionPolicy;
    use spider_core::task::MapResult;
    use spider_core::task::TaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::task::TerminationTaskDescriptor;
    use spider_core::types::id::ExecutionManagerId;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SubmissionToken;
    use spider_core::types::id::TaskId;
    use spider_core::types::io::TaskOutputsSerializer;
    use spider_core::types::resource_group::ExternalResourceGroupCredentials;
    use spider_proto_rust::common;
    use spider_proto_rust::storage;
    use spider_proto_rust::storage::InboundQueueServiceClient;
    use spider_proto_rust::storage::InboundQueueServiceServer;
    use spider_proto_rust::storage::JobOrchestrationService;
    use spider_proto_rust::storage::TaskInstanceManagementService;
    use spider_utils::shutdown::ShutdownHandle;
    use tokio::net::TcpListener;
    use tonic::Code;
    use tonic::Request;
    use tonic::Response;
    use tonic::Status;
    use tonic::transport::Server;
    use tonic::transport::server::TcpIncoming;

    use super::GrpcServiceState;
    use crate::cache::error::CacheError;
    use crate::cache::error::InternalError;
    use crate::db::DbError;
    use crate::db::JobIdReservationError;
    use crate::inbound_queue::InboundQueueSender;
    use crate::inbound_queue::create_inbound_queue;
    use crate::job_submission::ChildJobSubmission;
    use crate::job_submission::CompressedJobSubmission;
    use crate::job_submission::compress_job_inputs;
    use crate::job_submission::compress_task_graph;
    use crate::state::JobCache;
    use crate::state::JobCacheGcHandle;
    use crate::state::JobCreationConfig;
    use crate::state::JobIdAllocatorConfig;
    use crate::state::ServiceState;
    use crate::state::ServiceStateParams;
    use crate::state::StorageServerError;
    use crate::state::test_utils::MockDbConnector;
    use crate::state::test_utils::MockInboundQueueSender;
    use crate::state::test_utils::MockSubmission;
    use crate::state::test_utils::MockTaskInstancePoolConnector;
    use crate::state::test_utils::create_test_child_task_graph;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::state::test_utils::create_test_task_graph_with_aggregators;
    use crate::state::test_utils::create_test_task_graph_with_termination_tasks;
    use crate::test_hooks::TestHooks;

    const SUM: AggregatorDescriptor = AggregatorDescriptor {
        operation: AggregatorOperation::Sum,
        value_type: AggregatorValueType::Int64,
    };

    type TestGrpcServiceState =
        GrpcServiceState<MockInboundQueueSender, MockDbConnector, MockTaskInstancePoolConnector>;

    type ErrorHandler = fn(&TestGrpcServiceState, StorageServerError, &'static str) -> Status;

    /// The log lines that a test's subscriber writes, shared by the subscriber's writers.
    #[derive(Clone, Default)]
    struct CapturedLogs {
        bytes: Arc<Mutex<Vec<u8>>>,
    }

    impl CapturedLogs {
        /// # Returns
        ///
        /// The log text written so far on success.
        ///
        /// # Errors
        ///
        /// ## Forwarded from calls
        ///
        /// * [`Mutex::lock`]'s errors.
        /// * [`String::from_utf8`]'s errors.
        fn text(&self) -> anyhow::Result<String> {
            let bytes = self
                .bytes
                .lock()
                .map_err(|_| anyhow::anyhow!("the captured logs' mutex is poisoned"))?
                .clone();
            Ok(String::from_utf8(bytes)?)
        }
    }

    impl io::Write for CapturedLogs {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.bytes
                .lock()
                .map_err(|_| io::Error::other("the captured logs' mutex is poisoned"))?
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn invalid_success_reports_do_not_complete_termination_tasks() -> anyhow::Result<()> {
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            let grpc = create_test_grpc_service(ShutdownHandle::new());
            let termination_task = TerminationTaskDescriptor {
                tdl_context: TdlContext {
                    package: "test_pkg".to_owned(),
                    task_func: "termination_fn".to_owned(),
                },
                execution_policy: Some(ExecutionPolicy::default()),
            };
            let graph = create_test_task_graph_with_termination_tasks(
                (task_id == TaskId::Commit).then_some(termination_task.clone()),
                (task_id == TaskId::Cleanup).then_some(termination_task),
            );
            let job_id = grpc
                .inner
                .register_job(
                    ResourceGroupId::random(),
                    compress_task_graph(&graph),
                    compress_job_inputs(&create_test_task_graph_input()),
                )
                .await?;
            grpc.inner.start_job(job_id).await?;
            let em_id = ExecutionManagerId::random();
            let outputs = TaskOutputsSerializer::from_tuple(&(1,))?;
            let expected_state = if task_id == TaskId::Commit {
                let instance = grpc
                    .inner
                    .create_task_instance(0, job_id, TaskId::Index(0), em_id)
                    .await?;
                grpc.inner
                    .succeed_task_instance(
                        0,
                        job_id,
                        instance.task_instance_id,
                        0,
                        outputs.clone(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    )
                    .await?;
                JobState::CommitReady
            } else {
                grpc.inner.cancel_job(job_id).await?;
                JobState::CleanupReady
            };
            let instance = grpc
                .inner
                .create_task_instance(0, job_id, task_id, em_id)
                .await?;
            let mut request = storage::ReportTaskSuccessRequest {
                job_id: job_id.get(),
                task_id: Some(common::TaskId::from(task_id)),
                task_instance_id: instance.task_instance_id,
                execution_manager_id: em_id.get(),
                session_id: 0,
                serialized_outputs: outputs,
                children: vec![storage::ChildJobSubmission {
                    compressed_serialized_task_graph: compress_task_graph(&graph),
                    compressed_serialized_task_graph_input: compress_job_inputs(
                        &create_test_task_graph_input(),
                    ),
                    is_continuation: false,
                }],
                serialized_aggregator_updates: AggregatorUpdates::default().to_bytes(),
                serialized_aggregator_maps: Vec::new(),
            };
            let mut updates_only = request.clone();
            updates_only.serialized_outputs.clear();
            updates_only.children.clear();
            let status = grpc
                .report_task_success(Request::new(updates_only))
                .await
                .expect_err("termination task aggregator updates must be rejected");
            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(grpc.inner.get_job_state(job_id).await?, expected_state);

            request.serialized_aggregator_updates.clear();
            let maps_only = storage::ReportTaskSuccessRequest {
                serialized_outputs: Vec::new(),
                children: Vec::new(),
                serialized_aggregator_maps: vec![0, 0],
                ..request.clone()
            };
            let status = grpc
                .report_task_success(Request::new(maps_only))
                .await
                .expect_err("termination task aggregator maps must be rejected");
            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(grpc.inner.get_job_state(job_id).await?, expected_state);

            let mut outputs_only = request.clone();
            outputs_only.children.clear();
            let status = grpc
                .report_task_success(Request::new(outputs_only))
                .await
                .expect_err("termination task outputs must be rejected");
            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(grpc.inner.get_job_state(job_id).await?, expected_state);

            request.serialized_outputs.clear();
            let status = grpc
                .report_task_success(Request::new(request.clone()))
                .await
                .expect_err("termination task child submissions must be rejected");
            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(grpc.inner.get_job_state(job_id).await?, expected_state);

            request.children.clear();
            grpc.report_task_success(Request::new(request)).await?;
            assert_eq!(
                grpc.inner.get_job_state(job_id).await?,
                if task_id == TaskId::Cleanup {
                    JobState::Cancelled
                } else {
                    JobState::Succeeded
                },
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn submit_job_answers_a_first_attempt_and_its_repeat_with_one_running_job()
    -> anyhow::Result<()> {
        let grpc = create_test_grpc_service(ShutdownHandle::new());
        let resource_group_id = grpc
            .inner
            .add_resource_group(ExternalResourceGroupCredentials::new(
                "grpc-submission-test".to_owned(),
                b"test-password".to_vec(),
            ))
            .await?;
        let request = storage::SubmitJobRequest {
            resource_group_id: resource_group_id.get(),
            compressed_serialized_task_graph: compress_task_graph(
                &create_test_task_graph_with_termination_tasks(None, None),
            ),
            compressed_serialized_task_graph_input: compress_job_inputs(
                &create_test_task_graph_input(),
            ),
            submission_token: SubmissionToken::generate().as_bytes().to_vec(),
            first_attempt: true,
        };

        let response = grpc
            .submit_job(Request::new(request.clone()))
            .await?
            .into_inner();
        assert_eq!(
            response.state,
            i32::from(storage::JobState::from(JobState::Running))
        );
        let repeat = grpc
            .submit_job(Request::new(storage::SubmitJobRequest {
                first_attempt: false,
                ..request.clone()
            }))
            .await?
            .into_inner();
        assert_eq!(repeat, response);
        let another_first_attempt = grpc
            .submit_job(Request::new(request.clone()))
            .await?
            .into_inner();
        assert_ne!(
            another_first_attempt.job_id, response.job_id,
            "a first attempt should not look its token up"
        );

        let status = grpc
            .submit_job(Request::new(storage::SubmitJobRequest {
                submission_token: vec![1; SubmissionToken::LEN - 1],
                ..request
            }))
            .await
            .expect_err("a submission token of another length must be rejected");
        assert_eq!(status.code(), Code::InvalidArgument);
        Ok(())
    }

    #[tokio::test]
    async fn submit_job_logs_whether_its_request_is_a_first_attempt() -> anyhow::Result<()> {
        let logs = CapturedLogs::default();
        let writer = logs.clone();
        let _subscriber = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_writer(move || writer.clone())
                .finish(),
        );
        let grpc = create_test_grpc_service(ShutdownHandle::new());
        let resource_group_id = grpc
            .inner
            .add_resource_group(ExternalResourceGroupCredentials::new(
                "grpc-submission-log-test".to_owned(),
                b"test-password".to_vec(),
            ))
            .await?;
        let request = storage::SubmitJobRequest {
            resource_group_id: resource_group_id.get(),
            compressed_serialized_task_graph: compress_task_graph(
                &create_test_task_graph_with_termination_tasks(None, None),
            ),
            compressed_serialized_task_graph_input: compress_job_inputs(
                &create_test_task_graph_input(),
            ),
            submission_token: SubmissionToken::generate().as_bytes().to_vec(),
            first_attempt: true,
        };

        grpc.submit_job(Request::new(request.clone())).await?;
        grpc.submit_job(Request::new(storage::SubmitJobRequest {
            first_attempt: false,
            ..request
        }))
        .await?;

        let text = logs.text()?;
        let first_attempts: Vec<&str> = text
            .lines()
            .filter(|line| line.contains("Job submission request received."))
            .map(|line| {
                line.split_whitespace()
                    .find_map(|field| field.strip_prefix("first_attempt="))
                    .unwrap_or("missing")
            })
            .collect();
        assert_eq!(
            first_attempts,
            ["true", "false"],
            "each submission request's log line should carry its `first_attempt`"
        );
        Ok(())
    }

    #[tokio::test]
    async fn submit_job_answers_a_corrupted_read_of_its_tokens_job_as_internal_and_fatal()
    -> anyhow::Result<()> {
        let db = MockDbConnector::default();
        let shutdown_handle = ShutdownHandle::new();
        let grpc = create_test_grpc_service_with_db(db.clone(), shutdown_handle.clone());
        let resource_group_id = grpc
            .inner
            .add_resource_group(ExternalResourceGroupCredentials::new(
                "grpc-corrupted-submission-test".to_owned(),
                b"test-password".to_vec(),
            ))
            .await?;
        let token = SubmissionToken::generate();
        let job_id = JobId::from(1);
        db.states.insert(job_id, JobState::Running);
        db.submissions.insert(
            token,
            MockSubmission {
                job_id,
                resource_group_id,
            },
        );
        db.injected_state_errors
            .lock()
            .expect("the injected state errors' mutex should not be poisoned")
            .push_back(DbError::CorruptedDbState("corrupted".to_owned()));

        let status = grpc
            .submit_job(Request::new(storage::SubmitJobRequest {
                resource_group_id: resource_group_id.get(),
                compressed_serialized_task_graph: compress_task_graph(
                    &create_test_task_graph_with_termination_tasks(None, None),
                ),
                compressed_serialized_task_graph_input: compress_job_inputs(
                    &create_test_task_graph_input(),
                ),
                submission_token: token.as_bytes().to_vec(),
                first_attempt: false,
            }))
            .await
            .expect_err("a corrupted read of the token's job must fail the submission");
        assert_eq!(status.code(), Code::Internal);
        assert!(shutdown_handle.is_fatal());
        assert_eq!(db.states.len(), 1);
        assert_eq!(db.submissions.len(), 1);
        Ok(())
    }

    #[test]
    fn submit_job_errors_are_unavailable_exactly_when_the_submission_is_unconfirmed() {
        for (description, error, expected_code, is_fatal) in [
            (
                "stopping",
                StorageServerError::Stopping("test".to_owned()),
                Code::Unavailable,
                false,
            ),
            (
                "fenced",
                StorageServerError::Db(DbError::Fenced {
                    current: 1,
                    newer: 2,
                }),
                Code::Unavailable,
                true,
            ),
            (
                "a failed creation round",
                StorageServerError::Cache(CacheError::Internal(InternalError::TreePoisoned)),
                Code::Unavailable,
                true,
            ),
            (
                "a pool timeout",
                StorageServerError::Db(DbError::Sql(sqlx::Error::PoolTimedOut)),
                Code::Unavailable,
                false,
            ),
            (
                "a failed job ID reservation",
                StorageServerError::Db(DbError::JobIdReservationFailed(
                    JobIdReservationError::Abandoned,
                )),
                Code::Unavailable,
                false,
            ),
            (
                "a job row deleted before its state is read",
                StorageServerError::Db(DbError::JobNotFound(JobId::from(1))),
                Code::Unavailable,
                false,
            ),
            (
                "a task graph that fails to build",
                StorageServerError::Cache(CacheError::Internal(InternalError::TaskGraphCorrupted(
                    "test".to_owned(),
                ))),
                Code::Internal,
                true,
            ),
            (
                "a panicked handler body",
                StorageServerError::Cache(CacheError::Internal(InternalError::HandlerBodyFailed(
                    "test".to_owned(),
                ))),
                Code::Internal,
                true,
            ),
            (
                "a corrupted database",
                StorageServerError::Db(DbError::CorruptedDbState("test".to_owned())),
                Code::Internal,
                true,
            ),
            (
                "an unknown resource group",
                StorageServerError::Db(DbError::ResourceGroupNotFound(ResourceGroupId::from(1))),
                Code::Unauthenticated,
                false,
            ),
            (
                "a bad request",
                StorageServerError::BadRequest("test".to_owned()),
                Code::InvalidArgument,
                false,
            ),
        ] {
            let shutdown_handle = ShutdownHandle::new();
            let grpc_service = create_test_grpc_service(shutdown_handle.clone());

            let status = grpc_service.submit_job_error_handler(error);

            assert_eq!(status.code(), expected_code, "{description}");
            assert_eq!(shutdown_handle.is_fatal(), is_fatal, "{description}");
        }
    }

    #[test]
    fn fenced_is_fatal_in_every_error_handler() {
        for (name, handler) in error_handlers() {
            let shutdown_handle = ShutdownHandle::new();
            let grpc_service = create_test_grpc_service(shutdown_handle.clone());

            let status = handler(
                &grpc_service,
                StorageServerError::Db(DbError::Fenced {
                    current: 1,
                    newer: 2,
                }),
                "test",
            );

            assert_eq!(status.code(), Code::Internal, "{name}");
            assert!(shutdown_handle.is_fatal(), "{name}");
        }
    }

    #[test]
    fn a_stopping_service_is_unavailable_and_not_fatal_in_every_error_handler() {
        for (name, handler) in error_handlers() {
            let shutdown_handle = ShutdownHandle::new();
            let grpc_service = create_test_grpc_service(shutdown_handle.clone());

            let status = handler(
                &grpc_service,
                StorageServerError::Stopping("test".to_owned()),
                "test",
            );

            assert_eq!(status.code(), Code::Unavailable, "{name}");
            assert!(!shutdown_handle.is_cancelled(), "{name}");
        }
    }

    #[tokio::test]
    async fn aggregator_values_are_served_with_their_ids_once_a_job_has_succeeded()
    -> anyhow::Result<()> {
        let grpc = create_test_grpc_service(ShutdownHandle::new());
        let root_id =
            start_aggregator_job(&grpc, &create_test_task_graph_with_aggregators(&[SUM])).await?;
        assert_eq!(child_job_ids(&grpc, root_id).await?, []);
        run_only_task(
            &grpc,
            root_id,
            TaskOutputsSerializer::from_tuple(&(1,))?,
            vec![ChildJobSubmission::from(CompressedJobSubmission {
                compressed_serialized_task_graph: compress_task_graph(
                    &create_test_child_task_graph(1, &[SUM, SUM]),
                ),
                compressed_serialized_job_inputs: compress_job_inputs(
                    &create_test_task_graph_input(),
                ),
            })],
        )
        .await?;
        let [child_id] = child_job_ids(&grpc, root_id).await?[..] else {
            panic!("the root should have one child");
        };
        for job_id in [root_id, child_id] {
            assert_eq!(
                aggregator_values(&grpc, job_id)
                    .await
                    .map_err(|status| status.code()),
                Err(Code::FailedPrecondition)
            );
        }

        run_only_task(
            &grpc,
            child_id,
            TaskOutputsSerializer::from_tuple(&(2, 3, None::<i64>))?,
            Vec::new(),
        )
        .await?;
        assert_eq!(
            aggregator_values(&grpc, root_id).await?,
            storage::JobAggregatorValuesResponse {
                first_aggregator_id: 0,
                values: vec![AggregatorValue::Int64(3).into()],
            }
        );
        assert_eq!(
            aggregator_values(&grpc, child_id).await?,
            storage::JobAggregatorValuesResponse {
                first_aggregator_id: 1,
                values: vec![
                    AggregatorValue::Int64(3).into(),
                    AggregatorValue::Null.into()
                ],
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_service_without_a_map_store_rejects_maps() -> anyhow::Result<()> {
        let grpc = create_test_grpc_service(ShutdownHandle::new());
        let map = AggregatorDescriptor::map_sum(MapResult::AllPairs);
        let job_id =
            start_aggregator_job(&grpc, &create_test_task_graph_with_aggregators(&[map])).await?;
        let em_id = ExecutionManagerId::random();
        let instance = grpc
            .inner
            .create_task_instance(0, job_id, TaskId::Index(0), em_id)
            .await?;
        assert_eq!(instance.num_aggregators, 1);
        grpc.report_task_success(Request::new(storage::ReportTaskSuccessRequest {
            job_id: job_id.get(),
            task_id: Some(common::TaskId::from(TaskId::Index(0))),
            task_instance_id: instance.task_instance_id,
            execution_manager_id: em_id.get(),
            session_id: 0,
            serialized_outputs: TaskOutputsSerializer::new().release(),
            children: Vec::new(),
            serialized_aggregator_updates: Vec::new(),
            serialized_aggregator_maps: vec![0, 0],
        }))
        .await?;
        assert_eq!(grpc.inner.get_job_state(job_id).await?, JobState::Failed);

        let request = storage::JobAggregatorMapRequest {
            job_id: job_id.get(),
            aggregator_id: 0,
            order: storage::AggregatorPairOrder::Key.into(),
            limit: None,
            after_key: None,
            with_num_keys: false,
        };
        let status = grpc
            .get_job_aggregator_map(Request::new(request))
            .await
            .expect_err("a failed job should have no map");
        assert_eq!(status.code(), Code::FailedPrecondition);
        Ok(())
    }

    #[tokio::test]
    async fn aggregator_requests_for_invalid_jobs_are_rejected() -> anyhow::Result<()> {
        let grpc = create_test_grpc_service(ShutdownHandle::new());
        let invalid_root = start_aggregator_job(&grpc, &create_test_child_task_graph(1, &[])).await;
        assert_eq!(
            invalid_root.map_err(|status| status.code()),
            Err(Code::InvalidArgument)
        );

        let unknown_id = JobId::from(u64::MAX);
        assert_eq!(
            aggregator_values(&grpc, unknown_id)
                .await
                .map_err(|status| status.code()),
            Err(Code::NotFound)
        );
        assert_eq!(
            child_job_ids(&grpc, unknown_id)
                .await
                .map_err(|status| status.code()),
            Err(Code::NotFound)
        );

        let cancelled_id =
            start_aggregator_job(&grpc, &create_test_task_graph_with_aggregators(&[SUM])).await?;
        grpc.inner.cancel_job(cancelled_id).await?;
        assert_eq!(
            aggregator_values(&grpc, cancelled_id)
                .await
                .map_err(|status| status.code()),
            Err(Code::FailedPrecondition)
        );
        assert_eq!(child_job_ids(&grpc, cancelled_id).await?, []);
        Ok(())
    }

    /// Registers and starts a root job with `task_graph` and
    /// [`create_test_task_graph_input`]'s inputs.
    ///
    /// # Returns
    ///
    /// The ID of the job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobOrchestrationService::register_job`]'s errors.
    /// * [`JobOrchestrationService::start_job`]'s errors.
    async fn start_aggregator_job(
        grpc: &TestGrpcServiceState,
        task_graph: &TaskGraph,
    ) -> Result<JobId, Status> {
        let job_id = grpc
            .register_job(Request::new(storage::RegisterJobRequest {
                resource_group_id: ResourceGroupId::random().get(),
                compressed_serialized_task_graph: compress_task_graph(task_graph),
                compressed_serialized_task_graph_input: compress_job_inputs(
                    &create_test_task_graph_input(),
                ),
            }))
            .await?
            .into_inner()
            .job_id;
        grpc.start_job(Request::new(storage::JobIdRequest { job_id }))
            .await?;
        Ok(JobId::from(job_id))
    }

    /// Runs the task 0 of `job_id` to success with `serialized_outputs` and `children`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ServiceState::create_task_instance`]'s errors.
    /// * [`ServiceState::succeed_task_instance`]'s errors.
    async fn run_only_task(
        grpc: &TestGrpcServiceState,
        job_id: JobId,
        serialized_outputs: Vec<u8>,
        children: Vec<ChildJobSubmission>,
    ) -> Result<(), StorageServerError> {
        let instance = grpc
            .inner
            .create_task_instance(0, job_id, TaskId::Index(0), ExecutionManagerId::random())
            .await?;
        grpc.inner
            .succeed_task_instance(
                0,
                job_id,
                instance.task_instance_id,
                0,
                serialized_outputs,
                children,
                Vec::new(),
                Vec::new(),
            )
            .await?;
        Ok(())
    }

    /// # Returns
    ///
    /// The response to a request for the aggregator values of `job_id` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobOrchestrationService::get_job_aggregator_values`]'s errors.
    async fn aggregator_values(
        grpc: &TestGrpcServiceState,
        job_id: JobId,
    ) -> Result<storage::JobAggregatorValuesResponse, Status> {
        grpc.get_job_aggregator_values(Request::new(storage::JobIdRequest {
            job_id: job_id.get(),
        }))
        .await
        .map(Response::into_inner)
    }

    /// # Returns
    ///
    /// The IDs in the response to a request for the children of `job_id` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobOrchestrationService::get_child_job_ids`]'s errors.
    async fn child_job_ids(
        grpc: &TestGrpcServiceState,
        job_id: JobId,
    ) -> Result<Vec<JobId>, Status> {
        grpc.get_child_job_ids(Request::new(storage::JobIdRequest {
            job_id: job_id.get(),
        }))
        .await
        .map(|response| {
            response
                .into_inner()
                .job_ids
                .into_iter()
                .map(JobId::from)
                .collect()
        })
    }

    #[tokio::test]
    async fn poll_inbound_survives_a_lost_client_and_reports_why_a_poll_ended() -> anyhow::Result<()>
    {
        const TIMEOUT: Duration = Duration::from_secs(5);
        const REQUEST: storage::PollInboundRequest = storage::PollInboundRequest {
            scheduler_id: 2,
            session_id: 3,
            acked_seq: 0,
            max_ready: 8,
            wait_ms: 60_000,
        };

        let shutdown_handle = ShutdownHandle::new();
        let (sender, receiver) = create_inbound_queue();
        let service_state = ServiceState::new(ServiceStateParams {
            db: MockDbConnector::default(),
            session_id: REQUEST.session_id,
            job_cache: JobCache::new(),
            inbound_queue_sender: sender.clone(),
            inbound_queue_receiver: receiver,
            task_instance_pool_connector: MockTaskInstancePoolConnector,
            job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
            job_id_allocator_config: JobIdAllocatorConfig::default(),
            job_creation_config: JobCreationConfig::default(),
            shutdown_handle: shutdown_handle.clone(),
            hooks: TestHooks::default(),
            map_store: None,
        });
        let grpc = GrpcServiceState::new(service_state, shutdown_handle.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = format!("http://{}", listener.local_addr()?);
        tokio::spawn(
            Server::builder()
                .add_service(InboundQueueServiceServer::new(grpc))
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        let mut client = InboundQueueServiceClient::connect(address).await?;

        let lost = tokio::time::timeout(Duration::from_millis(50), client.poll_inbound(REQUEST));
        assert!(lost.await.is_err(), "the poll should wait for an entry");

        let (resource_group_id, job_id) = (ResourceGroupId::from(5), JobId::from(7));
        sender
            .send_task_ready(resource_group_id, job_id, vec![9])
            .await?;
        sender.send_commit_ready(resource_group_id, job_id).await?;
        sender.send_cleanup_ready(resource_group_id, job_id).await?;
        sender.send_job_terminated(job_id).await?;
        let batch = tokio::time::timeout(TIMEOUT, client.poll_inbound(REQUEST)).await??;
        assert_eq!(
            batch.into_inner(),
            storage::InboundBatch {
                session_id: REQUEST.session_id,
                seq: 1,
                terminated_job_ids: vec![job_id.get()],
                tasks: [TaskId::Cleanup, TaskId::Commit, TaskId::Index(9)]
                    .map(|task_id| storage::ReadyTask {
                        resource_group_id: resource_group_id.get(),
                        job_id: job_id.get(),
                        task_id: Some(common::TaskId::from(task_id)),
                        is_control: false,
                    })
                    .to_vec(),
            }
        );

        let parked_poll = tokio::spawn({
            let mut client = client.clone();
            async move {
                client
                    .poll_inbound(storage::PollInboundRequest {
                        acked_seq: 1,
                        ..REQUEST
                    })
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let announcement = client
            .poll_inbound(storage::PollInboundRequest {
                session_id: 0,
                ..REQUEST
            })
            .await?;
        assert_eq!(
            announcement.into_inner(),
            storage::InboundBatch {
                session_id: REQUEST.session_id,
                ..Default::default()
            }
        );
        let status = tokio::time::timeout(TIMEOUT, parked_poll)
            .await??
            .expect_err("a superseded poll should fail");
        assert_eq!(status.code(), Code::Aborted);

        let status = client
            .poll_inbound(storage::PollInboundRequest {
                scheduler_id: REQUEST.scheduler_id - 1,
                ..REQUEST
            })
            .await
            .expect_err("a poll of a replaced scheduler should fail");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert!(!shutdown_handle.is_cancelled());
        Ok(())
    }

    /// # Returns
    ///
    /// Every error handler of [`TestGrpcServiceState`], with its service's name.
    fn error_handlers() -> [(&'static str, ErrorHandler); 6] {
        [
            (
                "job orchestration",
                TestGrpcServiceState::job_orchestration_service_error_handler,
            ),
            (
                "task instance management",
                TestGrpcServiceState::task_instance_management_service_error_handler,
            ),
            (
                "inbound queue",
                TestGrpcServiceState::inbound_queue_service_error_handler,
            ),
            (
                "resource group management",
                TestGrpcServiceState::resource_group_management_service_error_handler,
            ),
            (
                "execution manager liveness",
                TestGrpcServiceState::execution_manager_liveness_service_error_handler,
            ),
            (
                "scheduler registration",
                TestGrpcServiceState::scheduler_registration_service_error_handler,
            ),
        ]
    }

    /// # Returns
    ///
    /// A [`TestGrpcServiceState`] over mocks that shuts down through `shutdown_handle`.
    fn create_test_grpc_service(shutdown_handle: ShutdownHandle) -> TestGrpcServiceState {
        create_test_grpc_service_with_db(MockDbConnector::default(), shutdown_handle)
    }

    /// # Returns
    ///
    /// A [`TestGrpcServiceState`] over `db` and mocks that shuts down through `shutdown_handle`.
    fn create_test_grpc_service_with_db(
        db: MockDbConnector,
        shutdown_handle: ShutdownHandle,
    ) -> TestGrpcServiceState {
        let (_inbound_queue_sender_handle, inbound_queue_receiver_handle) = create_inbound_queue();
        let service_state = ServiceState::new(ServiceStateParams {
            db,
            session_id: 0,
            job_cache: JobCache::new(),
            inbound_queue_sender: MockInboundQueueSender,
            inbound_queue_receiver: inbound_queue_receiver_handle,
            task_instance_pool_connector: MockTaskInstancePoolConnector,
            job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
            job_id_allocator_config: JobIdAllocatorConfig::default(),
            job_creation_config: JobCreationConfig::default(),
            shutdown_handle: shutdown_handle.clone(),
            hooks: TestHooks::default(),
            map_store: None,
        });
        GrpcServiceState::new(service_state, shutdown_handle)
    }
}
