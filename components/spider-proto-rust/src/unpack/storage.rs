//! [`RequestUnpack`] implementations for `storage.proto` requests.

use std::net::IpAddr;
use std::time::Duration;

use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::PairOrder;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_utils::config::Host;
use tonic::Code;

use crate::storage::AddResourceGroupRequest;
use crate::storage::AggregatorPairOrder;
use crate::storage::ExecutionManagerIdRequest;
use crate::storage::HoldTask;
use crate::storage::HoldTaskInstanceRequest;
use crate::storage::JobAggregatorMapRequest;
use crate::storage::JobIdRequest;
use crate::storage::MAX_TASK_HOLD;
use crate::storage::PollInboundRequest;
use crate::storage::PollReadyTasksRequest;
use crate::storage::RegisterExecutionManagerRequest;
use crate::storage::RegisterJobRequest;
use crate::storage::RegisterSchedulerRequest;
use crate::storage::RegisterTaskInstanceRequest;
use crate::storage::ReportTaskFailureRequest;
use crate::storage::ReportTaskSuccessRequest;
use crate::storage::SubmitJobRequest;
use crate::storage::VerifyResourceGroupRequest;
use crate::storage::WaitJobRequest;
use crate::storage::hold_task_instance_request;
use crate::unpack::RequestUnpack;
use crate::unpack::UnpackError;
use crate::unpack::common::unpack_task_id;

/// The unpacked form of [`PollInboundRequest`].
#[derive(Debug, PartialEq, Eq)]
pub struct PollInboundRequestPayload {
    pub scheduler_id: SchedulerId,
    pub session_id: SessionId,
    pub acked_seq: u64,
    pub max_ready: usize,
    pub wait: Duration,
}

/// The unpacked form of [`SubmitJobRequest`].
#[derive(Debug, PartialEq, Eq)]
pub struct SubmitJobRequestPayload {
    /// The resource group that owns the submitted job.
    pub resource_group_id: ResourceGroupId,

    /// The zstd-compressed serialized task graph.
    pub compressed_serialized_task_graph: Vec<u8>,

    /// The zstd-compressed serialized task graph input.
    pub compressed_serialized_task_graph_input: Vec<u8>,

    /// The token that the caller repeats on every retry of the submission.
    pub submission_token: SubmissionToken,

    /// Whether the request is the first attempt of a submission whose token the caller has just
    /// generated.
    pub first_attempt: bool,
}

/// Unpacks [`RegisterJobRequest`] into a tuple containing:
///
/// * The resource group ID.
/// * The zstd-compressed serialized task graph.
/// * The zstd-compressed serialized task graph input.
impl RequestUnpack for RegisterJobRequest {
    type Unpacked = (ResourceGroupId, Vec<u8>, Vec<u8>);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok((
            ResourceGroupId::from(self.resource_group_id),
            self.compressed_serialized_task_graph,
            self.compressed_serialized_task_graph_input,
        ))
    }
}

/// Unpacks [`SubmitJobRequest`] into a [`SubmitJobRequestPayload`], rejecting a submission token
/// that is not exactly [`SubmissionToken::LEN`] bytes long.
impl RequestUnpack for SubmitJobRequest {
    type Unpacked = SubmitJobRequestPayload;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let submission_token = <[u8; SubmissionToken::LEN]>::try_from(
            self.submission_token.as_slice(),
        )
        .map_err(|_| {
            invalid_argument(format!(
                "the submission token must be {} bytes long, got {} bytes",
                SubmissionToken::LEN,
                self.submission_token.len()
            ))
        })?;
        Ok(SubmitJobRequestPayload {
            resource_group_id: ResourceGroupId::from(self.resource_group_id),
            compressed_serialized_task_graph: self.compressed_serialized_task_graph,
            compressed_serialized_task_graph_input: self.compressed_serialized_task_graph_input,
            submission_token: SubmissionToken::from_bytes(submission_token),
            first_attempt: self.first_attempt,
        })
    }
}

/// Unpacks [`JobIdRequest`] into a [`JobId`].
impl RequestUnpack for JobIdRequest {
    type Unpacked = JobId;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok(JobId::from(self.job_id))
    }
}

impl RequestUnpack for WaitJobRequest {
    type Unpacked = (JobId, Duration);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok((
            JobId::from(self.job_id),
            Duration::from_millis(self.wait_ms),
        ))
    }
}

/// Unpacks [`JobAggregatorMapRequest`] into a tuple containing:
///
/// * The job ID.
/// * The aggregator ID.
/// * The valid query.
impl RequestUnpack for JobAggregatorMapRequest {
    type Unpacked = (JobId, AggregatorId, AggregatorMapQuery);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let order = match self.order() {
            AggregatorPairOrder::Unspecified => {
                return Err(invalid_argument(format!(
                    "the order of the pairs is missing or unknown: {}",
                    self.order
                )));
            }
            AggregatorPairOrder::Key => PairOrder::KeyAscending,
            AggregatorPairOrder::ValueDesc => PairOrder::ValueDescending,
        };
        let query = AggregatorMapQuery {
            order,
            limit: self.limit,
            after_key: self.after_key,
            with_num_keys: self.with_num_keys,
        };
        query
            .validate()
            .map_err(|error| invalid_argument(error.to_string()))?;
        Ok((
            JobId::from(self.job_id),
            AggregatorId::new(self.aggregator_id),
            query,
        ))
    }
}

/// Unpacks [`RegisterTaskInstanceRequest`] into a tuple containing:
///
/// * The session ID.
/// * The job ID.
/// * The task ID.
/// * The execution manager ID.
impl RequestUnpack for RegisterTaskInstanceRequest {
    type Unpacked = (SessionId, JobId, TaskId, ExecutionManagerId);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let task_id = unpack_task_id(self.task_id).inspect_err(|error| {
            tracing::error!(
                error = % error.message,
                request = "RegisterTaskInstance",
                em_id = self.execution_manager_id,
                "Failed to unpack request."
            );
        })?;
        Ok((
            self.session_id,
            JobId::from(self.job_id),
            task_id,
            ExecutionManagerId::from(self.execution_manager_id),
        ))
    }
}

impl RequestUnpack for HoldTaskInstanceRequest {
    type Unpacked = (SessionId, JobId, TaskIndex, ExecutionManagerId, Duration);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let invalid = |message: &str| UnpackError {
            code: Code::InvalidArgument,
            message: message.to_owned(),
        };
        let Some(hold_task_instance_request::Request::Hold(HoldTask {
            registration: Some(registration),
            max_wait_ms,
        })) = self.request
        else {
            return Err(invalid("the first request must hold a task"));
        };
        let (session_id, job_id, task_id, em_id) = registration.unpack()?;
        let TaskId::Index(task_index) = task_id else {
            return Err(invalid("only regular tasks can be held"));
        };
        let max_wait = Duration::from_millis(max_wait_ms);
        if max_wait > MAX_TASK_HOLD {
            return Err(invalid("the task would be held for too long"));
        }
        Ok((session_id, job_id, task_index, em_id, max_wait))
    }
}

/// Unpacks [`ReportTaskSuccessRequest`] into a tuple containing:
///
/// * The session ID.
/// * The job ID.
/// * The task ID.
/// * The task instance ID.
/// * The successful task outcome. Regular tasks preserve outputs, child submission order,
///   aggregator updates, and aggregator maps; commit and cleanup tasks must carry none of them.
impl RequestUnpack for ReportTaskSuccessRequest {
    type Unpacked = (SessionId, JobId, TaskId, TaskInstanceId, TaskSuccessOutcome);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let task_id = unpack_task_id(self.task_id).inspect_err(|error| {
            tracing::error!(
                error = % error.message,
                request = "ReportTaskSuccess",
                em_id = self.execution_manager_id,
                task_instance_id = self.task_instance_id,
                "Failed to unpack request."
            );
        })?;

        let outcome = match task_id {
            TaskId::Index(_) => TaskSuccessOutcome::Regular {
                serialized_outputs: self.serialized_outputs,
                children: self.children.into_iter().map(Into::into).collect(),
                serialized_aggregator_updates: self.serialized_aggregator_updates,
                serialized_aggregator_maps: self.serialized_aggregator_maps,
            },
            TaskId::Commit | TaskId::Cleanup
                if self.serialized_outputs.is_empty()
                    && self.children.is_empty()
                    && self.serialized_aggregator_updates.is_empty()
                    && self.serialized_aggregator_maps.is_empty() =>
            {
                TaskSuccessOutcome::Finalizing
            }
            TaskId::Commit | TaskId::Cleanup => {
                return Err(invalid_argument(
                    "termination tasks cannot report outputs, child jobs, aggregator updates, or \
                     aggregator maps"
                        .to_owned(),
                ));
            }
        };

        Ok((
            self.session_id,
            JobId::from(self.job_id),
            task_id,
            self.task_instance_id,
            outcome,
        ))
    }
}

/// Unpacks [`ReportTaskFailureRequest`] into a tuple containing:
///
/// * The session ID.
/// * The job ID.
/// * The task ID.
/// * The task instance ID.
/// * The error message.
impl RequestUnpack for ReportTaskFailureRequest {
    type Unpacked = (SessionId, JobId, TaskId, TaskInstanceId, String);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let task_id = unpack_task_id(self.task_id).inspect_err(|error| {
            tracing::error!(
                error = % error.message,
                request = "ReportTaskFailure",
                em_id = self.execution_manager_id,
                task_instance_id = self.task_instance_id,
                "Failed to unpack request."
            );
        })?;

        Ok((
            self.session_id,
            JobId::from(self.job_id),
            task_id,
            self.task_instance_id,
            self.error_message,
        ))
    }
}

/// Unpacks [`AddResourceGroupRequest`] into external resource group credentials.
impl RequestUnpack for AddResourceGroupRequest {
    type Unpacked = ExternalResourceGroupCredentials;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        self.credentials
            .map(Into::into)
            .ok_or_else(|| invalid_argument("resource group credentials are missing".to_owned()))
    }
}

/// Unpacks [`VerifyResourceGroupRequest`] into a tuple containing:
///
/// * The resource group ID.
/// * The password.
impl RequestUnpack for VerifyResourceGroupRequest {
    type Unpacked = (ResourceGroupId, Vec<u8>);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok((ResourceGroupId::from(self.resource_group_id), self.password))
    }
}

/// Unpacks [`RegisterExecutionManagerRequest`] into a tuple containing:
///
/// * The execution manager's IP address.
/// * The external resource group credentials, if present.
impl RequestUnpack for RegisterExecutionManagerRequest {
    type Unpacked = (IpAddr, Option<ExternalResourceGroupCredentials>);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let ip_address = self
            .ip_address
            .parse::<IpAddr>()
            .map_err(|error| invalid_argument(format!("invalid IP address: {error}")))?;
        let resource_group_credentials = self.resource_group_credentials.map(Into::into);
        Ok((ip_address, resource_group_credentials))
    }
}

/// Unpacks [`ExecutionManagerIdRequest`] into an [`ExecutionManagerId`].
impl RequestUnpack for ExecutionManagerIdRequest {
    type Unpacked = ExecutionManagerId;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok(ExecutionManagerId::from(self.execution_manager_id))
    }
}

/// Unpacks [`RegisterSchedulerRequest`] into the scheduler host and port.
impl RequestUnpack for RegisterSchedulerRequest {
    type Unpacked = (Host, u16);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let host = Host::new(self.host)
            .map_err(|_| invalid_argument("host must not be empty".to_owned()))?;
        let port = u16::try_from(self.port)
            .map_err(|_| invalid_argument(format!("port does not fit in `u16`: {}", self.port)))?;
        Ok((host, port))
    }
}

/// Unpacks [`PollReadyTasksRequest`] into a tuple containing:
///
/// * The maximum number of entries to return.
/// * The maximum duration to block waiting for entries.
impl RequestUnpack for PollReadyTasksRequest {
    type Unpacked = (usize, Duration);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let max_items = usize::try_from(self.max_items).map_err(|_| {
            invalid_argument(format!(
                "max_items does not fit in `usize`: {}",
                self.max_items
            ))
        })?;
        Ok((max_items, Duration::from_millis(self.wait_ms)))
    }
}

/// Unpacks [`PollInboundRequest`] into a [`PollInboundRequestPayload`].
impl RequestUnpack for PollInboundRequest {
    type Unpacked = PollInboundRequestPayload;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        let max_ready = usize::try_from(self.max_ready).map_err(|_| {
            invalid_argument(format!(
                "max_ready does not fit in `usize`: {}",
                self.max_ready
            ))
        })?;
        Ok(PollInboundRequestPayload {
            scheduler_id: SchedulerId::from(self.scheduler_id),
            session_id: self.session_id,
            acked_seq: self.acked_seq,
            max_ready,
            wait: Duration::from_millis(self.wait_ms),
        })
    }
}

/// Builds an [`UnpackError`] carrying [`Code::InvalidArgument`] and the given message.
///
/// # Returns
///
/// An [`UnpackError`] whose [`Code`] is [`Code::InvalidArgument`] and whose message is `message`.
const fn invalid_argument(message: String) -> UnpackError {
    UnpackError {
        code: Code::InvalidArgument,
        message,
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use spider_core::job::submission::ChildJobSubmission;
    use spider_core::job::submission::CompressedJobSubmission;
    use tonic::Status;

    use super::*;
    use crate::common;
    use crate::storage;

    /// Creates a success report with distinct identifiers and the given task result.
    ///
    /// # Returns
    ///
    /// The success report.
    fn success_request(
        task_id: TaskId,
        serialized_outputs: Vec<u8>,
        children: Vec<storage::ChildJobSubmission>,
        serialized_aggregator_updates: Vec<u8>,
        serialized_aggregator_maps: Vec<u8>,
    ) -> ReportTaskSuccessRequest {
        ReportTaskSuccessRequest {
            session_id: 11,
            job_id: 13,
            task_id: Some(common::TaskId::from(task_id)),
            task_instance_id: 17,
            execution_manager_id: 19,
            serialized_outputs,
            children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        }
    }

    #[test]
    fn poll_inbound_request_unpacks_every_field() -> Result<(), Status> {
        let request = PollInboundRequest {
            scheduler_id: 2,
            session_id: 3,
            acked_seq: 5,
            max_ready: 7,
            wait_ms: 11,
        };
        assert_eq!(
            request.unpack()?,
            PollInboundRequestPayload {
                scheduler_id: SchedulerId::from(2),
                session_id: 3,
                acked_seq: 5,
                max_ready: 7,
                wait: Duration::from_millis(11),
            }
        );
        Ok(())
    }

    #[test]
    fn regular_success_unpacks_payloads_and_identifiers() -> Result<(), Status> {
        let children = vec![
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![1, 2],
                    compressed_serialized_job_inputs: vec![3],
                },
                is_continuation: false,
            },
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![4],
                    compressed_serialized_job_inputs: vec![5, 6],
                },
                is_continuation: true,
            },
        ];
        for (outputs, children, updates, maps) in [
            (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            (vec![7, 8], children, vec![9], vec![10, 11]),
        ] {
            let request = success_request(
                TaskId::Index(23),
                outputs.clone(),
                children.clone().into_iter().map(Into::into).collect(),
                updates.clone(),
                maps.clone(),
            );
            assert_eq!(
                request.unpack()?,
                (
                    11,
                    JobId::from(13),
                    TaskId::Index(23),
                    17,
                    TaskSuccessOutcome::Regular {
                        serialized_outputs: outputs,
                        children,
                        serialized_aggregator_updates: updates,
                        serialized_aggregator_maps: maps,
                    },
                )
            );
        }
        Ok(())
    }

    #[test]
    fn finalizing_success_unpacks_empty_report() -> Result<(), Status> {
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            assert_eq!(
                success_request(task_id, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    .unpack()?,
                (
                    11,
                    JobId::from(13),
                    task_id,
                    17,
                    TaskSuccessOutcome::Finalizing
                )
            );
        }
        Ok(())
    }

    #[test]
    fn submit_job_unpacks_a_token_of_exactly_its_length() -> Result<(), Status> {
        let request = |submission_token: Vec<u8>| SubmitJobRequest {
            resource_group_id: 5,
            compressed_serialized_task_graph: vec![1, 2],
            compressed_serialized_task_graph_input: vec![3],
            submission_token,
            first_attempt: true,
        };
        let token_bytes: [u8; SubmissionToken::LEN] = std::array::from_fn(|index| {
            u8::try_from(index).expect("a token's byte index should fit in a byte")
        });
        assert_eq!(
            request(token_bytes.to_vec()).unpack()?,
            SubmitJobRequestPayload {
                resource_group_id: ResourceGroupId::from(5),
                compressed_serialized_task_graph: vec![1, 2],
                compressed_serialized_task_graph_input: vec![3],
                submission_token: SubmissionToken::from_bytes(token_bytes),
                first_attempt: true,
            }
        );
        for len in [0, SubmissionToken::LEN - 1, SubmissionToken::LEN + 1] {
            let error = request(vec![7; len])
                .unpack()
                .expect_err("a token of another length must be rejected");
            assert_eq!(
                Status::from(error).code(),
                Code::InvalidArgument,
                "a token of {len} bytes"
            );
        }
        Ok(())
    }

    #[test]
    fn submit_job_without_the_first_attempt_field_unpacks_as_a_repeat() -> Result<(), Status> {
        let encoded = SubmitJobRequest {
            resource_group_id: 5,
            compressed_serialized_task_graph: vec![1, 2],
            compressed_serialized_task_graph_input: vec![3],
            submission_token: vec![7; SubmissionToken::LEN],
            first_attempt: false,
        }
        .encode_to_vec();
        let request = SubmitJobRequest::decode(encoded.as_slice())
            .map_err(|error| Status::internal(error.to_string()))?;
        assert!(!request.unpack()?.first_attempt);
        Ok(())
    }

    #[test]
    fn finalizing_success_rejects_payloads() {
        let child = storage::ChildJobSubmission {
            compressed_serialized_task_graph: vec![1],
            compressed_serialized_task_graph_input: vec![2],
            is_continuation: false,
        };
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            for (outputs, children, updates, maps) in [
                (vec![3], Vec::new(), Vec::new(), Vec::new()),
                (Vec::new(), vec![child.clone()], Vec::new(), Vec::new()),
                (Vec::new(), Vec::new(), vec![4], Vec::new()),
                (Vec::new(), Vec::new(), Vec::new(), vec![5]),
                (vec![3], vec![child.clone()], vec![4], vec![5]),
            ] {
                let error = success_request(task_id, outputs, children, updates, maps)
                    .unpack()
                    .expect_err("finalizing reports must carry no payloads");
                assert_eq!(Status::from(error).code(), Code::InvalidArgument);
            }
        }
    }

    #[test]
    fn aggregator_map_requests_unpack_only_valid_queries() -> Result<(), Status> {
        let request = JobAggregatorMapRequest {
            job_id: 5,
            aggregator_id: 3,
            order: AggregatorPairOrder::Key.into(),
            limit: None,
            after_key: Some(vec![0, 1]),
            with_num_keys: true,
        };
        assert_eq!(
            request.clone().unpack()?,
            (
                JobId::from(5),
                AggregatorId::new(3),
                AggregatorMapQuery {
                    order: PairOrder::KeyAscending,
                    limit: None,
                    after_key: Some(vec![0, 1]),
                    with_num_keys: true,
                }
            )
        );
        let by_value = JobAggregatorMapRequest {
            order: AggregatorPairOrder::ValueDesc.into(),
            limit: Some(10),
            after_key: None,
            ..request.clone()
        };
        assert_eq!(
            by_value.clone().unpack()?.2.order,
            PairOrder::ValueDescending
        );
        for invalid in [
            JobAggregatorMapRequest {
                order: 0,
                ..request.clone()
            },
            JobAggregatorMapRequest {
                order: 3,
                ..request
            },
            JobAggregatorMapRequest {
                limit: None,
                ..by_value.clone()
            },
            JobAggregatorMapRequest {
                after_key: Some(Vec::new()),
                ..by_value
            },
        ] {
            let error = invalid.unpack().expect_err("the query is invalid");
            assert_eq!(Status::from(error).code(), Code::InvalidArgument);
        }
        Ok(())
    }
}
