//! [`RequestUnpack`] implementations for `scheduler.proto` requests.

use std::time::Duration;

use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::scheduler::RequestNumbers;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignmentRecord;

use crate::scheduler::HeartbeatRequest;
use crate::scheduler::NextTaskRequest;
use crate::scheduler::ShutdownRequest;
use crate::scheduler::TaskAssignmentRecord as ProtoTaskAssignmentRecord;
use crate::unpack::RequestUnpack;
use crate::unpack::UnpackError;

/// The unpacked form of [`NextTaskRequest`].
pub struct NextTaskRequestPayload {
    /// The execution manager requesting a task assignment.
    pub em_id: ExecutionManagerId,

    /// The resource group whose task assignments the execution manager wants to receive, or `None`
    /// to express no preference.
    pub rg_id: Option<ResourceGroupId>,

    /// The number of tasks that the execution manager runs concurrently.
    pub num_executors: usize,

    /// The maximum duration to wait for an assignment.
    pub wait_time: Duration,

    /// What the execution manager has done with the answers to its requests so far.
    pub progress: RequestProgress,

    pub is_ahead: bool,

    /// Whether the execution manager takes only control tasks.
    pub is_control_only: bool,
}

/// Unpacks [`NextTaskRequest`] into a [`NextTaskRequestPayload`].
impl RequestUnpack for NextTaskRequest {
    type Unpacked = NextTaskRequestPayload;

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok(NextTaskRequestPayload {
            em_id: ExecutionManagerId::from(self.execution_manager_id),
            rg_id: self.resource_group_id.map(ResourceGroupId::from),
            num_executors: unpack_num_executors(self.num_executors),
            wait_time: Duration::from_millis(self.wait_time_ms),
            progress: RequestProgress {
                requests: RequestNumbers {
                    num_requests: self.num_requests,
                    open_requests: self.open_requests,
                },
                prev_assignments: self
                    .prev_assignments
                    .into_iter()
                    .map(ProtoTaskAssignmentRecord::into)
                    .collect(),
            },
            is_ahead: self.is_ahead,
            is_control_only: self.is_control_only,
        })
    }
}

/// Unpacks [`HeartbeatRequest`] into a tuple containing:
///
/// * The execution manager ID.
/// * The number of tasks that the execution manager runs concurrently.
/// * What the execution manager has done with the answers to its requests so far.
impl RequestUnpack for HeartbeatRequest {
    type Unpacked = (ExecutionManagerId, usize, RequestProgress);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok((
            ExecutionManagerId::from(self.execution_manager_id),
            unpack_num_executors(self.num_executors),
            RequestProgress {
                requests: RequestNumbers {
                    num_requests: self.num_requests,
                    open_requests: self.open_requests,
                },
                prev_assignments: self
                    .prev_assignments
                    .into_iter()
                    .map(ProtoTaskAssignmentRecord::into)
                    .collect(),
            },
        ))
    }
}

/// Unpacks [`ShutdownRequest`] into a tuple containing:
///
/// * The execution manager ID.
/// * The previously consumed assignment records.
impl RequestUnpack for ShutdownRequest {
    type Unpacked = (ExecutionManagerId, Vec<TaskAssignmentRecord>);

    fn unpack(self) -> Result<Self::Unpacked, UnpackError> {
        Ok((
            ExecutionManagerId::from(self.execution_manager_id),
            self.prev_assignments
                .into_iter()
                .map(ProtoTaskAssignmentRecord::into)
                .collect(),
        ))
    }
}

fn unpack_num_executors(num_executors: Option<u32>) -> usize {
    num_executors
        .and_then(|num_executors| usize::try_from(num_executors).ok())
        .unwrap_or(1)
        .max(1)
}

#[cfg(test)]
mod tests {
    use spider_core::types::id::SchedulerId;
    use spider_core::types::id::TaskAssignmentId;

    use super::*;

    const EM_ID: u64 = 3;
    const WAIT_TIME_MS: u64 = 250;

    #[test]
    fn next_task_request_unpacks_resource_group() {
        const RESOURCE_GROUP_ID: u64 = 11;
        let request = NextTaskRequest {
            execution_manager_id: EM_ID,
            prev_assignments: vec![ProtoTaskAssignmentRecord { id: 5, from: 9 }],
            wait_time_ms: WAIT_TIME_MS,
            resource_group_id: Some(RESOURCE_GROUP_ID),
            is_ahead: true,
            is_control_only: true,
            num_requests: 4,
            open_requests: vec![2, 4],
            num_executors: Some(6),
        };

        let payload = request.unpack().expect("the request should unpack");

        assert_eq!(payload.em_id, ExecutionManagerId::from(EM_ID));
        assert_eq!(
            payload.progress,
            RequestProgress {
                requests: RequestNumbers {
                    num_requests: 4,
                    open_requests: vec![2, 4],
                },
                prev_assignments: vec![TaskAssignmentRecord::new(
                    TaskAssignmentId::from(5),
                    SchedulerId::from(9)
                )],
            }
        );
        assert_eq!(
            payload.rg_id,
            Some(ResourceGroupId::from(RESOURCE_GROUP_ID))
        );
        assert_eq!(payload.num_executors, 6);
        assert!(payload.is_ahead);
        assert!(payload.is_control_only);
        assert_eq!(payload.wait_time, Duration::from_millis(WAIT_TIME_MS));
    }

    #[test]
    fn next_task_request_unpacks_absent_resource_group() {
        let request = NextTaskRequest {
            execution_manager_id: EM_ID,
            prev_assignments: Vec::new(),
            wait_time_ms: WAIT_TIME_MS,
            resource_group_id: None,
            is_ahead: false,
            is_control_only: false,
            num_requests: 0,
            open_requests: Vec::new(),
            num_executors: None,
        };

        let payload = request.unpack().expect("the request should unpack");

        assert_eq!(payload.em_id, ExecutionManagerId::from(EM_ID));
        assert_eq!(payload.progress, RequestProgress::default());
        assert_eq!(payload.rg_id, None);
        assert_eq!(payload.num_executors, 1);
        assert!(!payload.is_ahead);
        assert!(!payload.is_control_only);
        assert_eq!(payload.wait_time, Duration::from_millis(WAIT_TIME_MS));
    }
}
