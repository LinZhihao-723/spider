use spider_utils::config::Host;

use crate::task::TaskClass;
use crate::types::id::JobId;
use crate::types::id::ResourceGroupId;
use crate::types::id::SchedulerId;
use crate::types::id::SessionId;
use crate::types::id::TaskAssignmentId;
use crate::types::id::TaskId;

/// The currently registered scheduler endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredScheduler {
    pub id: SchedulerId,
    pub host: Host,
    pub port: u16,
}

/// A task placement decision written by the scheduler core to the dispatching queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskAssignment {
    /// The unique ID of the task assignment.
    pub id: TaskAssignmentId,

    /// The resource group that owns the job.
    pub resource_group_id: ResourceGroupId,

    /// The job the task belongs to.
    pub job_id: JobId,

    /// The task to dispatch.
    pub task_id: TaskId,

    /// The scheduler's view of storage's session when the assignment was produced.
    pub session_id: SessionId,

    /// The class of the task, which is always [`TaskClass::Regular`] for a commit or cleanup task.
    pub class: TaskClass,
}

/// A record of a task assignment previously produced by the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskAssignmentRecord {
    /// The unique ID of the task assignment.
    pub id: TaskAssignmentId,

    /// The scheduler where the record was issued from.
    pub from: SchedulerId,
}

impl TaskAssignmentRecord {
    #[must_use]
    pub const fn new(id: TaskAssignmentId, from: SchedulerId) -> Self {
        Self { id, from }
    }
}

/// What an execution manager has done with the scheduler's answers so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestProgress {
    /// The number of requests for tasks whose answers the execution manager has dealt with or
    /// given up on. At most one more is under way.
    pub num_ended_requests: u64,

    /// The assignments the execution manager has consumed, which may have been reported before.
    pub prev_assignments: Vec<TaskAssignmentRecord>,
}

/// A task assignment handed to the execution manager by the scheduler.
///
/// The execution manager pins `task_assignment.session_id` on every subsequent storage call for the
/// attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerResponse {
    /// The task placement decision produced by the scheduler.
    pub task_assignment: TaskAssignment,

    /// The scheduler that produced the assignment.
    pub scheduler_id: SchedulerId,
}
