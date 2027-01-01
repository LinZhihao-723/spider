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

/// Which of an execution manager's requests for tasks have ended, which means that it has dealt
/// with their answers or given up on them. The requests are numbered from 1.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestNumbers {
    /// The number of requests so far, which is also the number of the last one.
    pub num_requests: u64,

    /// The requests among these that are under way.
    pub open_requests: Vec<u64>,
}

impl RequestNumbers {
    /// # Returns
    ///
    /// Whether the request with the given number has ended. A request without a number, which is 0,
    /// never does.
    #[must_use]
    pub fn has_ended(&self, request: u64) -> bool {
        (1..=self.num_requests).contains(&request) && !self.open_requests.contains(&request)
    }

    /// Adds what `other` knows, which may be older. A request that has ended stays ended.
    pub fn update(&mut self, other: &Self) {
        self.open_requests
            .retain(|request| !other.has_ended(*request));
        let known = 1..=self.num_requests;
        self.open_requests.extend(
            other
                .open_requests
                .iter()
                .filter(|request| !known.contains(request)),
        );
        self.num_requests = self.num_requests.max(other.num_requests);
    }
}

/// What an execution manager has done with the scheduler's answers so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestProgress {
    pub requests: RequestNumbers,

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

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(num_requests: u64, open_requests: &[u64]) -> RequestNumbers {
        RequestNumbers {
            num_requests,
            open_requests: open_requests.to_vec(),
        }
    }

    #[test]
    fn requests_end_one_by_one_in_any_order() {
        let mut known = RequestNumbers::default();
        for (update, ended) in [
            (numbers(3, &[1, 3]), vec![2]),
            (numbers(4, &[1, 4]), vec![2, 3]),
            (numbers(2, &[1, 2]), vec![2, 3]),
            (numbers(3, &[3]), vec![1, 2, 3]),
            (numbers(6, &[6]), vec![1, 2, 3, 4, 5]),
            (numbers(4, &[4]), vec![1, 2, 3, 4, 5]),
            (RequestNumbers::default(), vec![1, 2, 3, 4, 5]),
            (numbers(6, &[]), vec![1, 2, 3, 4, 5, 6]),
        ] {
            known.update(&update);
            let has_ended: Vec<u64> = (0..10).filter(|n| known.has_ended(*n)).collect();
            assert_eq!(has_ended, ended, "after {update:?}");
        }
        assert_eq!(known, numbers(6, &[]));
    }
}
