//! Compressed job submissions and successful task outcomes.

use serde::Deserialize;
use serde::Serialize;

use crate::types::id::TaskId;

/// The maximum number of child jobs of one job, over all of its tasks' reports.
pub const MAX_CHILDREN_PER_JOB: usize = 1024;

/// The maximum compressed size of the child jobs of one job, over all of its tasks' reports.
pub const MAX_JOB_CHILDREN_SIZE: u64 = 16 * 1024 * 1024;

/// The maximum compressed size of child job submissions from one task.
pub const MAX_TASK_CHILDREN_SIZE: u64 = 16 * 1024 * 1024;

/// The maximum depth of a job in its tree. A root is at depth 0.
pub const MAX_DEPTH: u32 = 8;

/// The maximum number of aggregators that one job can use: its own and those of its ancestors.
pub const MAX_AGGREGATORS_PER_JOB: usize = 1024;

/// The maximum serialized size of the [`AggregatorUpdates`](crate::task::AggregatorUpdates) of one
/// task.
pub const MAX_AGGREGATOR_UPDATES_SIZE: usize = 64 * 1024;

/// The maximum `n` of an [`NthLargest`](crate::task::AggregatorOperation::NthLargest) or an
/// [`NthSmallest`](crate::task::AggregatorOperation::NthSmallest) aggregator.
pub const MAX_NTH: u64 = 1 << 32;

/// The maximum number of ranges that one task can report to an
/// [`NthLargest`](crate::task::AggregatorOperation::NthLargest) or an
/// [`NthSmallest`](crate::task::AggregatorOperation::NthSmallest) aggregator.
pub const MAX_RANGES_PER_CONTRIBUTION: usize = 64;

/// A job submission as submitted: its zstd-compressed serialized task graph and its zstd-compressed
/// serialized job inputs, not validated yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressedJobSubmission {
    pub compressed_serialized_task_graph: Vec<u8>,
    pub compressed_serialized_job_inputs: Vec<u8>,
}

impl CompressedJobSubmission {
    /// # Returns
    ///
    /// The total size of the compressed serialized task graph and job inputs.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.compressed_serialized_task_graph.len() as u64
            + self.compressed_serialized_job_inputs.len() as u64
    }
}

/// A commit or cleanup task reported what only regular tasks can report.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum InvalidFinalizingOutcome {
    #[error("termination tasks cannot submit child jobs")]
    Children,

    #[error("termination tasks cannot update aggregators")]
    AggregatorUpdates,
}

/// The outcome of a successful task execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskSuccessOutcome {
    /// A regular task's wire-format outputs, its child submissions in submission order, and its
    /// serialized [`AggregatorUpdates`](crate::task::AggregatorUpdates), which are empty if there
    /// are none.
    Regular {
        serialized_outputs: Vec<u8>,
        children: Vec<CompressedJobSubmission>,
        serialized_aggregator_updates: Vec<u8>,
    },
    /// A commit or cleanup task's success, without outputs, child submissions, or aggregator
    /// updates.
    Finalizing,
}

impl TaskSuccessOutcome {
    /// Creates a successful task outcome, discarding outputs for commit and cleanup tasks.
    ///
    /// # Returns
    ///
    /// The successful task outcome on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InvalidFinalizingOutcome::Children`] if a commit or cleanup task submits children.
    /// * [`InvalidFinalizingOutcome::AggregatorUpdates`] if a commit or cleanup task updates
    ///   aggregators.
    pub fn new(
        task_id: TaskId,
        serialized_outputs: Vec<u8>,
        children: Vec<CompressedJobSubmission>,
        serialized_aggregator_updates: Vec<u8>,
    ) -> Result<Self, InvalidFinalizingOutcome> {
        match task_id {
            TaskId::Index(_) => Ok(Self::Regular {
                serialized_outputs,
                children,
                serialized_aggregator_updates,
            }),
            TaskId::Commit | TaskId::Cleanup if !children.is_empty() => {
                Err(InvalidFinalizingOutcome::Children)
            }
            TaskId::Commit | TaskId::Cleanup if !serialized_aggregator_updates.is_empty() => {
                Err(InvalidFinalizingOutcome::AggregatorUpdates)
            }
            TaskId::Commit | TaskId::Cleanup => Ok(Self::Finalizing),
        }
    }
}

const _: () = assert!(
    MAX_TASK_CHILDREN_SIZE <= MAX_JOB_CHILDREN_SIZE,
    "one task's children count toward its job's children, so the limit of one task's children \
     should not exceed the job's"
);

#[cfg(test)]
mod tests {
    use super::CompressedJobSubmission;
    use super::InvalidFinalizingOutcome;
    use super::TaskSuccessOutcome;
    use crate::types::id::TaskId;

    #[test]
    fn regular_outcome_preserves_outputs_children_and_aggregator_updates() -> anyhow::Result<()> {
        let children = vec![
            CompressedJobSubmission {
                compressed_serialized_task_graph: vec![1],
                compressed_serialized_job_inputs: vec![2],
            },
            CompressedJobSubmission {
                compressed_serialized_task_graph: vec![3],
                compressed_serialized_job_inputs: vec![4],
            },
        ];
        assert_eq!(
            TaskSuccessOutcome::new(TaskId::Index(0), vec![5], children.clone(), vec![6])?,
            TaskSuccessOutcome::Regular {
                serialized_outputs: vec![5],
                children,
                serialized_aggregator_updates: vec![6],
            },
        );
        Ok(())
    }

    #[test]
    fn finalizing_outcome_discards_outputs() -> anyhow::Result<()> {
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            assert_eq!(
                TaskSuccessOutcome::new(task_id, vec![1, 2], Vec::new(), Vec::new())?,
                TaskSuccessOutcome::Finalizing,
            );
        }
        Ok(())
    }

    #[test]
    fn finalizing_outcome_rejects_children_and_aggregator_updates() {
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            assert_eq!(
                TaskSuccessOutcome::new(task_id, Vec::new(), Vec::new(), vec![1]),
                Err(InvalidFinalizingOutcome::AggregatorUpdates)
            );
            assert_eq!(
                TaskSuccessOutcome::new(
                    task_id,
                    Vec::new(),
                    vec![CompressedJobSubmission {
                        compressed_serialized_task_graph: vec![1],
                        compressed_serialized_job_inputs: vec![2],
                    }],
                    Vec::new(),
                ),
                Err(InvalidFinalizingOutcome::Children)
            );
        }
    }
}
