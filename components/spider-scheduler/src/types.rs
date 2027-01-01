//! The data types the scheduler exchanges with the storage layer and execution managers.

use std::collections::HashMap;
use std::pin::Pin;

use spider_core::task::TaskClass;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
pub use spider_core::types::scheduler::TaskAssignment;
use tokio_stream::Stream;

use crate::error::StorageClientError;

/// A ready task drained from the storage-owned inbound queue.
///
/// The storage client flattens storage's three ready lanes (regular, commit, and cleanup tasks)
/// into this uniform entry, resolving each to its [`TaskId`] so the scheduler core can treat every
/// ready task identically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InboundEntry {
    /// The resource group that owns the job.
    pub resource_group_id: ResourceGroupId,

    /// The job the task belongs to.
    pub job_id: JobId,

    /// The ready task.
    pub task_id: TaskId,

    /// The class of the task, which is always [`TaskClass::Regular`] for a commit or cleanup task.
    pub class: TaskClass,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InboundBatch {
    pub session_id: SessionId,
    pub seq: u64,
    pub terminated_job_ids: Vec<JobId>,
    pub entries: Vec<InboundEntry>,
}

pub type InboundBatchStream =
    Pin<Box<dyn Stream<Item = Result<InboundBatch, StorageClientError>> + Send>>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InboundControl {
    pub session_id: SessionId,
    pub acked_seq: u64,
    pub ready_limit: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadyJobBatch {
    pub resource_group_id: ResourceGroupId,
    pub job_id: JobId,
    pub task_indices: Vec<TaskIndex>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InboundUpdate {
    pub session_id: SessionId,
    pub terminated_job_ids: Vec<JobId>,
    pub finalizations: Vec<InboundEntry>,
    pub control: Vec<InboundEntry>,
    pub ready: Vec<ReadyJobBatch>,
}

impl From<InboundBatch> for InboundUpdate {
    fn from(batch: InboundBatch) -> Self {
        let mut finalizations = Vec::new();
        let mut control = Vec::new();
        let mut ready: Vec<ReadyJobBatch> = Vec::new();
        let mut ready_positions: HashMap<JobId, usize> = HashMap::new();
        for entry in batch.entries {
            let TaskId::Index(task_index) = entry.task_id else {
                finalizations.push(entry);
                continue;
            };
            if entry.class == TaskClass::Control {
                control.push(entry);
                continue;
            }
            let position = *ready_positions.entry(entry.job_id).or_insert_with(|| {
                ready.push(ReadyJobBatch {
                    resource_group_id: entry.resource_group_id,
                    job_id: entry.job_id,
                    task_indices: Vec::new(),
                });
                ready.len() - 1
            });
            ready[position].task_indices.push(task_index);
        }
        for job_batch in &mut ready {
            job_batch.task_indices.sort_unstable();
            job_batch.task_indices.dedup();
        }

        Self {
            session_id: batch.session_id,
            terminated_job_ids: batch.terminated_job_ids,
            finalizations,
            control,
            ready,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inbound_batch_is_split_by_task_kind_and_grouped_by_job() {
        const RG_A: ResourceGroupId = ResourceGroupId::from(1);
        const RG_B: ResourceGroupId = ResourceGroupId::from(2);
        const JOB_A: JobId = JobId::from(10);
        const JOB_B: JobId = JobId::from(11);
        const JOB_C: JobId = JobId::from(12);

        let entry = |resource_group_id, job_id, task_id| -> InboundEntry {
            InboundEntry {
                resource_group_id,
                job_id,
                task_id,
                class: TaskClass::Regular,
            }
        };
        let control_entry = InboundEntry {
            class: TaskClass::Control,
            ..entry(RG_A, JOB_A, TaskId::Index(8))
        };
        let batch = InboundBatch {
            session_id: 3,
            seq: 4,
            terminated_job_ids: vec![JOB_C],
            entries: vec![
                entry(RG_A, JOB_C, TaskId::Cleanup),
                entry(RG_B, JOB_B, TaskId::Index(7)),
                entry(RG_A, JOB_A, TaskId::Index(3)),
                entry(RG_A, JOB_C, TaskId::Commit),
                entry(RG_B, JOB_B, TaskId::Index(5)),
                control_entry,
                entry(RG_A, JOB_A, TaskId::Index(3)),
            ],
        };

        assert_eq!(
            InboundUpdate::from(batch),
            InboundUpdate {
                session_id: 3,
                terminated_job_ids: vec![JOB_C],
                finalizations: vec![
                    entry(RG_A, JOB_C, TaskId::Cleanup),
                    entry(RG_A, JOB_C, TaskId::Commit),
                ],
                control: vec![control_entry],
                ready: vec![
                    ReadyJobBatch {
                        resource_group_id: RG_B,
                        job_id: JOB_B,
                        task_indices: vec![5, 7],
                    },
                    ReadyJobBatch {
                        resource_group_id: RG_A,
                        job_id: JOB_A,
                        task_indices: vec![3],
                    },
                ],
            }
        );
    }
}
