//! Serializable task execution metadata.

use serde::Deserialize;
use serde::Serialize;

use crate::task::Error;
use crate::types::id::JobId;
use crate::types::id::ResourceGroupId;
use crate::types::id::TaskId;
use crate::types::id::TaskInstanceId;

/// Metadata for one task execution. For a commit task, it includes the job's serialized task-graph
/// outputs and the final values of the aggregators that the job defines.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "UncheckedTaskContext")]
pub struct TaskContext {
    job_id: JobId,
    task_id: TaskId,
    task_instance_id: TaskInstanceId,
    resource_group_id: ResourceGroupId,

    /// The raw [`SerializedTaskOutputs`] for a commit task: the task-graph outputs, together with
    /// the final values of the aggregators that the job defines.
    ///
    /// [`SerializedTaskOutputs`]: crate::types::io::SerializedTaskOutputs
    serialized_task_graph_outputs: Option<Vec<u8>>,

    /// The number of aggregators that a task of the task graph can use, and 0 for a commit or
    /// cleanup task.
    #[serde(skip_serializing_if = "is_zero")]
    num_aggregators: u32,
}

impl TaskContext {
    /// Creates task metadata. For a commit task, `serialized_task_graph_outputs` is a raw
    /// [`SerializedTaskOutputs`]: the task-graph outputs, together with the final values of the
    /// aggregators that the job defines.
    ///
    /// [`SerializedTaskOutputs`]: crate::types::io::SerializedTaskOutputs
    ///
    /// # Returns
    ///
    /// The task metadata on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`Error::InvalidTaskContext`] if task-graph outputs are omitted for a commit task or
    ///   provided for any other task.
    pub fn new(
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        resource_group_id: ResourceGroupId,
        serialized_task_graph_outputs: Option<Vec<u8>>,
    ) -> Result<Self, Error> {
        let is_commit_task = task_id == TaskId::Commit;
        if is_commit_task && serialized_task_graph_outputs.is_none() {
            return Err(Error::InvalidTaskContext(
                "task-graph outputs are required for a commit task but were not provided"
                    .to_owned(),
            ));
        }
        if !is_commit_task && serialized_task_graph_outputs.is_some() {
            return Err(Error::InvalidTaskContext(format!(
                "task-graph outputs are only valid for a commit task, but the current task is \
                 {task_id}"
            )));
        }
        Ok(Self {
            job_id,
            task_id,
            task_instance_id,
            resource_group_id,
            serialized_task_graph_outputs,
            num_aggregators: 0,
        })
    }

    /// Sets the number of aggregators that the task can use, which is 0 in a new context.
    ///
    /// # Returns
    ///
    /// The context with `num_aggregators` set on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`Error::InvalidTaskContext`] if a commit or cleanup task could use aggregators.
    pub fn with_num_aggregators(mut self, num_aggregators: u32) -> Result<Self, Error> {
        if num_aggregators != 0 && !matches!(self.task_id, TaskId::Index(_)) {
            return Err(Error::InvalidTaskContext(format!(
                "only a task of the task graph can use aggregators, but the current task is {}",
                self.task_id
            )));
        }
        self.num_aggregators = num_aggregators;
        Ok(self)
    }

    #[must_use]
    pub const fn job_id(&self) -> JobId {
        self.job_id
    }

    #[must_use]
    pub const fn task_id(&self) -> TaskId {
        self.task_id
    }

    #[must_use]
    pub const fn task_instance_id(&self) -> TaskInstanceId {
        self.task_instance_id
    }

    #[must_use]
    pub const fn resource_group_id(&self) -> ResourceGroupId {
        self.resource_group_id
    }

    #[must_use]
    pub fn serialized_task_graph_outputs(&self) -> Option<&[u8]> {
        self.serialized_task_graph_outputs.as_deref()
    }

    /// # Returns
    ///
    /// The number of aggregators that the task can use. Their IDs start at 0. It is 0 for commit
    /// and cleanup tasks.
    #[must_use]
    pub const fn num_aggregators(&self) -> u32 {
        self.num_aggregators
    }
}

impl TryFrom<UncheckedTaskContext> for TaskContext {
    type Error = Error;

    fn try_from(unchecked: UncheckedTaskContext) -> Result<Self, Self::Error> {
        Self::new(
            unchecked.job_id,
            unchecked.task_id,
            unchecked.task_instance_id,
            unchecked.resource_group_id,
            unchecked.serialized_task_graph_outputs,
        )?
        .with_num_aggregators(unchecked.num_aggregators)
    }
}

/// The fields of a [`TaskContext`] as decoded, before [`TaskContext::new`] and
/// [`TaskContext::with_num_aggregators`] check them.
#[derive(Deserialize)]
struct UncheckedTaskContext {
    job_id: JobId,
    task_id: TaskId,
    task_instance_id: TaskInstanceId,
    resource_group_id: ResourceGroupId,
    serialized_task_graph_outputs: Option<Vec<u8>>,

    #[serde(default)]
    num_aggregators: u32,
}

/// # Returns
///
/// Whether `value` is 0.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "`skip_serializing_if` passes a reference"
)]
const fn is_zero(value: &u32) -> bool {
    *value == 0
}

#[cfg(test)]
mod tests {
    use crate::task::Error;
    use crate::task::TaskContext;
    use crate::types::id::JobId;
    use crate::types::id::ResourceGroupId;
    use crate::types::id::TaskId;

    #[test]
    fn new_rejects_outputs_for_non_commit_task() {
        let result = TaskContext::new(
            JobId::random(),
            TaskId::Index(0),
            1,
            ResourceGroupId::random(),
            Some(Vec::new()),
        );
        assert!(matches!(result, Err(Error::InvalidTaskContext(_))));
    }

    #[test]
    fn new_rejects_missing_outputs_for_commit_task() {
        let result = TaskContext::new(
            JobId::random(),
            TaskId::Commit,
            1,
            ResourceGroupId::random(),
            None,
        );
        assert!(matches!(result, Err(Error::InvalidTaskContext(_))));
    }

    #[test]
    fn only_tasks_of_the_task_graph_can_use_aggregators() -> anyhow::Result<()> {
        for task_id in [TaskId::Index(0), TaskId::Commit, TaskId::Cleanup] {
            let context = TaskContext::new(
                JobId::random(),
                task_id,
                1,
                ResourceGroupId::random(),
                (task_id == TaskId::Commit).then(Vec::new),
            )?;
            assert_eq!(context.num_aggregators(), 0);
            assert!(context.clone().with_num_aggregators(0).is_ok());
            let result = context.with_num_aggregators(3);
            if let TaskId::Index(_) = task_id {
                assert_eq!(result?.num_aggregators(), 3);
            } else {
                assert!(matches!(result, Err(Error::InvalidTaskContext(_))));
            }
        }
        Ok(())
    }

    #[test]
    fn the_number_of_aggregators_is_serialized_only_if_there_are_any() -> anyhow::Result<()> {
        // The leading bytes of msgpack arrays with 5 and 6 entries.
        const ARRAY_OF_5: u8 = 0x95;
        const ARRAY_OF_6: u8 = 0x96;

        let context = TaskContext::new(
            JobId::random(),
            TaskId::Index(0),
            1,
            ResourceGroupId::random(),
            None,
        )?;
        for (num_aggregators, leading_byte) in [(0, ARRAY_OF_5), (7, ARRAY_OF_6)] {
            let context = context.clone().with_num_aggregators(num_aggregators)?;
            let serialized = rmp_serde::to_vec(&context)?;
            assert_eq!(serialized[0], leading_byte);
            let deserialized: TaskContext = rmp_serde::from_slice(&serialized)?;
            assert_eq!(deserialized.num_aggregators(), num_aggregators);
        }
        Ok(())
    }
}
