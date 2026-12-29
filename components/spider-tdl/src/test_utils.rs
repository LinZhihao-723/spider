//! Test-only construction of task contexts, available with the `test-utils` feature.

use spider_core::job::submission::CompressedJobSubmission;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorValue;
use spider_core::task::TaskContext as CoreTaskContext;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_core::types::io::TaskOutputsError;

use crate::task_context::TaskContext;
use crate::task_context::TaskSubmissionReceiver;

/// Builds [`TaskContext`]s for tests only. Available with the `test-utils` feature.
///
/// Unset fields default to:
///
/// * A random job ID.
/// * Task instance ID 0.
/// * A random resource group ID.
/// * No aggregators that the task can use.
#[derive(Debug)]
pub struct TaskContextBuilder {
    job_id: JobId,
    task_id: TaskId,
    task_instance_id: TaskInstanceId,
    resource_group_id: ResourceGroupId,
    task_graph_outputs: Option<Vec<TaskOutput>>,
    aggregator_values: Vec<(AggregatorId, AggregatorValue)>,
    num_aggregators: u32,
}

impl TaskContextBuilder {
    /// Creates a builder for a context of the task at the given index in the task graph.
    ///
    /// # Returns
    ///
    /// The builder with the default metadata.
    #[must_use]
    pub fn index(task_index: TaskIndex) -> Self {
        Self::new(TaskId::Index(task_index), None)
    }

    /// Creates a builder for a context of the cleanup task.
    ///
    /// # Returns
    ///
    /// The builder with the default metadata.
    #[must_use]
    pub fn cleanup() -> Self {
        Self::new(TaskId::Cleanup, None)
    }

    /// Creates a builder for a context of the commit task.
    ///
    /// # Returns
    ///
    /// The builder with the given task-graph outputs and the default metadata.
    #[must_use]
    pub fn commit(task_graph_outputs: Vec<TaskOutput>) -> Self {
        Self::new(TaskId::Commit, Some(task_graph_outputs))
    }

    /// Creates a builder for a context of the commit task of a job that defines aggregators.
    ///
    /// # Returns
    ///
    /// The builder with the given task-graph outputs, the given final values of the aggregators
    /// that the job defines, and the default metadata.
    #[must_use]
    pub fn commit_with_aggregator_values(
        task_graph_outputs: Vec<TaskOutput>,
        aggregator_values: Vec<(AggregatorId, AggregatorValue)>,
    ) -> Self {
        Self {
            aggregator_values,
            ..Self::commit(task_graph_outputs)
        }
    }

    /// Sets the ID of the job the task belongs to.
    ///
    /// # Returns
    ///
    /// The builder with `job_id` set.
    #[must_use]
    pub const fn job_id(mut self, job_id: JobId) -> Self {
        self.job_id = job_id;
        self
    }

    /// Sets the ID of the task instance.
    ///
    /// # Returns
    ///
    /// The builder with `task_instance_id` set.
    #[must_use]
    pub const fn task_instance_id(mut self, task_instance_id: TaskInstanceId) -> Self {
        self.task_instance_id = task_instance_id;
        self
    }

    /// Sets the ID of the resource group the job belongs to.
    ///
    /// # Returns
    ///
    /// The builder with `resource_group_id` set.
    #[must_use]
    pub const fn resource_group_id(mut self, resource_group_id: ResourceGroupId) -> Self {
        self.resource_group_id = resource_group_id;
        self
    }

    /// Sets the number of aggregators that the task can use, which must be 0 for a commit or
    /// cleanup task.
    ///
    /// # Returns
    ///
    /// The builder with `num_aggregators` set.
    #[must_use]
    pub const fn num_aggregators(mut self, num_aggregators: u32) -> Self {
        self.num_aggregators = num_aggregators;
        self
    }

    /// Builds the task context.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The task context.
    /// * The handle to the context's child job submissions, aggregator updates, and aggregator
    ///   maps.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SerializedTaskOutputs::serialize_with_aggregator_values`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if a commit or cleanup task could use aggregators. Each constructor pairs its task
    /// with the task-graph outputs that [`CoreTaskContext::new`] accepts for it.
    pub fn build(self) -> Result<(TaskContext, ChildJobSubmissionHandle), TaskOutputsError> {
        let serialized_task_graph_outputs = match self.task_graph_outputs {
            Some(task_graph_outputs) => Some(
                SerializedTaskOutputs::serialize_with_aggregator_values(
                    &task_graph_outputs,
                    &self.aggregator_values,
                )?
                .to_raw(),
            ),
            None => None,
        };
        let raw = CoreTaskContext::new(
            self.job_id,
            self.task_id,
            self.task_instance_id,
            self.resource_group_id,
            serialized_task_graph_outputs,
        )
        .and_then(|raw| raw.with_num_aggregators(self.num_aggregators))
        .expect("the builder must pair the task with the outputs and aggregators it accepts");
        let (task_context, submission_receiver) = TaskContext::from_raw(raw);
        Ok((
            task_context,
            ChildJobSubmissionHandle {
                submission_receiver,
            },
        ))
    }

    /// Creates a builder for a context of the given task with the given task-graph outputs.
    ///
    /// # Returns
    ///
    /// The builder with the default metadata.
    fn new(task_id: TaskId, task_graph_outputs: Option<Vec<TaskOutput>>) -> Self {
        Self {
            job_id: JobId::random(),
            task_id,
            task_instance_id: 0,
            resource_group_id: ResourceGroupId::random(),
            task_graph_outputs,
            aggregator_values: Vec::new(),
            num_aggregators: 0,
        }
    }
}

/// Collects the child job submissions, the aggregator updates, and the aggregator maps of a
/// [`TaskContext`] built by [`TaskContextBuilder`], for tests only. Available with the `test-utils`
/// feature.
///
/// Dropping the handle discards what is uncollected and rejects later submissions, updates, and
/// maps.
#[derive(Debug)]
#[must_use = "dropping the handle closes child job submissions and aggregator contributions"]
pub struct ChildJobSubmissionHandle {
    submission_receiver: TaskSubmissionReceiver,
}

impl ChildJobSubmissionHandle {
    /// # Returns
    ///
    /// The ID and the latest value of each aggregator that the task has set so far, in ascending
    /// order of the IDs.
    #[must_use]
    pub fn aggregator_updates(&self) -> Vec<(AggregatorId, AggregatorUpdateValue)> {
        self.submission_receiver
            .aggregator_updates()
            .as_slice()
            .to_vec()
    }

    /// # Returns
    ///
    /// The ID and the latest map of each aggregator that the task has set so far, in ascending
    /// order of the IDs.
    #[must_use]
    pub fn aggregator_maps(&self) -> Vec<(AggregatorId, AggregatorMap)> {
        self.submission_receiver
            .aggregator_maps()
            .iter()
            .map(|(aggregator, map)| (aggregator, map.clone()))
            .collect()
    }

    /// Closes child job submissions, aggregator updates, and aggregator maps, and takes the
    /// collected submissions.
    ///
    /// # Returns
    ///
    /// The child job submissions in submission order.
    #[must_use]
    pub fn take(self) -> Vec<CompressedJobSubmission> {
        self.submission_receiver.take().0
    }
}

#[cfg(test)]
mod tests {
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorValue;
    use spider_core::task::TaskGraph;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::TaskId;
    use spider_core::types::io::TaskGraphInput;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_core::types::io::TaskOutput;

    use super::TaskContextBuilder;

    #[test]
    fn index_context_carries_set_metadata() -> anyhow::Result<()> {
        let job_id = JobId::random();
        let resource_group_id = ResourceGroupId::random();
        let (task_context, _child_job_submission_handle) = TaskContextBuilder::index(3)
            .job_id(job_id)
            .task_instance_id(13)
            .resource_group_id(resource_group_id)
            .build()?;
        assert_eq!(task_context.job_id(), job_id);
        assert_eq!(task_context.task_id(), TaskId::Index(3));
        assert_eq!(task_context.task_instance_id(), 13);
        assert_eq!(task_context.resource_group_id(), resource_group_id);
        assert_eq!(task_context.get_task_graph_outputs()?, None);
        assert_eq!(task_context.get_aggregator_values()?, None);
        Ok(())
    }

    #[test]
    fn cleanup_context_uses_default_metadata() -> anyhow::Result<()> {
        let (task_context, _child_job_submission_handle) = TaskContextBuilder::cleanup().build()?;
        assert_eq!(task_context.task_id(), TaskId::Cleanup);
        assert_eq!(task_context.task_instance_id(), 0);
        assert_eq!(task_context.get_task_graph_outputs()?, None);
        assert_eq!(task_context.get_aggregator_values()?, None);
        Ok(())
    }

    #[test]
    fn commit_context_carries_task_graph_outputs() -> anyhow::Result<()> {
        let task_graph_outputs: Vec<TaskOutput> = vec![vec![1, 2, 3], vec![4, 5, 6]];
        let (task_context, _child_job_submission_handle) =
            TaskContextBuilder::commit(task_graph_outputs.clone()).build()?;
        assert_eq!(task_context.task_id(), TaskId::Commit);
        assert_eq!(
            task_context.get_task_graph_outputs()?,
            Some(task_graph_outputs)
        );
        assert_eq!(task_context.get_aggregator_values()?, Some(Vec::new()));
        Ok(())
    }

    #[test]
    fn commit_context_carries_aggregator_values_behind_outputs() -> anyhow::Result<()> {
        let aggregator_values = vec![
            (AggregatorId::new(2), AggregatorValue::Null),
            (AggregatorId::new(3), AggregatorValue::Int64(-7)),
            (AggregatorId::new(4), AggregatorValue::Float64(0.5)),
            (AggregatorId::new(5), AggregatorValue::Overflow),
        ];
        // The second output is large enough for the outputs to be compressed.
        for task_graph_outputs in [vec![vec![1, 2, 3]], vec![vec![1, 2, 3], vec![7; 4096]]] {
            let (task_context, _child_job_submission_handle) =
                TaskContextBuilder::commit_with_aggregator_values(
                    task_graph_outputs.clone(),
                    aggregator_values.clone(),
                )
                .build()?;
            assert_eq!(
                task_context.get_task_graph_outputs()?,
                Some(task_graph_outputs)
            );
            assert_eq!(
                task_context.get_aggregator_values()?,
                Some(aggregator_values.clone())
            );
        }
        Ok(())
    }

    #[test]
    fn child_job_submissions_are_taken_from_handle() -> anyhow::Result<()> {
        let (task_context, child_job_submission_handle) = TaskContextBuilder::index(0).build()?;
        let task_graph = TaskGraph::default();
        let mut task_graph_inputs = Vec::new();
        for value in [11i32, 22] {
            let mut task_graph_input_builder = TaskGraphInputBuilder::new();
            task_graph_input_builder.append_task_input(&value)?;
            let task_graph_input = task_graph_input_builder.build();
            task_context.create_child_job_submission(&task_graph, &task_graph_input)?;
            task_graph_inputs.push(task_graph_input);
        }
        let compressed_job_submissions = child_job_submission_handle.take();
        assert_eq!(compressed_job_submissions.len(), task_graph_inputs.len());
        for (compressed_job_submission, task_graph_input) in
            compressed_job_submissions.iter().zip(task_graph_inputs)
        {
            assert_eq!(
                TaskGraphInput::from_zstd_compressed_bytes(
                    &compressed_job_submission.compressed_serialized_job_inputs
                )?,
                task_graph_input
            );
        }
        Ok(())
    }
}
