//! Task execution metadata, and what a task submits besides its outputs.

use std::sync::Arc;
use std::sync::Mutex;

use spider_core::job::submission::ChildJobSubmission;
use spider_core::job::submission::CompressedJobSubmission;
use spider_core::job::submission::MAX_CHILDREN_PER_JOB;
use spider_core::job::submission::MAX_TASK_CHILDREN_SIZE;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorMaps;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::TaskContext as CoreTaskContext;
use spider_core::task::TaskGraph;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskOutput;

use crate::error::TdlError;

/// Runtime context for a task execution. Clones share child job submissions, aggregator updates, and
/// aggregator maps.
#[derive(Debug, Clone)]
pub struct TaskContext {
    raw: CoreTaskContext,
    submission_sender: TaskSubmissionSender,
}

impl TaskContext {
    #[must_use]
    pub const fn job_id(&self) -> JobId {
        self.raw.job_id()
    }

    #[must_use]
    pub const fn task_id(&self) -> TaskId {
        self.raw.task_id()
    }

    #[must_use]
    pub const fn task_instance_id(&self) -> TaskInstanceId {
        self.raw.task_instance_id()
    }

    #[must_use]
    pub const fn resource_group_id(&self) -> ResourceGroupId {
        self.raw.resource_group_id()
    }

    /// # Returns
    ///
    /// The number of aggregators that this task can use. Their IDs start at 0. It is 0 for commit
    /// and cleanup tasks.
    #[must_use]
    pub const fn num_aggregators(&self) -> u32 {
        self.raw.num_aggregators()
    }

    /// Creates an empty task graph for a child of this job, whose own aggregators are numbered
    /// after those that this job can use.
    ///
    /// # Returns
    ///
    /// The task graph with optional termination tasks on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if this is a commit or cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraph::new_child`]'s errors, as [`TdlError::ExecutionError`].
    pub fn new_child_task_graph(
        &self,
        commit_task: Option<TerminationTaskDescriptor>,
        cleanup_task: Option<TerminationTaskDescriptor>,
    ) -> Result<TaskGraph, TdlError> {
        if !matches!(self.task_id(), TaskId::Index(_)) {
            return Err(TdlError::InvalidTaskContext(
                "termination tasks cannot submit child jobs".to_owned(),
            ));
        }
        TaskGraph::new_child(
            AggregatorId::new(self.num_aggregators()),
            commit_task,
            cleanup_task,
        )
        .map_err(|e| TdlError::ExecutionError(e.to_string()))
    }

    /// Creates a child job submission to be processed if this task succeeds.
    ///
    /// A submission that would exceed the child count or size limit is rejected with an error and
    /// leaves previously accepted submissions intact.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if this is a commit or cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskSubmissionSender::send_child_job`]'s errors.
    pub fn create_child_job_submission(
        &self,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<(), TdlError> {
        if !matches!(self.task_id(), TaskId::Index(_)) {
            return Err(TdlError::InvalidTaskContext(
                "termination tasks cannot submit child jobs".to_owned(),
            ));
        }
        self.submission_sender
            .send_child_job(task_graph, task_graph_input, false)
    }

    /// Creates the submission of this job's continuation, to be processed if this task succeeds.
    /// The continuation is a child job that does the rest of this job's work: its result becomes
    /// this job's result in place of this job's outputs. A job has at most one, over all of its
    /// tasks, and it counts toward the limits of child jobs.
    ///
    /// The continuation starts once all other children of the job have succeeded, or at once if
    /// there are none. Its tasks can read the results of the other children with an input of the
    /// type [`TaskGraph::stage_result`].
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if this is a commit or cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskSubmissionSender::send_child_job`]'s errors.
    pub fn create_continuation_submission(
        &self,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
    ) -> Result<(), TdlError> {
        if !matches!(self.task_id(), TaskId::Index(_)) {
            return Err(TdlError::InvalidTaskContext(
                "termination tasks cannot submit child jobs".to_owned(),
            ));
        }
        self.submission_sender
            .send_child_job(task_graph, task_graph_input, true)
    }

    /// Sets the value that this task contributes to `aggregator` if it succeeds. It replaces the
    /// value of an earlier call for the same aggregator. The two are never combined.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if this is a commit or cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::check_aggregator`]'s errors.
    /// * [`TaskSubmissionSender::set_aggregator_update`]'s errors.
    pub fn set_aggregator_update(
        &self,
        aggregator: AggregatorId,
        value: impl Into<AggregatorUpdateValue>,
    ) -> Result<(), TdlError> {
        if !matches!(self.task_id(), TaskId::Index(_)) {
            return Err(TdlError::InvalidTaskContext(
                "termination tasks cannot update aggregators".to_owned(),
            ));
        }
        self.check_aggregator(aggregator)?;
        self.submission_sender
            .set_aggregator_update(aggregator, value.into())
    }

    /// Sets the map that this task adds to `aggregator` if it succeeds. It replaces the map of an
    /// earlier call for the same aggregator. The two are never combined.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if this is a commit or cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::check_aggregator`]'s errors.
    /// * [`TaskSubmissionSender::set_aggregator_map`]'s errors.
    pub fn set_aggregator_map(
        &self,
        aggregator: AggregatorId,
        map: AggregatorMap,
    ) -> Result<(), TdlError> {
        if !matches!(self.task_id(), TaskId::Index(_)) {
            return Err(TdlError::InvalidTaskContext(
                "termination tasks cannot add maps to aggregators".to_owned(),
            ));
        }
        self.check_aggregator(aggregator)?;
        self.submission_sender.set_aggregator_map(aggregator, map)
    }

    /// Deserializes the job's task-graph outputs carried by this context.
    ///
    /// # Returns
    ///
    /// The job's task-graph outputs (if any) or `None` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SerializedTaskOutputs::deserialize_from_raw`]'s errors, as
    ///   [`TdlError::DeserializationError`].
    pub fn get_task_graph_outputs(&self) -> Result<Option<Vec<TaskOutput>>, TdlError> {
        match self.raw.serialized_task_graph_outputs() {
            Some(bytes) => {
                let task_graph_outputs = SerializedTaskOutputs::deserialize_from_raw(bytes)
                    .map_err(|e| TdlError::DeserializationError(e.to_string()))?;
                Ok(Some(task_graph_outputs))
            }
            None => Ok(None),
        }
    }

    /// Deserializes the final values of the aggregators that the job defines, carried by this
    /// context. The aggregators of the job's ancestors aren't final yet, and are left out.
    ///
    /// # Returns
    ///
    /// The ID and the final value of each aggregator that the job defines, in ascending order of
    /// the IDs, or `None` if this isn't a commit task, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SerializedTaskOutputs::deserialize_aggregator_values_from_raw`]'s errors, as
    ///   [`TdlError::DeserializationError`].
    pub fn get_aggregator_values(
        &self,
    ) -> Result<Option<Vec<(AggregatorId, AggregatorValue)>>, TdlError> {
        match self.raw.serialized_task_graph_outputs() {
            Some(bytes) => {
                let aggregator_values =
                    SerializedTaskOutputs::deserialize_aggregator_values_from_raw(bytes)
                        .map_err(|e| TdlError::DeserializationError(e.to_string()))?;
                Ok(Some(aggregator_values))
            }
            None => Ok(None),
        }
    }

    /// Pairs task metadata with a new submission sender and receiver.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The task context.
    /// * The receiver for the context's child job submissions, aggregator updates, and aggregator
    ///   maps.
    pub(crate) fn from_raw(raw: CoreTaskContext) -> (Self, TaskSubmissionReceiver) {
        let submissions = Arc::new(Mutex::new(TaskSubmissions::Collecting {
            children: Vec::new(),
            compressed_size: 0,
            aggregator_updates: AggregatorUpdates::default(),
            aggregator_maps: AggregatorMaps::default(),
        }));
        let context = Self {
            raw,
            submission_sender: TaskSubmissionSender {
                submissions: Arc::clone(&submissions),
            },
        };
        (context, TaskSubmissionReceiver { submissions })
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::UnknownAggregator`] if the task can't use `aggregator`.
    const fn check_aggregator(&self, aggregator: AggregatorId) -> Result<(), TdlError> {
        let num_aggregators = self.num_aggregators();
        if aggregator.get() >= num_aggregators {
            return Err(TdlError::UnknownAggregator {
                aggregator,
                num_aggregators,
            });
        }
        Ok(())
    }
}

/// Receives the child job submissions, the aggregator updates, and the aggregator maps of one task
/// context and its clones.
///
/// Dropping the receiver discards what is uncollected and closes the sender.
#[derive(Debug)]
#[must_use = "dropping the receiver closes child job submissions and aggregator contributions"]
pub(crate) struct TaskSubmissionReceiver {
    submissions: Arc<Mutex<TaskSubmissions>>,
}

impl TaskSubmissionReceiver {
    /// Closes the sender and takes what was collected.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The child job submissions in submission order.
    /// * The aggregator updates.
    /// * The aggregator maps.
    #[must_use]
    pub(crate) fn take(self) -> (Vec<ChildJobSubmission>, AggregatorUpdates, AggregatorMaps) {
        match self.close() {
            TaskSubmissions::Collecting {
                children,
                aggregator_updates,
                aggregator_maps,
                ..
            } => (children, aggregator_updates, aggregator_maps),
            TaskSubmissions::Closed => (
                Vec::new(),
                AggregatorUpdates::default(),
                AggregatorMaps::default(),
            ),
        }
    }

    /// # Returns
    ///
    /// The aggregator updates collected so far.
    ///
    /// # Panics
    ///
    /// Panics if the submission lock is poisoned.
    #[cfg(any(test, feature = "test-utils"))]
    #[must_use]
    pub(crate) fn aggregator_updates(&self) -> AggregatorUpdates {
        match &*self
            .submissions
            .lock()
            .expect("submission lock must not be poisoned")
        {
            TaskSubmissions::Collecting {
                aggregator_updates, ..
            } => aggregator_updates.clone(),
            TaskSubmissions::Closed => AggregatorUpdates::default(),
        }
    }

    /// # Returns
    ///
    /// The aggregator maps collected so far.
    ///
    /// # Panics
    ///
    /// Panics if the submission lock is poisoned.
    #[cfg(any(test, feature = "test-utils"))]
    #[must_use]
    pub(crate) fn aggregator_maps(&self) -> AggregatorMaps {
        match &*self
            .submissions
            .lock()
            .expect("submission lock must not be poisoned")
        {
            TaskSubmissions::Collecting {
                aggregator_maps, ..
            } => aggregator_maps.clone(),
            TaskSubmissions::Closed => AggregatorMaps::default(),
        }
    }

    /// Closes the sender and removes what is pending under the same lock.
    ///
    /// # Returns
    ///
    /// The submission state before closing.
    fn close(&self) -> TaskSubmissions {
        let mut submissions = self
            .submissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::replace(&mut *submissions, TaskSubmissions::Closed)
    }
}

impl Drop for TaskSubmissionReceiver {
    fn drop(&mut self) {
        drop(self.close());
    }
}

/// What is buffered for a task besides its outputs, and the state of the collection.
#[derive(Debug)]
enum TaskSubmissions {
    Collecting {
        children: Vec<ChildJobSubmission>,
        compressed_size: u64,
        aggregator_updates: AggregatorUpdates,
        aggregator_maps: AggregatorMaps,
    },
    Closed,
}

/// Sends child job submissions, aggregator updates, and aggregator maps to the paired receiver.
#[derive(Debug, Clone)]
struct TaskSubmissionSender {
    submissions: Arc<Mutex<TaskSubmissions>>,
}

impl TaskSubmissionSender {
    /// Compresses and appends a child job submission, which is the job's continuation if
    /// `is_continuation`.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if the receiver has closed.
    /// * [`TdlError::StageResultOutsideContinuation`] if the submission isn't a continuation, but a
    ///   task of it reads the stage result.
    /// * [`TdlError::ContinuationAlreadySubmitted`] if this is a second continuation.
    /// * [`TdlError::ChildJobSubmissionLimitExceeded`] if the submission would exceed the child
    ///   count or compressed size limit.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraph::to_zstd_compressed_json`]'s errors, as [`TdlError::SerializationError`].
    /// * [`TaskGraphInput::to_zstd_compressed_bytes`]'s errors, as
    ///   [`TdlError::SerializationError`].
    ///
    /// # Panics
    ///
    /// Panics if the submission lock is poisoned.
    fn send_child_job(
        &self,
        task_graph: &TaskGraph,
        task_graph_input: &TaskGraphInput,
        is_continuation: bool,
    ) -> Result<(), TdlError> {
        if !is_continuation && task_graph.reads_stage_result() {
            return Err(TdlError::StageResultOutsideContinuation);
        }
        let submission = ChildJobSubmission {
            job: CompressedJobSubmission {
                compressed_serialized_task_graph: task_graph
                    .to_zstd_compressed_json()
                    .map_err(|e| TdlError::SerializationError(e.to_string()))?,
                compressed_serialized_job_inputs: task_graph_input
                    .to_zstd_compressed_bytes()
                    .map_err(|e| TdlError::SerializationError(e.to_string()))?,
            },
            is_continuation,
        };
        let mut submissions = self
            .submissions
            .lock()
            .expect("submission lock must not be poisoned");
        let TaskSubmissions::Collecting {
            children,
            compressed_size,
            ..
        } = &mut *submissions
        else {
            return Err(TdlError::InvalidTaskContext(
                "child job submissions are closed".to_owned(),
            ));
        };
        if is_continuation && children.iter().any(|child| child.is_continuation) {
            return Err(TdlError::ContinuationAlreadySubmitted);
        }
        let next_size = compressed_size.saturating_add(submission.size());
        if children.len() >= MAX_CHILDREN_PER_JOB || next_size > MAX_TASK_CHILDREN_SIZE {
            return Err(TdlError::ChildJobSubmissionLimitExceeded {
                count_limit: MAX_CHILDREN_PER_JOB,
                size_limit: MAX_TASK_CHILDREN_SIZE,
            });
        }
        *compressed_size = next_size;
        children.push(submission);
        drop(submissions);
        Ok(())
    }

    /// Sets the update of `aggregator` to `value`, in place of an earlier one.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if the receiver has closed.
    ///
    /// # Panics
    ///
    /// Panics if the submission lock is poisoned.
    fn set_aggregator_update(
        &self,
        aggregator: AggregatorId,
        value: AggregatorUpdateValue,
    ) -> Result<(), TdlError> {
        let mut submissions = self
            .submissions
            .lock()
            .expect("submission lock must not be poisoned");
        let TaskSubmissions::Collecting {
            aggregator_updates, ..
        } = &mut *submissions
        else {
            return Err(TdlError::InvalidTaskContext(
                "aggregator updates are closed".to_owned(),
            ));
        };
        aggregator_updates.set(aggregator, value);
        drop(submissions);
        Ok(())
    }

    /// Sets the map of `aggregator` to `map`, in place of an earlier one.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::InvalidTaskContext`] if the receiver has closed.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`AggregatorMaps::set`]'s errors, as [`TdlError::InvalidAggregatorMap`].
    ///
    /// # Panics
    ///
    /// Panics if the submission lock is poisoned.
    fn set_aggregator_map(
        &self,
        aggregator: AggregatorId,
        map: AggregatorMap,
    ) -> Result<(), TdlError> {
        let mut submissions = self
            .submissions
            .lock()
            .expect("submission lock must not be poisoned");
        let TaskSubmissions::Collecting {
            aggregator_maps, ..
        } = &mut *submissions
        else {
            return Err(TdlError::InvalidTaskContext(
                "aggregator maps are closed".to_owned(),
            ));
        };
        aggregator_maps.set(aggregator, map)?;
        drop(submissions);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use spider_core::job::submission::MAX_AGGREGATOR_MAPS_SIZE;
    use spider_core::job::submission::MAX_CHILDREN_PER_JOB;
    use spider_core::job::submission::MAX_TASK_CHILDREN_SIZE;
    use spider_core::task::AggregatorDescriptor;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorMap;
    use spider_core::task::AggregatorMapError;
    use spider_core::task::AggregatorOperation;
    use spider_core::task::AggregatorUpdateValue;
    use spider_core::task::AggregatorValueType;
    use spider_core::task::TaskContext as CoreTaskContext;
    use spider_core::task::TaskGraph;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::TaskId;
    use spider_core::types::io::SerializedTaskOutputs;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_core::types::io::TaskOutput;

    use super::TaskContext;
    use super::TaskSubmissionReceiver;
    use super::TaskSubmissions;
    use crate::error::TdlError;
    use crate::test_utils::TaskContextBuilder;

    /// Serializes the given task outputs into their raw wire buffer for constructing a
    /// [`TaskContext`].
    ///
    /// # Returns
    ///
    /// The raw serialized task-outputs buffer.
    ///
    /// # Panics
    ///
    /// Panics if [`SerializedTaskOutputs::serialize_with_size_hint`] returns an error.
    fn serialize_outputs(outputs: &[TaskOutput]) -> Vec<u8> {
        SerializedTaskOutputs::serialize_with_size_hint(outputs)
            .expect("task outputs must serialize")
            .to_raw()
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * A context with valid metadata for the given task kind.
    /// * The receiver for its child job submissions and aggregator updates.
    ///
    /// # Panics
    ///
    /// Panics if the task context cannot be constructed.
    fn create_context(task_id: TaskId) -> (TaskContext, TaskSubmissionReceiver) {
        let raw = CoreTaskContext::new(
            JobId::random(),
            task_id,
            13,
            ResourceGroupId::random(),
            (task_id == TaskId::Commit).then(|| serialize_outputs(&[])),
        )
        .expect("task context metadata must be valid");
        TaskContext::from_raw(raw)
    }

    /// # Returns
    ///
    /// A task graph containing one task with one integer input.
    ///
    /// # Panics
    ///
    /// Panics if the task descriptor is invalid.
    fn create_child_graph() -> TaskGraph {
        use spider_core::task::DataTypeDescriptor;
        use spider_core::task::TaskDescriptor;
        use spider_core::task::TdlContext;
        use spider_core::task::ValueTypeDescriptor;

        let mut graph = TaskGraph::default();
        graph
            .insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: "test_pkg".to_owned(),
                    task_func: "child".to_owned(),
                },
                execution_policy: None,
                inputs: vec![DataTypeDescriptor::Value(ValueTypeDescriptor::int32())],
                outputs: Vec::new(),
                input_sources: None,
                wait_for: Vec::new(),
            })
            .expect("child task descriptor must be valid");
        graph
    }

    #[test]
    fn a_child_task_graph_continues_the_aggregator_ids_of_its_parent() -> anyhow::Result<()> {
        for num_aggregators in [0, 3] {
            let (ctx, _handle) = TaskContextBuilder::index(0)
                .num_aggregators(num_aggregators)
                .build()?;
            assert_eq!(ctx.num_aggregators(), num_aggregators);
            let mut graph = ctx.new_child_task_graph(None, None)?;
            assert_eq!(
                graph.get_first_aggregator_id(),
                AggregatorId::new(num_aggregators)
            );
            assert_eq!(
                graph.insert_aggregator(AggregatorDescriptor {
                    operation: AggregatorOperation::Sum,
                    value_type: AggregatorValueType::Int64,
                })?,
                AggregatorId::new(num_aggregators)
            );
        }
        Ok(())
    }

    #[test]
    fn a_termination_task_cannot_create_a_child_task_graph() {
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            let (ctx, _receiver) = create_context(task_id);
            assert_eq!(ctx.num_aggregators(), 0);
            assert!(matches!(
                ctx.new_child_task_graph(None, None),
                Err(TdlError::InvalidTaskContext(_))
            ));
        }
    }

    #[test]
    fn the_latest_update_of_an_aggregator_wins_whatever_its_value() -> anyhow::Result<()> {
        let (ctx, handle) = TaskContextBuilder::index(0).num_aggregators(5).build()?;
        let clone = ctx.clone();
        assert_eq!(handle.aggregator_updates(), []);
        ctx.set_aggregator_update(AggregatorId::new(4), 7)?;
        ctx.set_aggregator_update(AggregatorId::new(4), 3)?;
        clone.set_aggregator_update(AggregatorId::new(4), 5)?;
        ctx.set_aggregator_update(AggregatorId::new(2), 1.5)?;
        ctx.set_aggregator_update(AggregatorId::new(2), None::<f64>)?;
        ctx.set_aggregator_update(AggregatorId::new(0), None::<i64>)?;
        ctx.set_aggregator_update(AggregatorId::new(0), Some(i64::MIN))?;
        assert_eq!(
            handle.aggregator_updates(),
            [
                (AggregatorId::new(0), AggregatorUpdateValue::Int64(i64::MIN)),
                (AggregatorId::new(2), AggregatorUpdateValue::Null),
                (AggregatorId::new(4), AggregatorUpdateValue::Int64(5)),
            ]
        );
        assert_eq!(handle.take(), Vec::new());
        assert_eq!(
            clone.set_aggregator_update(AggregatorId::new(4), 1),
            Err(TdlError::InvalidTaskContext(
                "aggregator updates are closed".to_owned()
            ))
        );
        Ok(())
    }

    #[test]
    fn clones_of_a_context_in_several_threads_share_the_updates() -> anyhow::Result<()> {
        const NUM_THREADS: u32 = 8;
        const NUM_ROUNDS: i64 = 2000;
        const SHARED: AggregatorId = AggregatorId::new(NUM_THREADS);

        let (ctx, handle) = TaskContextBuilder::index(0)
            .num_aggregators(NUM_THREADS + 1)
            .build()?;
        std::thread::scope(|scope| {
            for thread in 0..NUM_THREADS {
                let ctx = ctx.clone();
                scope.spawn(move || {
                    for round in 1..=NUM_ROUNDS {
                        ctx.set_aggregator_update(AggregatorId::new(thread), round)
                            .expect("the update should be accepted");
                        ctx.set_aggregator_update(SHARED, i64::from(thread) * NUM_ROUNDS + round)
                            .expect("the update should be accepted");
                    }
                });
            }
        });
        let updates = handle.aggregator_updates();
        let (last, own) = updates
            .split_last()
            .expect("the threads should have set updates");
        let expected: Vec<_> = (0..NUM_THREADS)
            .map(|thread| {
                (
                    AggregatorId::new(thread),
                    AggregatorUpdateValue::Int64(NUM_ROUNDS),
                )
            })
            .collect();
        assert_eq!(own, expected);
        // The last call is the last one of some thread.
        let (SHARED, AggregatorUpdateValue::Int64(value)) = *last else {
            panic!("unexpected update {last:?}");
        };
        assert_eq!(value % NUM_ROUNDS, 0);

        ctx.set_aggregator_update(SHARED, None::<i64>)?;
        assert_eq!(
            handle.aggregator_updates().last(),
            Some(&(SHARED, AggregatorUpdateValue::Null))
        );
        Ok(())
    }

    #[test]
    fn updates_that_the_task_cannot_make_fail_in_the_call() -> anyhow::Result<()> {
        for num_aggregators in [0, 3] {
            let (ctx, handle) = TaskContextBuilder::index(0)
                .num_aggregators(num_aggregators)
                .build()?;
            for raw_id in [num_aggregators, u32::MAX] {
                let aggregator = AggregatorId::new(raw_id);
                assert_eq!(
                    ctx.set_aggregator_update(aggregator, 1),
                    Err(TdlError::UnknownAggregator {
                        aggregator,
                        num_aggregators,
                    })
                );
            }
            assert_eq!(handle.aggregator_updates(), []);
        }
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            let (ctx, receiver) = create_context(task_id);
            assert_eq!(
                ctx.set_aggregator_update(AggregatorId::new(0), 1),
                Err(TdlError::InvalidTaskContext(
                    "termination tasks cannot update aggregators".to_owned()
                ))
            );
            assert!(receiver.take().1.is_empty());
        }
        Ok(())
    }

    /// # Returns
    ///
    /// A map of `pairs`.
    ///
    /// # Panics
    ///
    /// Panics if the values of a key overflow.
    fn create_map(pairs: &[(&str, i64)]) -> AggregatorMap {
        let mut map = AggregatorMap::new();
        for (key, value) in pairs {
            map.add(key.as_bytes(), *value)
                .expect("the value should fit");
        }
        map
    }

    #[test]
    fn the_latest_map_of_an_aggregator_wins() -> anyhow::Result<()> {
        let (ctx, handle) = TaskContextBuilder::index(0).num_aggregators(5).build()?;
        let clone = ctx.clone();
        assert_eq!(handle.aggregator_maps(), []);
        ctx.set_aggregator_map(AggregatorId::new(4), create_map(&[("a", 1), ("b", 2)]))?;
        clone.set_aggregator_map(AggregatorId::new(4), create_map(&[("b", 3), ("c", 0)]))?;
        ctx.set_aggregator_map(AggregatorId::new(1), AggregatorMap::new())?;
        ctx.set_aggregator_update(AggregatorId::new(2), 5)?;
        let expected = [
            (AggregatorId::new(1), AggregatorMap::new()),
            (AggregatorId::new(4), create_map(&[("b", 3), ("c", 0)])),
        ];
        assert_eq!(handle.aggregator_maps(), expected);

        let mut too_large = AggregatorMap::new();
        for index in 0..=u32::try_from(MAX_AGGREGATOR_MAPS_SIZE / 14)? {
            too_large.add(&index.to_le_bytes(), 1)?;
        }
        for (map, is_too_large) in [
            (too_large, true),
            (create_map(&[("a", i64::MAX), ("b", 1)]), false),
        ] {
            let error = ctx
                .set_aggregator_map(AggregatorId::new(4), map)
                .expect_err("the map should be rejected");
            let TdlError::InvalidAggregatorMap(error) = error else {
                panic!("unexpected error {error:?}");
            };
            assert_eq!(
                matches!(error, AggregatorMapError::TooLarge { .. }),
                is_too_large
            );
            assert_eq!(error == AggregatorMapError::Overflow, !is_too_large);
        }
        assert_eq!(handle.aggregator_maps(), expected);

        assert_eq!(handle.take(), Vec::new());
        assert_eq!(
            clone.set_aggregator_map(AggregatorId::new(4), AggregatorMap::new()),
            Err(TdlError::InvalidTaskContext(
                "aggregator maps are closed".to_owned()
            ))
        );
        Ok(())
    }

    #[test]
    fn maps_that_the_task_cannot_add_fail_in_the_call() -> anyhow::Result<()> {
        for num_aggregators in [0, 3] {
            let (ctx, handle) = TaskContextBuilder::index(0)
                .num_aggregators(num_aggregators)
                .build()?;
            for raw_id in [num_aggregators, u32::MAX] {
                let aggregator = AggregatorId::new(raw_id);
                assert_eq!(
                    ctx.set_aggregator_map(aggregator, create_map(&[("a", 1)])),
                    Err(TdlError::UnknownAggregator {
                        aggregator,
                        num_aggregators,
                    })
                );
            }
            assert_eq!(handle.aggregator_maps(), []);
        }
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            let (ctx, receiver) = create_context(task_id);
            assert_eq!(
                ctx.set_aggregator_map(AggregatorId::new(0), create_map(&[("a", 1)])),
                Err(TdlError::InvalidTaskContext(
                    "termination tasks cannot add maps to aggregators".to_owned()
                ))
            );
            assert!(receiver.take().2.is_empty());
        }
        Ok(())
    }

    #[test]
    fn child_jobs_preserve_storage_encoding_and_order() -> anyhow::Result<()> {
        use spider_core::types::io::TaskGraphInput;

        let (ctx, receiver) = create_context(TaskId::Index(0));
        let graph = create_child_graph();
        let mut expected_inputs = Vec::new();
        for value in [11i32, 22] {
            let mut builder = TaskGraphInputBuilder::new();
            builder.append_task_input(&value)?;
            let input = builder.build();
            ctx.create_child_job_submission(&graph, &input)?;
            expected_inputs.push(input);
        }
        let (children, ..) = receiver.take();
        assert_eq!(children.len(), expected_inputs.len());
        for (child, expected_input) in children.iter().zip(expected_inputs) {
            assert_eq!(
                TaskGraph::from_zstd_compressed_json(&child.job.compressed_serialized_task_graph)?,
                graph
            );
            assert_eq!(
                TaskGraphInput::from_zstd_compressed_bytes(
                    &child.job.compressed_serialized_job_inputs
                )?,
                expected_input
            );
        }
        Ok(())
    }

    #[test]
    fn only_a_continuation_can_read_the_stage_result() -> anyhow::Result<()> {
        let (ctx, receiver) = create_context(TaskId::Index(0));
        let mut graph = ctx.new_child_task_graph(None, None)?;
        graph.insert_task(spider_core::task::TaskDescriptor {
            tdl_context: spider_core::task::TdlContext {
                package: "package".to_owned(),
                task_func: "task".to_owned(),
            },
            execution_policy: None,
            inputs: vec![graph.stage_result()],
            outputs: Vec::new(),
            input_sources: None,
            wait_for: Vec::new(),
        })?;
        let input = spider_core::types::io::TaskGraphInputBuilder::new().build();
        assert_eq!(
            ctx.create_child_job_submission(&graph, &input),
            Err(TdlError::StageResultOutsideContinuation)
        );
        ctx.create_continuation_submission(&graph, &input)?;
        assert_eq!(receiver.take().0.len(), 1);
        Ok(())
    }

    #[test]
    fn a_task_has_at_most_one_continuation() -> anyhow::Result<()> {
        let (ctx, receiver) = create_context(TaskId::Index(0));
        let graph = create_child_graph();
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&11i32)?;
        let input = builder.build();
        ctx.create_child_job_submission(&graph, &input)?;
        ctx.create_continuation_submission(&graph, &input)?;
        assert_eq!(
            ctx.clone().create_continuation_submission(&graph, &input),
            Err(TdlError::ContinuationAlreadySubmitted)
        );
        ctx.create_child_job_submission(&graph, &input)?;
        let continuations: Vec<bool> = receiver
            .take()
            .0
            .iter()
            .map(|child| child.is_continuation)
            .collect();
        assert_eq!(continuations, [false, true, false]);
        Ok(())
    }

    #[test]
    fn cloned_contexts_share_child_submissions() -> anyhow::Result<()> {
        let (ctx, receiver) = create_context(TaskId::Index(0));
        let cloned = ctx.clone();
        let graph = create_child_graph();
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&11i32)?;
        let input = builder.build();
        ctx.create_child_job_submission(&graph, &input)?;
        cloned.create_child_job_submission(&graph, &input)?;
        assert_eq!(receiver.take().0.len(), 2);
        assert_eq!(
            cloned.create_child_job_submission(&graph, &input),
            Err(TdlError::InvalidTaskContext(
                "child job submissions are closed".to_owned()
            ))
        );
        Ok(())
    }

    #[test]
    fn oversized_child_submissions_do_not_consume_byte_budget() -> anyhow::Result<()> {
        let (ctx, receiver) = create_context(TaskId::Index(0));
        let graph = create_child_graph();
        let input = TaskGraphInputBuilder::new().build();
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&11i32)?;
        let larger_input = builder.build();
        let size = u64::try_from(
            graph.to_zstd_compressed_json()?.len() + input.to_zstd_compressed_bytes()?.len(),
        )?;
        let mut submissions = receiver.submissions.lock().expect("lock poisoned");
        let TaskSubmissions::Collecting {
            compressed_size, ..
        } = &mut *submissions
        else {
            panic!("expected a new collection");
        };
        *compressed_size = MAX_TASK_CHILDREN_SIZE - 2 * size;
        drop(submissions);

        ctx.create_child_job_submission(&graph, &input)?;
        let limit_error = Err(TdlError::ChildJobSubmissionLimitExceeded {
            count_limit: MAX_CHILDREN_PER_JOB,
            size_limit: MAX_TASK_CHILDREN_SIZE,
        });
        assert_eq!(
            ctx.create_child_job_submission(&graph, &larger_input),
            limit_error
        );
        ctx.create_child_job_submission(&graph, &input)?;
        assert_eq!(ctx.create_child_job_submission(&graph, &input), limit_error);
        assert_eq!(receiver.take().0.len(), 2);
        Ok(())
    }

    #[test]
    fn dropping_receiver_rejects_child_job_submissions() -> anyhow::Result<()> {
        let (ctx, receiver) = create_context(TaskId::Index(0));
        let graph = create_child_graph();
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&11i32)?;
        let input = builder.build();
        ctx.create_child_job_submission(&graph, &input)?;
        drop(receiver);
        assert_eq!(
            ctx.create_child_job_submission(&graph, &input),
            Err(TdlError::InvalidTaskContext(
                "child job submissions are closed".to_owned()
            ))
        );
        Ok(())
    }

    #[test]
    fn termination_contexts_reject_child_jobs() -> anyhow::Result<()> {
        let graph = create_child_graph();
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&11i32)?;
        let input = builder.build();
        for task_id in [TaskId::Commit, TaskId::Cleanup] {
            let (ctx, receiver) = create_context(task_id);
            for result in [
                ctx.create_child_job_submission(&graph, &input),
                ctx.create_continuation_submission(&graph, &input),
            ] {
                assert_eq!(
                    result,
                    Err(TdlError::InvalidTaskContext(
                        "termination tasks cannot submit child jobs".to_owned()
                    ))
                );
            }
            assert_eq!(receiver.take().0, Vec::new());
        }
        Ok(())
    }

    #[test]
    fn raw_context_preserves_msgpack_layout() -> anyhow::Result<()> {
        let job_id = JobId::random();
        let task_id = TaskId::Index(0);
        let task_instance_id = 13;
        let resource_group_id = ResourceGroupId::random();
        let raw = CoreTaskContext::new(job_id, task_id, task_instance_id, resource_group_id, None)?;
        let expected = rmp_serde::to_vec(&(
            job_id,
            task_id,
            task_instance_id,
            resource_group_id,
            Option::<Vec<u8>>::None,
        ))?;
        assert_eq!(rmp_serde::to_vec(&raw)?, expected);
        let (ctx, _receiver) = TaskContext::from_raw(rmp_serde::from_slice(&expected)?);
        assert_eq!(ctx.job_id(), job_id);
        assert_eq!(ctx.task_id(), task_id);
        assert_eq!(ctx.task_instance_id(), task_instance_id);
        assert_eq!(ctx.resource_group_id(), resource_group_id);
        Ok(())
    }

    #[test]
    fn get_task_graph_outputs_returns_commit_outputs() -> anyhow::Result<()> {
        let outputs: Vec<TaskOutput> = vec![vec![1, 2, 3], vec![4, 5, 6]];
        let raw = CoreTaskContext::new(
            JobId::random(),
            TaskId::Commit,
            1,
            ResourceGroupId::random(),
            Some(serialize_outputs(&outputs)),
        )?;
        let (ctx, _receiver) = TaskContext::from_raw(raw);
        assert_eq!(ctx.get_task_graph_outputs()?, Some(outputs));
        Ok(())
    }

    #[test]
    fn get_task_graph_outputs_returns_empty_commit_outputs() -> anyhow::Result<()> {
        let (ctx, _receiver) = create_context(TaskId::Commit);
        assert_eq!(ctx.get_task_graph_outputs()?, Some(Vec::new()));
        Ok(())
    }

    #[test]
    fn get_task_graph_outputs_returns_none_for_non_commit_task() -> anyhow::Result<()> {
        let (ctx, _receiver) = create_context(TaskId::Index(0));
        assert!(ctx.get_task_graph_outputs()?.is_none());
        Ok(())
    }

    #[test]
    fn get_task_graph_outputs_rejects_invalid_bytes() -> anyhow::Result<()> {
        let raw = CoreTaskContext::new(
            JobId::random(),
            TaskId::Commit,
            1,
            ResourceGroupId::random(),
            Some(vec![0xff, 0x00, 0x13, 0x37]),
        )?;
        let (ctx, _receiver) = TaskContext::from_raw(raw);
        assert!(matches!(
            ctx.get_task_graph_outputs(),
            Err(TdlError::DeserializationError(_))
        ));
        Ok(())
    }

    #[test]
    fn get_task_graph_outputs_survives_msgpack_round_trip() -> anyhow::Result<()> {
        let outputs: Vec<TaskOutput> = vec![vec![1, 2, 3], vec![4, 5, 6]];
        let raw = CoreTaskContext::new(
            JobId::random(),
            TaskId::Commit,
            1,
            ResourceGroupId::random(),
            Some(serialize_outputs(&outputs)),
        )?;
        let encoded = rmp_serde::to_vec(&raw)?;
        let (ctx, _receiver) = TaskContext::from_raw(rmp_serde::from_slice(&encoded)?);
        assert_eq!(ctx.get_task_graph_outputs()?, Some(outputs));
        Ok(())
    }
}
