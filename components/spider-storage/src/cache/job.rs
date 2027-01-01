use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::SystemTime;

use spider_core::job::JobState;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorValue;
use spider_core::task::TaskClass;
use spider_core::task::TaskGraph as SubmittedTaskGraph;
use spider_core::task::TaskIndex;
use spider_core::task::TaskState;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_map_aggregator::result::Outcome;
use tokio::sync::Notify;
use tokio::sync::RwLockReadGuard;
use tokio::sync::RwLockWriteGuard;

use crate::aggregator::JobAggregatorState;
use crate::cache::aggregator::JobAggregators;
use crate::cache::child_job_quota::CheckedSuccessReport;
use crate::cache::child_job_quota::ChildJobQuota;
use crate::cache::child_job_quota::PreparedChildren;
use crate::cache::child_job_quota::ReportedChildren;
use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::ReportRejection;
use crate::cache::error::StaleStateError;
use crate::cache::held_tasks::HeldTasks;
use crate::cache::job_maps::JobMaps;
use crate::cache::task::PreparedChild;
use crate::cache::task::PreparedSuccessReport;
use crate::cache::task::SharedTaskControlBlock;
use crate::cache::task::SucceededTask;
use crate::cache::task::TaskGraph;
use crate::cache::tree::Lane;
use crate::cache::tree::ResultSizes;
use crate::cache::tree::TreeControlBlock;
use crate::cache::tree::TreeEvent;
use crate::cache::tree::TreeEventKind;
use crate::cache::tree::TreeEventOutcome;
use crate::cache::tree::TreeNode;
use crate::db::DbError;
use crate::db::RecoverableJobContext;
use crate::db::RecoverableJobParts;
use crate::db::RecoverableJobState;
use crate::inbound_queue::InboundQueueSender;
use crate::job_submission::ValidatedCompressedJobSubmission;
use crate::job_submission::ValidatedJobSubmission;
use crate::limits::MAX_DEPTH;
use crate::partial_mutation::PartialMutationGuard;
use crate::task_instance_pool::TaskInstanceMetadata;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::HookContext;
use crate::test_hooks::HookPoint;
use crate::test_hooks::TestHooks;

/// A shareable control block for a job.
///
/// All mutable state but the job's child job quota, aggregators and maps, including the task graph,
/// connectors, and inbound-queue sender, is held inside the underlying [`JobExecutionState`] and
/// protected by [`JobExecutionStateHandle`]'s read-write lock. Its job-level transitions are events
/// of the job's tree, which the tree's committer applies.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
#[derive(Clone)]
pub struct SharedJobControlBlock<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    inner: Arc<JobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    /// Factory function.
    ///
    /// Creates the control block of a provisional [`JobState::Ready`] root job. The aggregators of
    /// `job_submission` must be numbered from 0.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The created [`SharedJobControlBlock`], whose job-level events go to `tree`.
    /// * The compressed serializations of `job_submission`, which the job's row persists.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionState::create_root`]'s errors.
    pub async fn create(
        id: JobId,
        owner_id: ResourceGroupId,
        job_submission: ValidatedJobSubmission,
        inbound_queue_sender: InboundQueueSenderType,
        task_instance_pool_connector: TaskInstancePoolConnectorType,
        hooks: TestHooks,
        tree: TreeControlBlock,
    ) -> Result<(Self, ValidatedCompressedJobSubmission), CacheError> {
        let aggregators =
            JobAggregators::create(id, job_submission.task_graph().get_aggregators(), None);
        let (job_execution_state, compressed_job_submission) = JobExecutionState::create_root(
            JobState::Ready,
            job_submission,
            inbound_queue_sender,
            task_instance_pool_connector,
        )
        .await?;
        Ok((
            Self::new_provisional_root(id, owner_id, aggregators, hooks, tree, job_execution_state),
            compressed_job_submission,
        ))
    }

    /// Factory function.
    ///
    /// Creates the control block of a provisional [`JobState::Running`] root job, which starts when
    /// it is created. The aggregators of `job_submission` must be numbered from 0.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The created [`SharedJobControlBlock`], whose job-level events go to `tree`.
    /// * The compressed serializations of `job_submission`, which the job's row persists.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionState::create_root`]'s errors.
    pub async fn create_started(
        id: JobId,
        owner_id: ResourceGroupId,
        job_submission: ValidatedJobSubmission,
        inbound_queue_sender: InboundQueueSenderType,
        task_instance_pool_connector: TaskInstancePoolConnectorType,
        hooks: TestHooks,
        tree: TreeControlBlock,
    ) -> Result<(Self, ValidatedCompressedJobSubmission), CacheError> {
        let aggregators =
            JobAggregators::create(id, job_submission.task_graph().get_aggregators(), None);
        let (job_execution_state, compressed_job_submission) = JobExecutionState::create_root(
            JobState::Running,
            job_submission,
            inbound_queue_sender,
            task_instance_pool_connector,
        )
        .await?;
        Ok((
            Self::new_provisional_root(id, owner_id, aggregators, hooks, tree, job_execution_state),
            compressed_job_submission,
        ))
    }

    /// Factory function.
    ///
    /// Creates the control block of a child of `parent` from its prepared child: a job in `state`,
    /// [`JobState::Running`] or [`JobState::Ready`], with `visibility`, one level below `parent`,
    /// owned by `parent`'s owner, in `parent`'s tree. The child's aggregators must be numbered
    /// after those of `parent` (see [`JobAggregators::check_child`]).
    ///
    /// # Returns
    ///
    /// The created [`SharedJobControlBlock`].
    pub async fn from_prepared_child(
        id: JobId,
        parent: &Self,
        prepared_child: PreparedChild,
        state: JobState,
        visibility: Visibility,
    ) -> Self {
        let parent_jcb = &parent.inner;
        let parent_execution_state = parent_jcb.job_execution_state.read().await;
        let inbound_queue_sender = parent_execution_state.inbound_queue_sender.clone();
        let task_instance_pool_connector =
            parent_execution_state.task_instance_pool_connector.clone();
        drop(parent_execution_state);
        let (task_graph, num_tasks, descriptors) = prepared_child.into_parts();
        let aggregators = JobAggregators::create(id, &descriptors, Some(&parent_jcb.aggregators));
        let control_task_indices = task_graph.control_task_indices();
        let job_execution_state = JobExecutionState {
            state,
            task_graph,
            num_incomplete_tasks: AtomicUsize::new(num_tasks),
            inbound_queue_sender,
            task_instance_pool_connector,
        };
        Self {
            inner: Arc::new(JobControlBlock {
                id,
                owner_id: parent_jcb.owner_id,
                parent_id: Some(parent_jcb.id),
                depth: parent.child_depth(),
                is_committed: AtomicBool::new(visibility == Visibility::Committed),
                child_job_quota: ChildJobQuota::default(),
                continuation_id: OnceLock::new(),
                stage_result: StageResult::default(),
                maps: JobMaps::create(id, num_tasks, &aggregators, &parent_jcb.tree, visibility),
                control_task_indices,
                aggregators,
                hooks: parent_jcb.hooks.clone(),
                tree: parent_jcb.tree.clone(),
                ended: Notify::new(),
                left_running: Notify::new(),
                job_execution_state: JobExecutionStateHandle {
                    inner: tokio::sync::RwLock::new(job_execution_state),
                },
            }),
        }
    }

    /// Recovers a committed job control block from the given recoverable job context (assumed to be
    /// returned from persistent storage), as a job under the context's parent at the context's
    /// depth in `tree`. `parent` is the control block of the context's parent, or [`None`] if the
    /// job is a root or cleanup-ready.
    ///
    /// The recovered job applies what its regular tasks contributed to its aggregators and to those
    /// of its ancestors, if the tasks are done.
    ///
    /// # NOTE
    ///
    /// * This constructor does not mutate the storage states.
    /// * This constructor does not send recovered tasks to the inbound-queue.
    ///
    /// # Returns
    ///
    /// The recovered [`SharedJobControlBlock`], whose job-level events go to `tree`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraph::create`]'s errors.
    /// * [`Self::recover_aggregators`]'s errors.
    pub async fn recover(
        recoverable_job_context: RecoverableJobContext,
        inbound_queue_sender: InboundQueueSenderType,
        task_instance_pool_connector: TaskInstancePoolConnectorType,
        hooks: TestHooks,
        tree: TreeControlBlock,
        parent: Option<&Self>,
    ) -> Result<Self, CacheError> {
        let RecoverableJobParts {
            id,
            resource_group_id,
            state: recoverable_state,
            submission,
            lineage,
            depth,
            continuation_id,
        } = recoverable_job_context.into_parts();
        let state = recoverable_state.job_state();
        let aggregators = if state == JobState::CleanupReady {
            JobAggregators::default()
        } else {
            Self::recover_aggregators(
                id,
                submission.task_graph(),
                matches!(state, JobState::BlockingOnChildren | JobState::CommitReady),
                recoverable_state.aggregator_state(),
                parent,
            )?
        };
        let (num_incomplete_tasks, task_graph) = match recoverable_state {
            RecoverableJobState::Ready | RecoverableJobState::Running => {
                let num_tasks = submission.task_graph().get_num_tasks();
                let task_graph = TaskGraph::create(submission).await?;
                (num_tasks, task_graph)
            }
            RecoverableJobState::BlockingOnChildren { outputs, .. } => {
                let task_graph = TaskGraph::recover_without_regular_tasks(
                    submission
                        .task_graph()
                        .get_commit_task_descriptor()
                        .cloned(),
                    submission
                        .task_graph()
                        .get_cleanup_task_descriptor()
                        .cloned(),
                    outputs,
                );
                (0, task_graph)
            }
            RecoverableJobState::CommitReady {
                commit_task,
                outputs,
                ..
            } => {
                let task_graph = TaskGraph::recover_without_regular_tasks(
                    Some(commit_task),
                    submission
                        .task_graph()
                        .get_cleanup_task_descriptor()
                        .cloned(),
                    outputs,
                );
                (0, task_graph)
            }
            RecoverableJobState::CleanupReady { cleanup_task } => {
                (0, TaskGraph::recover_from_cleanup_ready(cleanup_task))
            }
        };

        let control_task_indices = task_graph.control_task_indices();
        let job_execution_state = JobExecutionState {
            state,
            task_graph,
            num_incomplete_tasks: AtomicUsize::new(num_incomplete_tasks),
            inbound_queue_sender,
            task_instance_pool_connector,
        };
        Ok(Self {
            inner: Arc::new(JobControlBlock {
                id,
                owner_id: resource_group_id,
                parent_id: lineage.map(|lineage| lineage.parent_id),
                depth,
                is_committed: AtomicBool::new(true),
                child_job_quota: ChildJobQuota::default(),
                continuation_id: continuation_id.map_or_else(OnceLock::new, OnceLock::from),
                stage_result: StageResult::default(),
                maps: JobMaps::create(
                    id,
                    num_incomplete_tasks,
                    &aggregators,
                    &tree,
                    Visibility::Committed,
                ),
                aggregators,
                control_task_indices,
                hooks,
                tree,
                ended: Notify::new(),
                left_running: Notify::new(),
                job_execution_state: JobExecutionStateHandle {
                    inner: tokio::sync::RwLock::new(job_execution_state),
                },
            }),
        })
    }

    /// Returns the job ID.
    #[must_use]
    pub fn id(&self) -> JobId {
        self.inner.id
    }

    /// # Returns
    ///
    /// The current job state.
    pub async fn state(&self) -> JobState {
        self.inner.job_execution_state.read_state().await
    }

    /// Waits until the job is in a terminal state.
    ///
    /// # Returns
    ///
    /// The terminal state.
    pub async fn wait_for_end(&self) -> JobState {
        loop {
            let ended = self.inner.ended.notified();
            let state = self.state().await;
            if state.is_terminal() {
                return state;
            }
            // A pause that the service's shutdown ends lets the wait go on, as it would without the
            // hook.
            let _ = self
                .inner
                .hooks
                .hit(HookPoint::JobWaitAfterStateRead, || {
                    self.inner.hook_context(None)
                })
                .await;
            ended.await;
        }
    }

    pub(crate) async fn wait_until_not_running(&self) {
        loop {
            let left_running = self.inner.left_running.notified();
            if self.state().await != JobState::Running {
                return;
            }
            left_running.await;
        }
    }

    #[must_use]
    pub(crate) fn held_tasks(&self) -> &HeldTasks {
        self.inner.tree.held_tasks()
    }

    pub(crate) async fn release_task_instance(
        &self,
        task_instance_id: TaskInstanceId,
    ) -> Result<(), CacheError> {
        let connector = self
            .inner
            .job_execution_state
            .read()
            .await
            .task_instance_pool_connector
            .clone();
        Ok(connector.release_task_instance(task_instance_id).await?)
    }

    /// # Returns
    ///
    /// The ID of the resource group that owns the job.
    #[must_use]
    pub fn owner_id(&self) -> ResourceGroupId {
        self.inner.owner_id
    }

    /// # Returns
    ///
    /// The ID of the job's parent, or [`None`] for a root.
    #[must_use]
    pub fn parent_id(&self) -> Option<JobId> {
        self.inner.parent_id
    }

    /// # Returns
    ///
    /// The ID of the child whose result is the job's, or [`None`] if the job's own outputs are its
    /// result.
    #[must_use]
    pub fn continuation_id(&self) -> Option<JobId> {
        self.inner.continuation_id.get().copied()
    }

    /// # Returns
    ///
    /// The job's stage result, which must be read before an instance of the task `task_id` is
    /// created, or [`None`] if the job isn't running, or the task doesn't read the stage result.
    pub(crate) async fn stage_result_of_task(&self, task_id: TaskId) -> Option<&StageResult> {
        let TaskId::Index(task_index) = task_id else {
            return None;
        };
        let job = self.inner.job_execution_state.read_running().await.ok()?;
        let reads_stage_result = job
            .task_graph
            .get_task_control_block(task_index)
            .is_some_and(|tcb| tcb.reads_stage_result());
        drop(job);
        reads_stage_result.then_some(&self.inner.stage_result)
    }

    /// Makes the job's child `continuation_id` its continuation.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::SecondContinuation`] if the job already has a continuation.
    pub(crate) fn set_continuation(&self, continuation_id: JobId) -> Result<(), InternalError> {
        self.inner
            .continuation_id
            .set(continuation_id)
            .map_err(|_| InternalError::SecondContinuation(self.inner.id))
    }

    /// # Returns
    ///
    /// Whether the job is a root, i.e., has no parent.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.inner.parent_id.is_none()
    }

    /// # Returns
    ///
    /// The job's depth in its tree, 0 for a root.
    #[must_use]
    pub fn depth(&self) -> u32 {
        self.inner.depth
    }

    /// # Returns
    ///
    /// The job's visibility to client job requests.
    #[must_use]
    pub fn visibility(&self) -> Visibility {
        if self.inner.is_committed.load(Ordering::Acquire) {
            Visibility::Committed
        } else {
            Visibility::Provisional
        }
    }

    /// # Returns
    ///
    /// What the map at `position` among those that the job defines leaves behind, or [`None`] if
    /// its pairs are stored. To be called once the job's regular tasks are done, and before
    /// [`Self::forget_map_outcomes`].
    pub(crate) fn map_outcome(&self, position: u16) -> Option<Outcome> {
        self.inner.maps.as_ref()?.outcome(position)
    }

    /// Drops what the job's maps leave behind. To be called once the database has it, or if nobody
    /// needs it any more.
    pub(crate) fn forget_map_outcomes(&self) {
        if let Some(maps) = &self.inner.maps {
            maps.forget_outcomes();
        }
    }

    /// Wakes the cleaner of maps, because the database knows what a map leaves behind whose pairs
    /// are stored.
    pub(crate) fn notify_map_cleaner(&self) {
        self.inner.tree.notify_map_cleaner(self.inner.id);
    }

    /// Gets the job's own outputs, which aren't its result if it has a continuation, from the
    /// in-memory task graph.
    ///
    /// # Returns
    ///
    /// The outputs of the job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_succeeded`]'s errors.
    /// * [`TaskGraph::read_output_payloads`]'s errors.
    pub async fn get_outputs(&self) -> Result<Vec<TaskOutput>, CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_succeeded().await?;
        let outputs = job.task_graph.read_output_payloads().await?;
        drop(job);
        Ok(outputs)
    }

    /// Checks that the job has succeeded.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_succeeded`]'s errors.
    pub(crate) async fn ensure_succeeded(&self) -> Result<(), CacheError> {
        drop(self.inner.job_execution_state.read_succeeded().await?);
        Ok(())
    }

    /// Gets the values of the aggregators that the job defines.
    ///
    /// # Returns
    ///
    /// The value of each aggregator that the job defines, in ascending order of the IDs, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_succeeded`]'s errors.
    pub async fn get_aggregator_values(
        &self,
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_succeeded().await?;
        let values = jcb.aggregators.owned_values();
        drop(job);
        Ok(values)
    }

    /// Starts the job: submits its start, with the job's ready tasks, to the job's tree and waits
    /// until the committer has applied it. The tree's committer publishes the ready tasks.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskGraphCorrupted`], as [`CacheError::Internal`], if the job has no
    ///   ready task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_ready`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn start(&self) -> Result<(), CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_ready().await?;
        let ready_task_indices = job.task_graph.get_all_ready_task_indices().await;
        drop(job);
        if ready_task_indices.is_empty() {
            return Err(InternalError::TaskGraphCorrupted(
                "initial task graph has no ready tasks".to_owned(),
            )
            .into());
        }
        self.submit_event_and_wait_for_reply(TreeEventKind::Start { ready_task_indices }, None)
            .await?;
        Ok(())
    }

    /// Enqueues ready tasks of the job, each in the lane of its class.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobControlBlock::send_tasks_ready`]'s errors.
    pub async fn send_tasks_ready(
        &self,
        sender: &InboundQueueSenderType,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        self.inner.send_tasks_ready(sender, task_indices).await
    }

    /// Resends all ready tasks to the inbound queue.
    ///
    /// The method handles the following job states:
    ///
    /// * [`JobState::Running`] — all tasks in [`TaskState::Ready`] via
    ///   [`InboundQueueSender::send_task_ready`].
    /// * [`JobState::CommitReady`] — the commit task via [`InboundQueueSender::send_commit_ready`].
    /// * [`JobState::CleanupReady`] — the cleanup task via
    ///   [`InboundQueueSender::send_cleanup_ready`].
    ///
    /// For other job states, this method is a no-op and returns `Ok(())`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    /// * [`InboundQueueSender::send_commit_ready`]'s errors.
    /// * [`InboundQueueSender::send_cleanup_ready`]'s errors.
    pub async fn resend_ready_tasks(&self) -> Result<(), CacheError> {
        let jcb = &self.inner;

        if let Ok(job) = jcb.job_execution_state.read_running().await {
            let ready_task_indices = job.task_graph.get_all_ready_task_indices().await;
            if !ready_task_indices.is_empty() {
                jcb.send_tasks_ready(&job.inbound_queue_sender, ready_task_indices)
                    .await?;
            }
            return Ok(());
        }

        if let Ok(job) = jcb.job_execution_state.read_commit_ready().await {
            job.inbound_queue_sender
                .send_commit_ready(jcb.owner_id, jcb.id)
                .await?;
            return Ok(());
        }

        if let Ok(job) = jcb.job_execution_state.read_cleanup_ready().await {
            job.inbound_queue_sender
                .send_cleanup_ready(jcb.owner_id, jcb.id)
                .await?;
            return Ok(());
        }

        Ok(())
    }

    /// Creates a task instance for the given task and registers it in the task instance pool.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::create_regular_task_instance`]'s errors.
    /// * [`Self::create_commit_task_instance`]'s errors.
    /// * [`Self::create_cleanup_task_instance`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn create_task_instance(
        &self,
        task_id: TaskId,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, CacheError> {
        let jcb = &self.inner;
        let result = match task_id {
            TaskId::Index(task_index) => {
                Self::create_regular_task_instance(jcb, task_index, execution_manager_id).await
            }
            TaskId::Commit => Self::create_commit_task_instance(jcb, execution_manager_id).await,
            TaskId::Cleanup => Self::create_cleanup_task_instance(jcb, execution_manager_id).await,
        };
        if let Err(CacheError::StaleState(error @ StaleStateError::TaskInputsTooLarge { .. })) =
            &result
        {
            let partial_mutation_guard =
                PartialMutationGuard::new(jcb.tree.shutdown_handle(), jcb.id);
            jcb.hit_hook(HookPoint::TaskFailureBeforeSubmit, None)
                .await?;
            self.submit_event_and_wait_for_reply(
                TreeEventKind::TerminalFailure {
                    lane: match task_id {
                        TaskId::Index(_) => Lane::Regular,
                        TaskId::Commit => Lane::Commit,
                        TaskId::Cleanup => Lane::Cleanup,
                    },
                    message: error.to_string(),
                },
                Some(partial_mutation_guard),
            )
            .await?;
        }
        result
    }

    /// Marks the task instance as succeeded with `report`, and stores the children that the report
    /// creates in the task.
    ///
    /// A report with children is serialized with the job's other reports with children (see
    /// [`Self::prepare_children`]). A report without children never waits for them.
    ///
    /// If all tasks have succeeded, submits the job's outputs and the children that its tasks
    /// prepared to the job's tree and waits until the committer has stored them and moved the job
    /// on. Otherwise, if the completed task unblocks any child tasks, those child tasks are
    /// enqueued to the inbound queue.
    ///
    /// If the job can use aggregators of maps, the report first waits, without any lock, for memory
    /// for its maps. It never moves the job on: once the maps of all tasks are stored,
    /// [`Self::finish_regular_tasks`] does.
    ///
    /// # Returns
    ///
    /// The current [`JobState`] after the operation on success. Must be one of:
    ///
    /// * [`JobState::Running`]
    /// * [`JobState::BlockingOnChildren`] if the job's tasks prepared children.
    /// * [`JobState::CommitReady`]
    /// * [`JobState::Succeeded`]
    /// * [`JobState::Failed`] if the database rejected the job's outputs or children, which fails
    ///   the job's tree as a failed regular task does (see [`Self::fail_task_instance`]).
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskIndexOutOfBound`] if the task index is out of range.
    /// * [`ReportRejection::NoMapAggregators`], as [`CacheError::ReportRejected`], if the report
    ///   has aggregator maps, but the job can't use aggregators of maps.
    /// * [`ReportRejection::AggregatorMapsUnsupported`], as [`CacheError::ReportRejected`], if the
    ///   report has aggregator maps, but the service can't add up maps.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`JobMaps::prepare`]'s errors.
    /// * [`Self::prepare_children`]'s errors.
    /// * [`JobAggregators::decode_updates`]'s errors.
    /// * [`Self::apply_task_instance_success`]'s errors.
    pub async fn succeed_task_instance(
        &self,
        task_instance_id: TaskInstanceId,
        task_index: TaskIndex,
        report: CheckedSuccessReport,
    ) -> Result<JobState, CacheError> {
        let tcb = self
            .inner
            .job_execution_state
            .read_running()
            .await?
            .task_graph
            .get_task_control_block(task_index)
            .ok_or(InternalError::TaskIndexOutOfBound)?;
        let (
            task_outputs,
            reported_children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        ) = report.into_parts();
        let prepared_maps = match &self.inner.maps {
            Some(maps) => Some(
                maps.prepare(&serialized_aggregator_maps, &self.inner.aggregators)
                    .await?,
            ),
            None if serialized_aggregator_maps.is_empty() => None,
            None if self.inner.aggregators.has_maps() => {
                return Err(ReportRejection::AggregatorMapsUnsupported.into());
            }
            None => return Err(ReportRejection::NoMapAggregators.into()),
        };
        drop(serialized_aggregator_maps);
        let prepared_children = if reported_children.is_empty() {
            None
        } else {
            Some(
                self.prepare_children(task_instance_id, &tcb, &task_outputs, reported_children)
                    .await?,
            )
        };
        let aggregator_updates = self
            .inner
            .aggregators
            .decode_updates(&serialized_aggregator_updates)?;
        self.apply_task_instance_success(
            task_instance_id,
            &tcb,
            PreparedSuccessReport {
                task_outputs,
                prepared_children,
                aggregator_updates,
                prepared_maps,
            },
        )
        .await
    }

    /// Submits the job's outputs and the children that its tasks prepared to the job's tree, once
    /// all maps of its regular tasks are stored, and waits until the committer has stored them and
    /// moved the job on.
    ///
    /// # Returns
    ///
    /// The current [`JobState`] after the operation on success (see
    /// [`Self::succeed_task_instance`]).
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskGraphCorrupted`], as [`CacheError::Internal`], if a regular task
    ///   hasn't succeeded.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`TaskGraph::read_output_payloads`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub(crate) async fn finish_regular_tasks(&self) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_running().await?;
        let num_incomplete_tasks = job.num_incomplete_tasks.load(Ordering::Acquire);
        if num_incomplete_tasks != 0 {
            return Err(InternalError::TaskGraphCorrupted(format!(
                "all maps are stored, but {num_incomplete_tasks} tasks are incomplete"
            ))
            .into());
        }
        let partial_mutation_guard = PartialMutationGuard::new(jcb.tree.shutdown_handle(), jcb.id);
        let outputs = job.task_graph.read_output_payloads().await?;
        let children = job.task_graph.take_prepared_children().await;
        drop(job);
        jcb.hit_hook(HookPoint::TaskSuccessBeforeOutputsCommit, None)
            .await?;
        self.submit_event_and_wait_for_reply(
            TreeEventKind::RegularTasksDone { outputs, children },
            Some(partial_mutation_guard),
        )
        .await
    }

    /// Submits the job's failure to the job's tree and waits for the committer, because the
    /// database refuses a row of the maps of the job's regular tasks.
    ///
    /// # Returns
    ///
    /// [`JobState::Failed`] on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub(crate) async fn fail_refused_maps(&self, reason: &str) -> Result<JobState, CacheError> {
        self.submit_event_and_wait_for_reply(
            TreeEventKind::TerminalFailure {
                lane: Lane::Regular,
                message: format!("the database refuses a pair of an aggregator map: {reason}"),
            },
            None,
        )
        .await
    }

    /// Marks the commit task instance as succeeded and transitions the job to
    /// [`JobState::Succeeded`].
    ///
    /// # Returns
    ///
    /// [`JobState::Succeeded`] on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UndefinedCommitTask`] if the job has no commit task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_commit_ready`]'s errors.
    /// * [`SharedTerminationTaskControlBlock::succeed_task_instance`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn succeed_commit_task_instance(
        &self,
        task_instance_id: TaskInstanceId,
    ) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_commit_ready().await?;
        job.task_graph
            .get_commit_task_control_block()
            .ok_or(InternalError::UndefinedCommitTask)?
            .succeed_task_instance(task_instance_id)
            .await?;
        drop(job);
        self.submit_event_and_wait_for_reply(
            TreeEventKind::CommitDone,
            Some(jcb.partial_mutation_guard(TaskId::Commit, task_instance_id)),
        )
        .await
    }

    /// Marks the cleanup task instance as succeeded and transitions the job to
    /// [`JobState::Cancelled`].
    ///
    /// # Returns
    ///
    /// [`JobState::Cancelled`] on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UndefinedCleanupTask`] if the job has no cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_cleanup_ready`]'s errors.
    /// * [`SharedTerminationTaskControlBlock::succeed_task_instance`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn succeed_cleanup_task_instance(
        &self,
        task_instance_id: TaskInstanceId,
    ) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let job = jcb.job_execution_state.read_cleanup_ready().await?;
        job.task_graph
            .get_cleanup_task_control_block()
            .ok_or(InternalError::UndefinedCleanupTask)?
            .succeed_task_instance(task_instance_id)
            .await?;
        drop(job);
        self.submit_event_and_wait_for_reply(
            TreeEventKind::CleanupDone,
            Some(jcb.partial_mutation_guard(TaskId::Cleanup, task_instance_id)),
        )
        .await
    }

    /// Marks a task instance as failed.
    ///
    /// If the task has remaining retries, it is re-enqueued to the inbound queue. Otherwise,
    /// submits the job's failure to the job's tree and waits for the committer. Unless the job has
    /// left the task's lane, the failure:
    ///
    /// * Moves the job to [`JobState::Failed`].
    /// * If the task isn't the cleanup task and the job's parent blocks on its children, moves
    ///   every ancestor of the job to [`JobState::Failed`] too.
    /// * In that case, also moves every other running, blocking or commit-ready job of the tree to
    ///   its abort target, and publishes the cleanup task of each job that moves to
    ///   [`JobState::CleanupReady`].
    ///
    /// # Returns
    ///
    /// The current [`JobState`] after the operation on success. Must be one of:
    ///
    /// * [`JobState::Running`]
    /// * [`JobState::Failed`]
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskIndexOutOfBound`] if the task index is out of range.
    /// * [`InternalError::UndefinedCommitTask`] if the job has no commit task.
    /// * [`InternalError::UndefinedCleanupTask`] if the job has no cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`JobExecutionStateHandle::read_commit_ready`]'s errors.
    /// * [`JobExecutionStateHandle::read_cleanup_ready`]'s errors.
    /// * [`SharedTaskControlBlock::fail_task_instance`]'s errors.
    /// * [`SharedTerminationTaskControlBlock::fail_task_instance`]'s errors.
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    /// * [`InboundQueueSender::send_commit_ready`]'s errors.
    /// * [`InboundQueueSender::send_cleanup_ready`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn fail_task_instance(
        &self,
        task_instance_id: TaskInstanceId,
        task_id: TaskId,
        error_message: String,
    ) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let (lane, partial_mutation_guard) = match task_id {
            TaskId::Index(task_index) => {
                let job = jcb.job_execution_state.read_running().await?;
                let task_state = job
                    .task_graph
                    .get_task_control_block(task_index)
                    .ok_or(InternalError::TaskIndexOutOfBound)?
                    .fail_task_instance(task_instance_id, error_message.clone())
                    .await?;

                let partial_mutation_guard = jcb.partial_mutation_guard(task_id, task_instance_id);
                if matches!(task_state, TaskState::Ready | TaskState::Running) {
                    jcb.send_tasks_ready(&job.inbound_queue_sender, vec![task_index])
                        .await?;
                    partial_mutation_guard.disarm();
                    return Ok(job.state);
                }
                drop(job);
                (Lane::Regular, partial_mutation_guard)
            }
            TaskId::Commit => {
                let job = jcb.job_execution_state.read_commit_ready().await?;
                let task_state = job
                    .task_graph
                    .get_commit_task_control_block()
                    .ok_or(InternalError::UndefinedCommitTask)?
                    .fail_task_instance(task_instance_id, error_message.clone())
                    .await?;

                let partial_mutation_guard = jcb.partial_mutation_guard(task_id, task_instance_id);
                if matches!(task_state, TaskState::Ready | TaskState::Running) {
                    job.inbound_queue_sender
                        .send_commit_ready(jcb.owner_id, jcb.id)
                        .await?;
                    partial_mutation_guard.disarm();
                    return Ok(job.state);
                }
                drop(job);
                (Lane::Commit, partial_mutation_guard)
            }
            TaskId::Cleanup => {
                let job = jcb.job_execution_state.read_cleanup_ready().await?;
                let task_state = job
                    .task_graph
                    .get_cleanup_task_control_block()
                    .ok_or(InternalError::UndefinedCleanupTask)?
                    .fail_task_instance(task_instance_id, error_message.clone())
                    .await?;

                let partial_mutation_guard = jcb.partial_mutation_guard(task_id, task_instance_id);
                if matches!(task_state, TaskState::Ready | TaskState::Running) {
                    job.inbound_queue_sender
                        .send_cleanup_ready(jcb.owner_id, jcb.id)
                        .await?;
                    partial_mutation_guard.disarm();
                    return Ok(job.state);
                }
                drop(job);
                (Lane::Cleanup, partial_mutation_guard)
            }
        };
        jcb.hit_hook(HookPoint::TaskFailureBeforeSubmit, Some(task_instance_id))
            .await?;
        self.submit_event_and_wait_for_reply(
            TreeEventKind::TerminalFailure {
                lane,
                message: error_message,
            },
            Some(partial_mutation_guard),
        )
        .await
    }

    /// Cancels the tree rooted at the job, which must be its tree's root: submits the cancel to the
    /// tree and waits until the committer has applied it. The cancel:
    ///
    /// * Moves the job and every other running, blocking or commit-ready job of the tree to its
    ///   abort target.
    /// * Publishes the cleanup task of each job that moves to [`JobState::CleanupReady`].
    ///
    /// A cancel of a job other than the root is a broken invariant that shuts the service down
    /// fatally.
    ///
    /// # Returns
    ///
    /// The job's [`JobState`] after the cancellation operation on success. Must be one of:
    ///
    /// * [`JobState::CleanupReady`]
    /// * [`JobState::Cancelled`]
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    pub async fn cancel(&self) -> Result<JobState, CacheError> {
        self.submit_event_and_wait_for_reply(TreeEventKind::CancelRoot, None)
            .await
    }

    /// Makes the job visible to client job requests, and lets its maps reach the database, once the
    /// database write that inserts its row has committed.
    ///
    /// # Panics
    ///
    /// Panics in a debug build if the job is visible already.
    pub(crate) fn mark_committed(&self) {
        let was_committed = self.inner.is_committed.swap(true, Ordering::AcqRel);
        debug_assert!(!was_committed, "a job should be marked committed once");
        if let Some(maps) = &self.inner.maps {
            maps.release();
        }
    }

    /// # Returns
    ///
    /// The aggregators that the job's tasks can use.
    #[must_use]
    pub(crate) fn aggregators(&self) -> &JobAggregators {
        &self.inner.aggregators
    }

    /// # Returns
    ///
    /// The depth of the job's children in its tree.
    #[must_use]
    pub(crate) fn child_depth(&self) -> u32 {
        self.inner.depth + 1
    }

    /// # Returns
    ///
    /// The job as a node of its tree, without an active child or a stored result: its state, its
    /// parent, its continuation and whether it has a commit task, a cleanup task and a task that
    /// reads the stage result.
    pub(crate) async fn tree_node(&self) -> TreeNode {
        let job = self.inner.job_execution_state.read().await;
        let node = TreeNode {
            state: job.state,
            parent: self.inner.parent_id,
            has_commit: job.task_graph.has_commit_task(),
            has_cleanup: job.task_graph.has_cleanup_task(),
            num_active_children: 0,
            continuation_id: self.continuation_id(),
            reads_stage_result: job.task_graph.reads_stage_result(),
            result_sizes: ResultSizes::default(),
        };
        drop(job);
        node
    }

    /// # Returns
    ///
    /// The indices of the job's ready tasks on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    pub(crate) async fn get_ready_task_indices(&self) -> Result<Vec<TaskIndex>, CacheError> {
        let job = self.inner.job_execution_state.read_running().await?;
        let ready_task_indices = job.task_graph.get_all_ready_task_indices().await;
        drop(job);
        Ok(ready_task_indices)
    }

    /// Applies a transition that the tree's committer has written to the database to the cached
    /// job.
    ///
    /// A job that the transition deactivates gets its non-terminal tasks cancelled; a job that
    /// leaves [`JobState::Running`] or is deactivated drops its tasks' prepared children and the
    /// stage result, and releases its regular tasks. A job that doesn't succeed any more drops its
    /// maps, and wakes the cleaner that deletes those that are stored.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::CacheDbDivergence`], as [`CacheError::Internal`], if the cached state is
    ///   not `from`.
    pub(crate) async fn apply_tree_state(
        &self,
        from: JobState,
        to: JobState,
    ) -> Result<(), CacheError> {
        let jcb = &self.inner;
        let mut job = if let Some(job) = jcb.job_execution_state.try_write() {
            job
        } else {
            // A pause that the service's shutdown ends lets the apply go on, as it would without
            // the hook.
            let _ = jcb
                .hooks
                .hit(HookPoint::TreeStateApplyLockContended, || {
                    jcb.hook_context(None)
                })
                .await;
            jcb.job_execution_state.write().await
        };
        if job.state != from {
            return Err(InternalError::CacheDbDivergence {
                job_id: jcb.id,
                expected: from,
                actual: job.state,
            }
            .into());
        }
        job.state = to;
        let is_deactivated = matches!(
            to,
            JobState::Failed | JobState::Cancelled | JobState::CleanupReady
        ) && matches!(
            from,
            JobState::Ready | JobState::Running | JobState::CommitReady
        );
        if is_deactivated {
            job.task_graph.cancel_non_terminal().await;
        }
        if from == JobState::Running || is_deactivated {
            job.task_graph.clear_prepared_children().await;
            job.task_graph.finalize();
            jcb.stage_result.clear();
        }
        drop(job);
        if from == JobState::Running {
            jcb.left_running.notify_waiters();
        }
        if matches!(
            to,
            JobState::Failed | JobState::Cancelled | JobState::CleanupReady
        ) {
            if let Some(maps) = &jcb.maps {
                maps.cancel();
            }
            jcb.tree.notify_map_cleaner(jcb.id);
        }
        if to.is_terminal() {
            jcb.ended.notify_waiters();
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The control block of a provisional root job, whose job-level events go to `tree`, in
    /// `job_execution_state`, which defines `aggregators`.
    fn new_provisional_root(
        id: JobId,
        owner_id: ResourceGroupId,
        aggregators: JobAggregators,
        hooks: TestHooks,
        tree: TreeControlBlock,
        job_execution_state: JobExecutionState<
            InboundQueueSenderType,
            TaskInstancePoolConnectorType,
        >,
    ) -> Self {
        let num_tasks = job_execution_state
            .num_incomplete_tasks
            .load(Ordering::Relaxed);
        let control_task_indices = job_execution_state.task_graph.control_task_indices();
        let visibility = Visibility::Provisional;
        Self {
            inner: Arc::new(JobControlBlock {
                id,
                owner_id,
                parent_id: None,
                depth: 0,
                is_committed: AtomicBool::new(false),
                child_job_quota: ChildJobQuota::default(),
                continuation_id: OnceLock::new(),
                stage_result: StageResult::default(),
                maps: JobMaps::create(id, num_tasks, &aggregators, &tree, visibility),
                control_task_indices,
                aggregators,
                hooks,
                tree,
                ended: Notify::new(),
                left_running: Notify::new(),
                job_execution_state: JobExecutionStateHandle {
                    inner: tokio::sync::RwLock::new(job_execution_state),
                },
            }),
        }
    }

    /// Prepares `reported_children`, the children of a success report with `task_outputs`, while no
    /// other report with children of the job is in flight.
    ///
    /// The preparation proceeds as follows:
    ///
    /// * The report locks the job's child job quota. It waits holding no other lock.
    /// * The job's reports with children are serialized once they reach the quota's lock, in the
    ///   order they reach it.
    /// * The report is admitted if the job is still running and the task instance can still succeed
    ///   with it.
    /// * If the task has already terminated, the task instance is removed from the instance pool,
    ///   as it is for a report without children.
    /// * The children are checked against the job's per-job child limits.
    /// * The children are decoded on the blocking pool, then built.
    /// * The aggregator IDs of the children are checked against the job's.
    ///
    /// # Returns
    ///
    /// The prepared children, which keep the job's child job quota locked, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ReportRejection::TooDeep`], as [`CacheError::ReportRejected`], if the children would be
    ///   deeper than [`MAX_DEPTH`].
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`SharedTaskControlBlock::admit_task_instance_success`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`ChildJobQuotaGuard::prepare_children`]'s errors.
    /// * [`PreparedChildren::check_aggregator_ids`]'s errors.
    ///
    /// [`ChildJobQuotaGuard::prepare_children`]:
    ///     crate::cache::child_job_quota::ChildJobQuotaGuard::prepare_children
    async fn prepare_children(
        &self,
        task_instance_id: TaskInstanceId,
        tcb: &SharedTaskControlBlock,
        task_outputs: &[TaskOutput],
        reported_children: ReportedChildren,
    ) -> Result<PreparedChildren<'_>, CacheError> {
        let jcb = &self.inner;
        let child_depth = self.child_depth();
        if child_depth > MAX_DEPTH {
            return Err(ReportRejection::TooDeep {
                depth: child_depth,
                limit: MAX_DEPTH,
            }
            .into());
        }
        let child_job_quota_guard = jcb.child_job_quota.lock().await;
        let job = jcb.job_execution_state.read_running().await?;
        tcb.admit_task_instance_success(task_instance_id, task_outputs, &jcb.aggregators)
            .await?;
        drop(job);
        jcb.hit_hook(
            HookPoint::TaskSuccessBeforeChildrenBuild,
            Some(task_instance_id),
        )
        .await?;
        let prepared_children = child_job_quota_guard
            .prepare_children(reported_children)
            .await?;
        prepared_children.check_aggregator_ids(&jcb.aggregators)?;
        Ok(prepared_children)
    }

    /// Recovers the aggregators of the job `id`, whose task graph is `task_graph`. If its regular
    /// tasks are done, `aggregator_state` is what the job stored then.
    ///
    /// # Returns
    ///
    /// The aggregators, which share those of the job's ancestors with `parent`, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if `are_tasks_done`, and the job's tasks could use
    ///   aggregators, but `aggregator_state` is [`None`].
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::check_child`]'s errors, as [`DbError::CorruptedDbState`], if the task
    ///   graph's aggregators aren't numbered after those of `parent`.
    /// * [`JobAggregators::restore`]'s errors.
    fn recover_aggregators(
        id: JobId,
        task_graph: &SubmittedTaskGraph,
        are_tasks_done: bool,
        aggregator_state: Option<&JobAggregatorState>,
        parent: Option<&Self>,
    ) -> Result<JobAggregators, DbError> {
        let no_aggregators = JobAggregators::default();
        let parent_aggregators = parent.map_or(&no_aggregators, Self::aggregators);
        let descriptors = task_graph.get_aggregators();
        parent_aggregators
            .check_child(task_graph.get_first_aggregator_id(), descriptors)
            .map_err(|error| DbError::CorruptedDbState(format!("job `{id}`: {error}")))?;
        let aggregators = JobAggregators::create(id, descriptors, Some(parent_aggregators));
        match aggregator_state {
            Some(aggregator_state) => aggregators.restore(aggregator_state)?,
            None if are_tasks_done && !aggregators.is_empty() => {
                return Err(DbError::CorruptedDbState(format!(
                    "job `{id}` can use aggregators, but has no aggregator state"
                )));
            }
            None => {}
        }
        Ok(aggregators)
    }

    /// Marks the task instance as succeeded with `report`, and stores the report's children, if
    /// any, in the task.
    ///
    /// # Returns
    ///
    /// The current [`JobState`] after the operation on success (see
    /// [`Self::succeed_task_instance`]).
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskGraphCorrupted`], as [`CacheError::Internal`], if no incomplete tasks
    ///   remain while new ready tasks are generated.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`SharedTaskControlBlock::succeed_task_instance`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    /// * [`TaskGraph::read_output_payloads`]'s errors.
    /// * [`Self::submit_event_and_wait_for_reply`]'s errors.
    /// * [`AtomicUsize::try_update`]'s errors, as [`InternalError::TaskGraphCorrupted`], if the
    ///   job's count of incomplete tasks is already 0.
    async fn apply_task_instance_success(
        &self,
        task_instance_id: TaskInstanceId,
        tcb: &SharedTaskControlBlock,
        report: PreparedSuccessReport<'_>,
    ) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let has_children = report.prepared_children.is_some();
        let job = jcb.job_execution_state.read_running().await?;
        let SucceededTask {
            ready_child_indices: ready_task_indices,
            raised_maps,
            partial_mutation_guard,
        } = tcb
            .succeed_task_instance(
                task_instance_id,
                report,
                &jcb.aggregators,
                || -> PartialMutationGuard<'_> {
                    jcb.partial_mutation_guard(TaskId::Index(tcb.index()), task_instance_id)
                },
                &jcb.hooks,
                || -> HookContext { jcb.hook_context(Some(task_instance_id)) },
            )
            .await?;
        jcb.hit_hook(HookPoint::TaskSuccessAfterTcbFlip, Some(task_instance_id))
            .await?;
        // NOTE: `try_update` returns the previous value, so the new count is the returned value
        // minus 1.
        //
        // `AcqRel` orders every sibling's output and prepared-children writes before the last
        // reporter reads them below.
        let num_incomplete_tasks = job
            .num_incomplete_tasks
            .try_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |count| -> Option<usize> { count.checked_sub(1) },
            )
            .map(|previous| previous - 1)
            .map_err(|_| {
                InternalError::TaskGraphCorrupted("incomplete-task counter underflow".to_owned())
            })?;

        let is_unblocking = !ready_task_indices.is_empty();
        if is_unblocking {
            if num_incomplete_tasks == 0 {
                return Err(InternalError::TaskGraphCorrupted(
                    "no incomplete tasks while new ready task indices are generated".to_owned(),
                )
                .into());
            }
            jcb.send_tasks_ready(&job.inbound_queue_sender, ready_task_indices)
                .await?;
        }

        if has_children && let Some(maps) = &jcb.maps {
            maps.keep_pairs();
        }

        if let Some(raised_maps) = raised_maps {
            let state = job.state;
            drop(job);
            jcb.hit_hook(
                HookPoint::TaskSuccessBeforeMapsApply,
                Some(task_instance_id),
            )
            .await?;
            // The maps are applied from this call on, even if nobody waits for them.
            let is_applied = raised_maps.apply();
            partial_mutation_guard.disarm();
            is_applied.await;
            return Ok(state);
        }

        if is_unblocking || num_incomplete_tasks != 0 {
            partial_mutation_guard.disarm();
            return Ok(job.state);
        }

        let outputs = job.task_graph.read_output_payloads().await?;
        let children = job.task_graph.take_prepared_children().await;
        drop(job);
        jcb.hit_hook(
            HookPoint::TaskSuccessBeforeOutputsCommit,
            Some(task_instance_id),
        )
        .await?;
        self.submit_event_and_wait_for_reply(
            TreeEventKind::RegularTasksDone { outputs, children },
            Some(partial_mutation_guard),
        )
        .await
    }

    /// Submits an event of `kind` of this job to the job's tree, disarms `partial_mutation_guard`,
    /// if any, once the event is submitted, and waits for the committer's reply.
    ///
    /// # Returns
    ///
    /// The job's state after the committer applied the event on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UntrackedLiveJob`], as [`CacheError::Internal`], if the tree no longer
    ///   tracks the job while its cached state accepts the event.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TreeControlBlock::submit`]'s errors.
    /// * [`StateRequirement::ensure_met`](crate::cache::tree::StateRequirement::ensure_met)'s
    ///   errors, as [`CacheError::StaleState`], if the tree no longer tracks the job, which is then
    ///   terminal and gets the error that its cached state calls for.
    ///
    /// ## Forwarded from values
    ///
    /// * The [`StaleStateError`] of the committer's [`TreeEventOutcome::Stale`] reply, as
    ///   [`CacheError::StaleState`], if the job's state does not accept the event.
    async fn submit_event_and_wait_for_reply(
        &self,
        kind: TreeEventKind,
        partial_mutation_guard: Option<PartialMutationGuard<'_>>,
    ) -> Result<JobState, CacheError> {
        let jcb = &self.inner;
        let state_requirement = kind.state_requirement();
        let reply = jcb.tree.submit(TreeEvent {
            job_id: jcb.id,
            kind,
        });
        if let Some(partial_mutation_guard) = partial_mutation_guard {
            partial_mutation_guard.disarm();
        }
        // The submitted event belongs to the committer, so a pause that the service's shutdown ends
        // lets the wait for its reply go on, as it would without the hook.
        let _ = jcb
            .hooks
            .hit(HookPoint::JobEventAfterSubmit, || jcb.hook_context(None))
            .await;
        match reply.await? {
            TreeEventOutcome::Applied(state) => Ok(state),
            // yscope-linter: allow(errors-doc-opaque): the committer's stale-state error is
            // documented
            TreeEventOutcome::Stale(error) => Err(error.into()),
            TreeEventOutcome::Untracked => {
                let state = self.state().await;
                match state_requirement.ensure_met(state) {
                    Err(error) => Err(error.into()),
                    Ok(()) => Err(InternalError::UntrackedLiveJob {
                        job_id: jcb.id,
                        state,
                    }
                    .into()),
                }
            }
        }
    }

    /// Creates a task instance for a regular task in the job and registers it in the task instance
    /// pool.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::TaskIndexOutOfBound`] if the task index is out of range.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_running`]'s errors.
    /// * [`SharedTaskControlBlock::register_task_instance`]'s errors.
    /// * [`JobControlBlock::hit_hook`]'s errors.
    /// * [`TaskInstancePoolConnector::register_task_instance`]'s errors.
    async fn create_regular_task_instance(
        jcb: &JobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        task_index: TaskIndex,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, CacheError> {
        let job = jcb.job_execution_state.read_running().await?;
        let tcb = job
            .task_graph
            .get_task_control_block(task_index)
            .ok_or(InternalError::TaskIndexOutOfBound)?;
        let task_instance_id = job
            .task_instance_pool_connector
            .get_next_available_task_instance_id();
        let execution_context = tcb
            .register_task_instance(
                task_instance_id,
                &jcb.aggregators,
                jcb.stage_result.get().as_deref(),
            )
            .await?;

        let partial_mutation_guard =
            jcb.partial_mutation_guard(TaskId::Index(task_index), task_instance_id);
        jcb.hit_hook(
            HookPoint::CreateInstanceBeforePoolSend,
            Some(task_instance_id),
        )
        .await?;
        let registration = TaskInstanceMetadata {
            resource_group_id: jcb.owner_id,
            job_id: jcb.id,
            task_id: TaskId::Index(task_index),
            task_instance_id,
            execution_manager_id,
            soft_timeout_ddl: SystemTime::now().checked_add(Duration::from_millis(
                execution_context.timeout_policy.soft_timeout_ms,
            )),
            class: jcb.task_class(task_index),
        };
        job.task_instance_pool_connector
            .register_task_instance(tcb.clone(), registration)
            .await?;
        partial_mutation_guard.disarm();

        // The lock is intentionally held until just before return so all TCB accesses observe a
        // consistent state within the lock's scope.
        drop(job);
        Ok(execution_context)
    }

    /// Creates a task instance for the commit task and registers it in the task instance pool.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UndefinedCommitTask`] if the job has no commit task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_commit_ready`]'s errors.
    /// * [`TaskGraph::read_output_payloads`]'s errors.
    /// * [`SharedTerminationTaskControlBlock::register_task_instance`]'s errors.
    /// * [`TaskInstancePoolConnector::register_termination_task_instance`]'s errors.
    /// * [`SerializedTaskOutputs::serialize_with_aggregator_values`]'s errors, as
    ///   [`InternalError::TaskOutputs`].
    async fn create_commit_task_instance(
        jcb: &JobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, CacheError> {
        let job = jcb.job_execution_state.read_commit_ready().await?;
        let commit_tcb = job
            .task_graph
            .get_commit_task_control_block()
            .ok_or(InternalError::UndefinedCommitTask)?;
        let task_graph_outputs = job.task_graph.read_output_payloads().await?;
        let serialized_task_io = SerializedTaskOutputs::serialize_with_aggregator_values(
            &task_graph_outputs,
            &jcb.aggregators.owned_values(),
        )
        .map_err(InternalError::TaskOutputs)?
        .to_raw();
        let task_instance_id = job
            .task_instance_pool_connector
            .get_next_available_task_instance_id();
        let (tdl_context, timeout_policy) = commit_tcb
            .register_task_instance(task_instance_id, &serialized_task_io)
            .await?;

        let partial_mutation_guard = jcb.partial_mutation_guard(TaskId::Commit, task_instance_id);
        let registration = TaskInstanceMetadata {
            resource_group_id: jcb.owner_id,
            job_id: jcb.id,
            task_id: TaskId::Commit,
            task_instance_id,
            execution_manager_id,
            soft_timeout_ddl: SystemTime::now()
                .checked_add(Duration::from_millis(timeout_policy.soft_timeout_ms)),
            class: TaskClass::Regular,
        };
        job.task_instance_pool_connector
            .register_termination_task_instance(commit_tcb.clone(), registration)
            .await?;
        partial_mutation_guard.disarm();

        drop(job);
        Ok(ExecutionContext {
            task_instance_id,
            tdl_context,
            timeout_policy,
            serialized_task_io,
            num_aggregators: 0,
        })
    }

    /// Creates a task instance for the cleanup task and registers it in the task instance pool.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UndefinedCleanupTask`] if the job has no cleanup task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobExecutionStateHandle::read_cleanup_ready`]'s errors.
    /// * [`SharedTerminationTaskControlBlock::register_task_instance`]'s errors.
    /// * [`TaskInstancePoolConnector::register_termination_task_instance`]'s errors.
    async fn create_cleanup_task_instance(
        jcb: &JobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, CacheError> {
        let job = jcb.job_execution_state.read_cleanup_ready().await?;
        let cleanup_tcb = job
            .task_graph
            .get_cleanup_task_control_block()
            .ok_or(InternalError::UndefinedCleanupTask)?;
        let task_instance_id = job
            .task_instance_pool_connector
            .get_next_available_task_instance_id();
        let (tdl_context, timeout_policy) = cleanup_tcb
            .register_task_instance(task_instance_id, &[])
            .await?;

        let partial_mutation_guard = jcb.partial_mutation_guard(TaskId::Cleanup, task_instance_id);
        let registration = TaskInstanceMetadata {
            resource_group_id: jcb.owner_id,
            job_id: jcb.id,
            task_id: TaskId::Cleanup,
            task_instance_id,
            execution_manager_id,
            soft_timeout_ddl: SystemTime::now()
                .checked_add(Duration::from_millis(timeout_policy.soft_timeout_ms)),
            class: TaskClass::Regular,
        };
        job.task_instance_pool_connector
            .register_termination_task_instance(cleanup_tcb.clone(), registration)
            .await?;
        partial_mutation_guard.disarm();

        drop(job);
        Ok(ExecutionContext {
            task_instance_id,
            tdl_context,
            timeout_policy,
            serialized_task_io: Vec::new(),
            num_aggregators: 0,
        })
    }
}

/// The stage result of a job, which is read for the first task instance that needs it, and kept
/// while the job runs.
#[derive(Default)]
pub(crate) struct StageResult {
    is_reading: tokio::sync::Mutex<()>,
    payload: std::sync::Mutex<Option<Arc<[u8]>>>,
}

impl StageResult {
    /// Reads the payload of the task input with `read`, unless it is there already. Callers that
    /// come meanwhile wait for the running read.
    ///
    /// # Type Parameters
    ///
    /// * `ErrorType` - The type of the error of `read`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * The error of `read`.
    pub(crate) async fn read_once<ErrorType>(
        &self,
        read: impl Future<Output = Result<Vec<u8>, ErrorType>>,
    ) -> Result<(), ErrorType> {
        let is_reading = self.is_reading.lock().await;
        if self.get().is_none() {
            let payload = read.await?;
            *self.lock() = Some(payload.into());
        }
        drop(is_reading);
        Ok(())
    }

    fn get(&self) -> Option<Arc<[u8]>> {
        self.lock().clone()
    }

    fn clear(&self) {
        *self.lock() = None;
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Arc<[u8]>>> {
        self.payload
            .lock()
            .expect("the payload's mutex should not be poisoned")
    }
}

/// Whether a cached job is visible to client job requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    /// The database write that inserts the job's row has not committed yet, or the job's creator
    /// has not marked the job committed since: client job requests treat the job as absent.
    Provisional,

    /// The job's row is durable and client job requests see the job.
    Committed,
}

/// The control block for a job.
///
/// This struct holds the immutable identity of a job and its place in its tree, its visibility, its
/// child job quota, its aggregators, its maps, its test hooks, the control block of its tree, and a
/// handle to its execution state. All other mutable state and the connectors live inside
/// [`JobExecutionState`] and are protected by the read-write lock in [`JobExecutionStateHandle`].
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
struct JobControlBlock<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    id: JobId,
    owner_id: ResourceGroupId,
    parent_id: Option<JobId>,
    depth: u32,
    is_committed: AtomicBool,
    child_job_quota: ChildJobQuota,

    /// The child whose result is the job's. Set when the job's children join its tree, if one of
    /// them is the continuation.
    continuation_id: OnceLock<JobId>,

    stage_result: StageResult,

    aggregators: JobAggregators,
    maps: Option<JobMaps>,
    control_task_indices: Vec<TaskIndex>,
    hooks: TestHooks,
    tree: TreeControlBlock,

    /// Notified when the job gets into a terminal state.
    ended: Notify,

    /// Notified when the job leaves [`JobState::Running`].
    left_running: Notify,

    job_execution_state:
        JobExecutionStateHandle<InboundQueueSenderType, TaskInstancePoolConnectorType>,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> JobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    /// Enqueues ready tasks of the job, each in the lane of its class.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueSender::send_control_task_ready`]'s errors.
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    async fn send_tasks_ready(
        &self,
        sender: &InboundQueueSenderType,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        let (control, regular): (Vec<_>, Vec<_>) = task_indices
            .into_iter()
            .partition(|task_index| self.task_class(*task_index) == TaskClass::Control);
        if !control.is_empty() {
            sender
                .send_control_task_ready(self.owner_id, self.id, control)
                .await?;
        }
        if !regular.is_empty() {
            sender
                .send_task_ready(self.owner_id, self.id, regular)
                .await?;
        }
        Ok(())
    }

    fn task_class(&self, task_index: TaskIndex) -> TaskClass {
        if self.control_task_indices.binary_search(&task_index).is_ok() {
            TaskClass::Control
        } else {
            TaskClass::Regular
        }
    }

    /// Fires the job's hooks at `point` for this job.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TestHooks::hit`]'s errors.
    async fn hit_hook(
        &self,
        point: HookPoint,
        task_instance_id: Option<TaskInstanceId>,
    ) -> Result<(), CacheError> {
        Ok(self
            .hooks
            .hit(point, || self.hook_context(task_instance_id))
            .await?)
    }

    /// # Returns
    ///
    /// The hook context of this job, for a hit about `task_instance_id`, if any.
    fn hook_context(&self, task_instance_id: Option<TaskInstanceId>) -> HookContext {
        HookContext {
            task_instance_id,
            ..HookContext::job(self.id)
        }
    }

    /// # Returns
    ///
    /// A guard over a mutation of this job for the task instance `task_instance_id` of `task_id`.
    const fn partial_mutation_guard(
        &self,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
    ) -> PartialMutationGuard<'_> {
        PartialMutationGuard::for_task_instance(
            self.tree.shutdown_handle(),
            self.id,
            task_id,
            task_instance_id,
        )
    }
}

/// A concurrency-safe handle to a job's execution state.
///
/// This type wraps [`JobExecutionState`] in a read-write lock and provides controlled access to it.
/// Most accessors validate the job state before returning a guard; [`Self::read_state`],
/// [`Self::read`] and [`Self::write`] do not, for callers that check the state themselves.
///
/// # Type Parameters
///
/// * `R` - The type of the inbound queue sender, forwarded to [`JobExecutionState`]'s
///   `InboundQueueSenderType`.
/// * `T` - The type of the task instance pool connector, forwarded to [`JobExecutionState`]'s
///   `TaskInstancePoolConnectorType`.
///
/// Single-character names are used to:
///
/// * Reduce verbosity while preserving consistency with the underlying type.
/// * Avoid formatting issues, as `rustfmt` does not handle line wrapping well when using more
///   descriptive type parameter names in this particular struct.
struct JobExecutionStateHandle<R: InboundQueueSender, T: TaskInstancePoolConnector> {
    inner: tokio::sync::RwLock<JobExecutionState<R, T>>,
}

impl<R: InboundQueueSender, T: TaskInstancePoolConnector> JobExecutionStateHandle<R, T> {
    /// # Returns
    ///
    /// The current job state.
    async fn read_state(&self) -> JobState {
        self.inner.read().await.state
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state, whatever the job state.
    async fn read(&self) -> RwLockReadGuard<'_, JobExecutionState<R, T>> {
        self.inner.read().await
    }

    /// # Returns
    ///
    /// A writer guard of the underlying job execution state, whatever the job state.
    async fn write(&self) -> RwLockWriteGuard<'_, JobExecutionState<R, T>> {
        self.inner.write().await
    }

    /// # Returns
    ///
    /// A writer guard of the underlying job execution state, whatever the job state, or [`None`] if
    /// the lock is held.
    fn try_write(&self) -> Option<RwLockWriteGuard<'_, JobExecutionState<R, T>>> {
        self.inner.try_write().ok()
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_and_read`]'s errors, with [`JobExecutionState::ensure_running`] as the
    ///   validator.
    async fn read_running(
        &self,
    ) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        self.validate_and_read(JobExecutionState::ensure_running)
            .await
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_and_read`]'s errors, with [`JobExecutionState::ensure_commit_ready`] as
    ///   the validator.
    async fn read_commit_ready(
        &self,
    ) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        self.validate_and_read(JobExecutionState::ensure_commit_ready)
            .await
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_and_read`]'s errors, with [`JobExecutionState::ensure_cleanup_ready`] as
    ///   the validator.
    async fn read_cleanup_ready(
        &self,
    ) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        self.validate_and_read(JobExecutionState::ensure_cleanup_ready)
            .await
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_and_read`]'s errors, with [`JobExecutionState::ensure_succeeded`] as the
    ///   validator.
    async fn read_succeeded(
        &self,
    ) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        self.validate_and_read(JobExecutionState::ensure_succeeded)
            .await
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_and_read`]'s errors, with [`JobExecutionState::ensure_ready`] as the
    ///   validator.
    async fn read_ready(&self) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        self.validate_and_read(JobExecutionState::ensure_ready)
            .await
    }

    /// # Returns
    ///
    /// A reader guard of the underlying job execution state on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * `validator`'s errors.
    async fn validate_and_read(
        &self,
        validator: fn(&JobExecutionState<R, T>) -> Result<(), CacheError>,
    ) -> Result<RwLockReadGuard<'_, JobExecutionState<R, T>>, CacheError> {
        let guard = self.inner.read().await;
        validator(&guard)?;
        Ok(guard)
    }
}

/// Represents the execution state of a job.
///
/// This struct holds all mutable job state, including the task graph, connectors, and inbound-queue
/// sender, so that concurrent access is synchronized through [`JobExecutionStateHandle`]'s
/// read-write lock.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
struct JobExecutionState<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    state: JobState,
    task_graph: TaskGraph,
    num_incomplete_tasks: AtomicUsize,
    inbound_queue_sender: InboundQueueSenderType,
    task_instance_pool_connector: TaskInstancePoolConnectorType,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> JobExecutionState<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    /// Factory function.
    ///
    /// Builds the task graph of `job_submission`, a root job's submission, for a job in `state`.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The created [`JobExecutionState`].
    /// * The compressed serializations of `job_submission`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraph::from_parts`]'s errors.
    async fn create_root(
        state: JobState,
        job_submission: ValidatedJobSubmission,
        inbound_queue_sender: InboundQueueSenderType,
        task_instance_pool_connector: TaskInstancePoolConnectorType,
    ) -> Result<(Self, ValidatedCompressedJobSubmission), CacheError> {
        let num_tasks = job_submission.task_graph().get_num_tasks();
        let (submitted_task_graph, task_graph_input, compressed_job_submission) =
            job_submission.into_parts();
        let task_graph = TaskGraph::from_parts(submitted_task_graph, task_graph_input).await?;
        let job_execution_state = Self {
            state,
            task_graph,
            num_incomplete_tasks: AtomicUsize::new(num_tasks),
            inbound_queue_sender,
            task_instance_pool_connector,
        };
        Ok((job_execution_state, compressed_job_submission))
    }

    /// Ensures that the job is currently in the [`JobState::Running`] state.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::JobNotStarted`], as [`CacheError::Internal`], if the job hasn't been
    ///   started yet.
    /// * [`StaleStateError::JobNoLongerRunning`], as [`CacheError::StaleState`], if the job is no
    ///   longer running.
    fn ensure_running(&self) -> Result<(), CacheError> {
        if !self.state.is_running() {
            if matches!(self.state, JobState::Ready) {
                return Err(InternalError::JobNotStarted.into());
            }
            return Err(StaleStateError::JobNoLongerRunning.into());
        }
        Ok(())
    }

    /// Ensures that the job is currently in the [`JobState::CommitReady`] state.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UnexpectedJobState`], as [`CacheError::Internal`], if the job is in an
    ///   unexpected state.
    /// * [`StaleStateError::JobNoLongerCommitReady`], as [`CacheError::StaleState`], if the job is
    ///   not commit-ready and the request is stale.
    fn ensure_commit_ready(&self) -> Result<(), CacheError> {
        if !matches!(self.state, JobState::CommitReady) {
            if self.state.is_terminal()
                || matches!(
                    self.state,
                    JobState::CleanupReady | JobState::BlockingOnChildren
                )
            {
                return Err(StaleStateError::JobNoLongerCommitReady.into());
            }
            return Err(InternalError::UnexpectedJobState {
                current: self.state,
                expected: JobState::CommitReady,
            }
            .into());
        }
        Ok(())
    }

    /// Ensures that the job is currently in the [`JobState::CleanupReady`] state.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::UnexpectedJobState`], as [`CacheError::Internal`], if the job is in an
    ///   unexpected state.
    /// * [`StaleStateError::JobNoLongerCleanupReady`], as [`CacheError::StaleState`], if the job is
    ///   not cleanup-ready and the request is stale.
    fn ensure_cleanup_ready(&self) -> Result<(), CacheError> {
        if !matches!(self.state, JobState::CleanupReady) {
            if self.state.is_terminal() || matches!(self.state, JobState::BlockingOnChildren) {
                return Err(StaleStateError::JobNoLongerCleanupReady.into());
            }
            return Err(InternalError::UnexpectedJobState {
                current: self.state,
                expected: JobState::CleanupReady,
            }
            .into());
        }
        Ok(())
    }

    /// Ensures that the job is currently in the [`JobState::Succeeded`] state.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StaleStateError::JobNotSucceeded`], as [`CacheError::StaleState`], if the job is not in
    ///   [`JobState::Succeeded`].
    fn ensure_succeeded(&self) -> Result<(), CacheError> {
        if !matches!(self.state, JobState::Succeeded) {
            return Err(StaleStateError::JobNotSucceeded(self.state).into());
        }
        Ok(())
    }

    /// Ensures that the job is currently in [`JobState::Ready`] state.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StaleStateError::JobAlreadyStarted`], as [`CacheError::StaleState`], if the job has
    ///   already started.
    fn ensure_ready(&self) -> Result<(), CacheError> {
        if !matches!(self.state, JobState::Ready) {
            return Err(StaleStateError::JobAlreadyStarted.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::pin::pin;

    use spider_core::job::JobState;
    use spider_core::task::ExecutionPolicy;
    use spider_core::task::TdlContext;
    use spider_core::task::TerminationTaskDescriptor;
    use spider_core::types::id::JobId;
    use spider_utils::shutdown::ShutdownHandle;

    use super::*;
    use crate::cache::error::CacheError;
    use crate::cache::error::InternalError;
    use crate::cache::tree::ChildJobUsage;
    use crate::db::JobLineage;
    use crate::db::StoredJobResults;
    use crate::job_submission::create_validated_submission;
    use crate::state::test_utils::MockInboundQueueSender;
    use crate::state::test_utils::MockTaskInstancePoolConnector;
    use crate::state::test_utils::TestJcb;
    use crate::state::test_utils::create_test_checked_success_report;
    use crate::state::test_utils::create_test_child_submission;
    use crate::state::test_utils::create_test_child_submission_with_independent_tasks;
    use crate::state::test_utils::create_test_jcb;
    use crate::state::test_utils::create_test_jcb_with_execution_policy;
    use crate::state::test_utils::create_test_jcb_with_independent_tasks;
    use crate::state::test_utils::create_test_prepared_child;
    use crate::state::test_utils::create_test_prepared_child_from_submission;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::state::test_utils::create_test_task_graph_with_termination_tasks;
    use crate::state::test_utils::is_pending;
    #[cfg(feature = "test-hooks")]
    use crate::test_hooks::HookAction;
    #[cfg(feature = "test-hooks")]
    use crate::test_hooks::HookCount;
    #[cfg(feature = "test-hooks")]
    use crate::test_hooks::HookFilter;

    const JOB_ID: JobId = JobId::from(1);
    const TASK_INSTANCE_ID: TaskInstanceId = 1;
    const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

    #[tokio::test]
    async fn apply_tree_state_rejects_a_from_state_that_is_not_cached() {
        let (jcb, _receivers) = create_test_jcb(JOB_ID).await;

        let result = jcb
            .apply_tree_state(JobState::Running, JobState::Succeeded)
            .await;
        assert!(
            matches!(
                result,
                Err(CacheError::Internal(InternalError::CacheDbDivergence {
                    expected: JobState::Running,
                    actual: JobState::Ready,
                    ..
                }))
            ),
            "an apply from a state that is not cached gave {result:?}"
        );
        assert_eq!(jcb.state().await, JobState::Ready);
    }

    #[tokio::test]
    async fn apply_tree_state_cancels_tasks_on_deactivation_and_releases_tasks_on_leaving_running()
    -> anyhow::Result<()> {
        for (from, to, is_cancelled, is_released) in [
            (JobState::Ready, JobState::Running, false, false),
            (JobState::Running, JobState::CommitReady, false, true),
            (JobState::Running, JobState::Failed, true, true),
            (JobState::Ready, JobState::Cancelled, true, true),
        ] {
            let (jcb, _receivers) = create_test_jcb(JOB_ID).await;
            if from == JobState::Running {
                jcb.apply_tree_state(JobState::Ready, JobState::Running)
                    .await?;
            }
            let tcb = jcb
                .inner
                .job_execution_state
                .read()
                .await
                .task_graph
                .get_task_control_block(0)
                .expect("the job should have a task 0");

            jcb.apply_tree_state(from, to).await?;
            assert_eq!(tcb.is_terminal().await, is_cancelled, "{from} to {to}");
            let is_task_released = jcb
                .inner
                .job_execution_state
                .read()
                .await
                .task_graph
                .get_task_control_block(0)
                .is_none();
            assert_eq!(is_task_released, is_released, "{from} to {to}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_report_with_children_waits_for_the_quota_lock_holding_no_other_lock()
    -> anyhow::Result<()> {
        let jcb = create_running_test_jcb(JOB_ID).await?;
        register_test_task_instance(&jcb, 0, TASK_INSTANCE_ID).await?;
        let tcb = task_control_block(&jcb, 0).await;
        let child_job_quota_guard = jcb.inner.child_job_quota.lock().await;

        let mut report = pin!(jcb.succeed_task_instance(
            TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(0)]
            ),
        ));
        assert!(
            is_pending(report.as_mut()).await,
            "the report should wait for the quota lock"
        );
        assert!(
            !is_pending(pin!(jcb.inner.job_execution_state.write()).as_mut()).await,
            "a waiting report should hold no lock of the job"
        );
        assert!(
            !is_pending(pin!(tcb.is_terminal()).as_mut()).await,
            "a waiting report should hold no lock of its task"
        );
        assert_eq!(tcb.num_prepared_children().await, 0);

        drop(child_job_quota_guard);
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, report).await??,
            JobState::Running
        );
        assert_eq!(tcb.num_prepared_children().await, 1);
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage {
                count: 1,
                num_continuations: 0,
                size: create_test_child_submission(0).size(),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_report_without_children_succeeds_while_the_quota_is_locked() -> anyhow::Result<()> {
        let jcb = create_running_test_jcb(JOB_ID).await?;
        register_test_task_instance(&jcb, 0, TASK_INSTANCE_ID).await?;
        let _child_job_quota_guard = jcb.inner.child_job_quota.lock().await;

        let report = pin!(jcb.succeed_task_instance(
            TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(vec![vec![0u8; 4]], Vec::new()),
        ));
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, report).await??,
            JobState::Running
        );
        Ok(())
    }

    #[tokio::test]
    async fn reports_with_children_of_different_jobs_do_not_wait_on_each_other()
    -> anyhow::Result<()> {
        const OTHER_JOB_ID: JobId = JobId::from(2);
        const OTHER_TASK_INSTANCE_ID: TaskInstanceId = 2;

        let jcb = create_running_test_jcb(JOB_ID).await?;
        let other_jcb = create_running_test_jcb(OTHER_JOB_ID).await?;
        register_test_task_instance(&jcb, 0, TASK_INSTANCE_ID).await?;
        register_test_task_instance(&other_jcb, 0, OTHER_TASK_INSTANCE_ID).await?;
        let report_with_child = || {
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(0)],
            )
        };
        let child_job_quota_guard = jcb.inner.child_job_quota.lock().await;

        let mut report = pin!(jcb.succeed_task_instance(TASK_INSTANCE_ID, 0, report_with_child()));
        assert!(
            is_pending(report.as_mut()).await,
            "the report should wait for its job's quota lock"
        );
        let other_report =
            pin!(other_jcb.succeed_task_instance(OTHER_TASK_INSTANCE_ID, 0, report_with_child()));
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, other_report).await??,
            JobState::Running
        );
        assert!(
            is_pending(report.as_mut()).await,
            "the report should still wait for its job's quota lock"
        );

        drop(child_job_quota_guard);
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, report).await??,
            JobState::Running
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_stale_report_with_children_counts_nothing_and_unlocks_the_quota()
    -> anyhow::Result<()> {
        let jcb = create_running_test_jcb(JOB_ID).await?;
        register_test_task_instance(&jcb, 0, TASK_INSTANCE_ID).await?;
        let tcb = task_control_block(&jcb, 0).await;
        assert!(tcb.force_remove_task_instance(TASK_INSTANCE_ID).await);

        let result = tokio::time::timeout(
            WAIT_TIMEOUT,
            pin!(jcb.succeed_task_instance(
                TASK_INSTANCE_ID,
                0,
                create_test_checked_success_report(
                    vec![vec![0u8; 4]],
                    vec![create_test_child_submission(0)]
                ),
            )),
        )
        .await?;
        assert!(
            matches!(
                result,
                Err(CacheError::StaleState(
                    StaleStateError::InvalidTaskInstanceId
                ))
            ),
            "a report of a removed instance gave {result:?}"
        );
        assert_eq!(tcb.num_prepared_children().await, 0);
        assert!(
            !is_pending(pin!(jcb.inner.child_job_quota.lock()).as_mut()).await,
            "a stale report should unlock the quota"
        );
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage::default()
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_report_with_children_queued_while_its_job_leaves_running_is_stale()
    -> anyhow::Result<()> {
        let jcb = create_running_test_jcb(JOB_ID).await?;
        register_test_task_instance(&jcb, 0, TASK_INSTANCE_ID).await?;
        let tcb = task_control_block(&jcb, 0).await;
        let child_job_quota_guard = jcb.inner.child_job_quota.lock().await;

        let mut report = pin!(jcb.succeed_task_instance(
            TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(0)]
            ),
        ));
        assert!(
            is_pending(report.as_mut()).await,
            "the report should wait for the quota lock"
        );
        tokio::time::timeout(
            WAIT_TIMEOUT,
            jcb.apply_tree_state(JobState::Running, JobState::Failed),
        )
        .await
        .expect("the job should leave running while a report waits for the quota lock")?;
        drop(child_job_quota_guard);

        let result = tokio::time::timeout(WAIT_TIMEOUT, report).await?;
        assert!(
            matches!(
                result,
                Err(CacheError::StaleState(StaleStateError::JobNoLongerRunning))
            ),
            "a report queued while its job left running gave {result:?}"
        );
        assert_eq!(tcb.num_prepared_children().await, 0);
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage::default()
        );
        Ok(())
    }

    #[cfg(feature = "test-hooks")]
    #[tokio::test]
    async fn a_report_removed_while_it_builds_counts_nothing_and_lets_the_queued_one_in()
    -> anyhow::Result<()> {
        const REMOVED_TASK_INSTANCE_ID: TaskInstanceId = 1;
        const QUEUED_TASK_INSTANCE_ID: TaskInstanceId = 2;

        let jcb = create_running_test_jcb(JOB_ID).await?;
        register_test_task_instance(&jcb, 0, REMOVED_TASK_INSTANCE_ID).await?;
        register_test_task_instance(&jcb, 1, QUEUED_TASK_INSTANCE_ID).await?;
        let removed_tcb = task_control_block(&jcb, 0).await;
        let queued_tcb = task_control_block(&jcb, 1).await;
        let build_pause = jcb.inner.hooks.arm(
            HookPoint::TaskSuccessBeforeChildrenBuild,
            HookFilter::job(JOB_ID),
            HookAction::Pause,
            HookCount::Once,
        );

        let mut removed_report = pin!(jcb.succeed_task_instance(
            REMOVED_TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![
                    create_test_child_submission(0),
                    create_test_child_submission(1)
                ],
            ),
        ));
        assert!(
            is_pending(removed_report.as_mut()).await,
            "the report should pause before it builds its children"
        );
        assert_eq!(build_pause.hits(), 1);
        let mut queued_report = pin!(jcb.succeed_task_instance(
            QUEUED_TASK_INSTANCE_ID,
            1,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(2)]
            ),
        ));
        assert!(
            is_pending(queued_report.as_mut()).await,
            "the queued report should wait for the paused report"
        );
        assert!(
            tokio::time::timeout(
                WAIT_TIMEOUT,
                removed_tcb.force_remove_task_instance(REMOVED_TASK_INSTANCE_ID),
            )
            .await
            .expect("the instance should be removed while its report builds its children")
        );

        build_pause.release();
        let result = tokio::time::timeout(WAIT_TIMEOUT, removed_report).await?;
        assert!(
            matches!(
                result,
                Err(CacheError::StaleState(
                    StaleStateError::InvalidTaskInstanceId
                ))
            ),
            "the report of the removed instance gave {result:?}"
        );
        assert_eq!(removed_tcb.num_prepared_children().await, 0);
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, queued_report).await??,
            JobState::Running
        );
        assert_eq!(queued_tcb.num_prepared_children().await, 1);
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage {
                count: 1,
                num_continuations: 0,
                size: create_test_child_submission(2).size(),
            }
        );
        Ok(())
    }

    #[cfg(feature = "test-hooks")]
    #[tokio::test]
    async fn a_report_with_children_is_stale_once_another_instance_of_its_task_succeeds()
    -> anyhow::Result<()> {
        const SUCCEEDED_TASK_INSTANCE_ID: TaskInstanceId = 1;
        const STALE_TASK_INSTANCE_ID: TaskInstanceId = 2;
        const OTHER_TASK_INSTANCE_ID: TaskInstanceId = 3;

        let (jcb, _receivers) = create_test_jcb_with_execution_policy(
            JOB_ID,
            3,
            &ExecutionPolicy {
                max_num_instances: 2,
                ..ExecutionPolicy::default()
            },
        )
        .await;
        jcb.apply_tree_state(JobState::Ready, JobState::Running)
            .await?;
        register_test_task_instance(&jcb, 0, SUCCEEDED_TASK_INSTANCE_ID).await?;
        register_test_task_instance(&jcb, 0, STALE_TASK_INSTANCE_ID).await?;
        register_test_task_instance(&jcb, 1, OTHER_TASK_INSTANCE_ID).await?;
        let tcb = task_control_block(&jcb, 0).await;
        let other_tcb = task_control_block(&jcb, 1).await;
        let build_pause = jcb.inner.hooks.arm(
            HookPoint::TaskSuccessBeforeChildrenBuild,
            HookFilter::job(JOB_ID),
            HookAction::Pause,
            HookCount::Once,
        );

        let mut stale_report = pin!(jcb.succeed_task_instance(
            STALE_TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(0)]
            ),
        ));
        assert!(
            is_pending(stale_report.as_mut()).await,
            "the report should pause before it builds its children"
        );
        assert_eq!(build_pause.hits(), 1);
        let succeeded_report = pin!(jcb.succeed_task_instance(
            SUCCEEDED_TASK_INSTANCE_ID,
            0,
            create_test_checked_success_report(vec![vec![0u8; 4]], Vec::new()),
        ));
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, succeeded_report).await??,
            JobState::Running
        );

        build_pause.release();
        let result = tokio::time::timeout(WAIT_TIMEOUT, stale_report).await?;
        assert!(
            matches!(
                result,
                Err(CacheError::StaleState(
                    StaleStateError::TaskAlreadyTerminated(TaskState::Succeeded)
                ))
            ),
            "the paused report gave {result:?}"
        );
        assert_eq!(tcb.num_prepared_children().await, 0);
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage::default()
        );
        let other_report = pin!(jcb.succeed_task_instance(
            OTHER_TASK_INSTANCE_ID,
            1,
            create_test_checked_success_report(
                vec![vec![0u8; 4]],
                vec![create_test_child_submission(1)]
            ),
        ));
        assert_eq!(
            tokio::time::timeout(WAIT_TIMEOUT, other_report).await??,
            JobState::Running
        );
        assert_eq!(other_tcb.num_prepared_children().await, 1);
        assert_eq!(
            jcb.inner.child_job_quota.applied_usage(),
            ChildJobUsage {
                count: 1,
                num_continuations: 0,
                size: create_test_child_submission(1).size(),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_report_stale_once_another_instance_of_its_task_succeeds_consumes_its_instance_id()
    -> anyhow::Result<()> {
        const SUCCEEDED_TASK_INSTANCE_ID: TaskInstanceId = 1;
        const STALE_TASK_INSTANCE_ID: TaskInstanceId = 2;

        for children in [vec![create_test_child_submission(0)], Vec::new()] {
            let (jcb, _receivers) = create_test_jcb_with_execution_policy(
                JOB_ID,
                2,
                &ExecutionPolicy {
                    max_num_instances: 2,
                    ..ExecutionPolicy::default()
                },
            )
            .await;
            jcb.apply_tree_state(JobState::Ready, JobState::Running)
                .await?;
            register_test_task_instance(&jcb, 0, SUCCEEDED_TASK_INSTANCE_ID).await?;
            register_test_task_instance(&jcb, 0, STALE_TASK_INSTANCE_ID).await?;
            let succeeded_report = pin!(jcb.succeed_task_instance(
                SUCCEEDED_TASK_INSTANCE_ID,
                0,
                create_test_checked_success_report(vec![vec![0u8; 4]], Vec::new()),
            ));
            assert_eq!(
                tokio::time::timeout(WAIT_TIMEOUT, succeeded_report).await??,
                JobState::Running
            );

            let num_children = children.len();
            let stale_report = || {
                jcb.succeed_task_instance(
                    STALE_TASK_INSTANCE_ID,
                    0,
                    create_test_checked_success_report(vec![vec![0u8; 4]], children.clone()),
                )
            };
            let result = tokio::time::timeout(WAIT_TIMEOUT, pin!(stale_report())).await?;
            assert!(
                matches!(
                    result,
                    Err(CacheError::StaleState(
                        StaleStateError::TaskAlreadyTerminated(TaskState::Succeeded)
                    ))
                ),
                "the stale report with {num_children} children gave {result:?}"
            );
            let result = tokio::time::timeout(WAIT_TIMEOUT, pin!(stale_report())).await?;
            assert!(
                matches!(
                    result,
                    Err(CacheError::StaleState(
                        StaleStateError::InvalidTaskInstanceId
                    ))
                ),
                "the resend of the stale report with {num_children} children gave {result:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn apply_tree_state_drops_the_prepared_children_of_a_job_that_leaves_running()
    -> anyhow::Result<()> {
        for to in [JobState::CommitReady, JobState::Failed, JobState::Cancelled] {
            let (jcb, _receivers) = create_test_jcb_with_independent_tasks(JOB_ID, 2).await;
            jcb.apply_tree_state(JobState::Ready, JobState::Running)
                .await?;
            let tcb = jcb
                .inner
                .job_execution_state
                .read()
                .await
                .task_graph
                .get_task_control_block(0)
                .expect("the job should have a task 0");
            let execution_context = jcb
                .create_task_instance(TaskId::Index(0), ExecutionManagerId::random())
                .await?;
            let state = jcb
                .succeed_task_instance(
                    execution_context.task_instance_id,
                    0,
                    create_test_checked_success_report(
                        vec![vec![0u8; 4]],
                        vec![create_test_child_submission(0)],
                    ),
                )
                .await?;
            assert_eq!(state, JobState::Running, "Running to {to}");
            assert_eq!(tcb.num_prepared_children().await, 1, "Running to {to}");

            jcb.apply_tree_state(JobState::Running, to).await?;
            assert_eq!(tcb.num_prepared_children().await, 0, "Running to {to}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn from_prepared_child_builds_a_running_child_below_its_parent_in_its_tree()
    -> anyhow::Result<()> {
        const CHILD_ID: JobId = JobId::from(2);
        const GRANDCHILD_ID: JobId = JobId::from(3);

        let (parent, mut receivers) = create_test_jcb(JOB_ID).await;
        let child = SharedJobControlBlock::from_prepared_child(
            CHILD_ID,
            &parent,
            create_test_prepared_child(0).await,
            JobState::Running,
            Visibility::Provisional,
        )
        .await;
        let grandchild = SharedJobControlBlock::from_prepared_child(
            GRANDCHILD_ID,
            &child,
            create_test_prepared_child_from_submission(
                create_test_child_submission_with_independent_tasks(2),
            )
            .await,
            JobState::Running,
            Visibility::Committed,
        )
        .await;

        assert_eq!(
            (child.id(), child.parent_id(), child.depth()),
            (CHILD_ID, Some(JOB_ID), 1)
        );
        assert_eq!(
            (grandchild.id(), grandchild.parent_id(), grandchild.depth()),
            (GRANDCHILD_ID, Some(CHILD_ID), 2)
        );
        for (job, visibility, num_tasks, ready_task_indices) in [
            (&child, Visibility::Provisional, 1, vec![0]),
            (&grandchild, Visibility::Committed, 2, vec![0, 1]),
        ] {
            assert_eq!(job.visibility(), visibility);
            assert_eq!(job.owner_id(), parent.owner_id());
            assert_eq!(job.state().await, JobState::Running);
            let _reply = job.inner.tree.submit(TreeEvent {
                job_id: job.id(),
                kind: TreeEventKind::CommitDone,
            });
            let pending = receivers
                .regular
                .try_recv()
                .expect("a child's event should go to its parent's tree");
            assert_eq!(pending.event.job_id, job.id());
            let execution_state = job.inner.job_execution_state.read().await;
            assert_eq!(
                execution_state.num_incomplete_tasks.load(Ordering::Acquire),
                num_tasks
            );
            assert_eq!(
                execution_state
                    .task_graph
                    .get_all_ready_task_indices()
                    .await,
                ready_task_indices
            );
            drop(execution_state);
        }
        Ok(())
    }

    #[tokio::test]
    async fn recover_rebuilds_a_blocking_job_below_its_parent() -> anyhow::Result<()> {
        const PARENT_ID: JobId = JobId::from(2);
        const CHILD_ID: JobId = JobId::from(3);
        const DEPTH: u32 = 3;

        let termination_task = |task_func: &str| TerminationTaskDescriptor {
            tdl_context: TdlContext {
                package: "test_pkg".to_owned(),
                task_func: task_func.to_owned(),
            },
            execution_policy: None,
        };
        let outputs = vec![vec![7u8; 4]];
        let context = RecoverableJobContext::create(
            CHILD_ID,
            ResourceGroupId::random(),
            JobState::BlockingOnChildren,
            create_validated_submission(
                create_test_task_graph_with_termination_tasks(
                    Some(termination_task("commit")),
                    Some(termination_task("cleanup")),
                ),
                create_test_task_graph_input(),
            ),
            StoredJobResults {
                outputs: Some(outputs.clone()),
                aggregator_state: None,
                continuation_id: None,
            },
            Some(JobLineage {
                parent_id: PARENT_ID,
                root_id: JOB_ID,
            }),
            DEPTH,
        )?;
        let (tree, _receivers) = TreeControlBlock::new(ShutdownHandle::new());
        let jcb = SharedJobControlBlock::recover(
            context,
            MockInboundQueueSender,
            MockTaskInstancePoolConnector,
            TestHooks::default(),
            tree,
            None,
        )
        .await?;
        assert_eq!(
            (jcb.id(), jcb.parent_id(), jcb.depth(), jcb.is_root()),
            (CHILD_ID, Some(PARENT_ID), DEPTH, false)
        );
        assert_eq!(
            jcb.tree_node().await,
            TreeNode {
                state: JobState::BlockingOnChildren,
                parent: Some(PARENT_ID),
                has_commit: true,
                has_cleanup: true,
                num_active_children: 0,
                continuation_id: None,
                reads_stage_result: false,
                result_sizes: crate::cache::tree::ResultSizes::default(),
            }
        );
        let execution_state = jcb.inner.job_execution_state.read().await;
        assert_eq!(
            execution_state.num_incomplete_tasks.load(Ordering::Acquire),
            0
        );
        assert_eq!(
            execution_state
                .task_graph
                .get_all_ready_task_indices()
                .await,
            Vec::<TaskIndex>::new()
        );
        assert_eq!(
            execution_state.task_graph.read_output_payloads().await?,
            outputs
        );
        drop(execution_state);
        Ok(())
    }

    #[tokio::test]
    async fn get_ready_task_indices_returns_a_running_childs_ready_tasks() -> anyhow::Result<()> {
        const CHILD_ID: JobId = JobId::from(2);

        let (parent, _receivers) = create_test_jcb(JOB_ID).await;
        let child = SharedJobControlBlock::from_prepared_child(
            CHILD_ID,
            &parent,
            create_test_prepared_child_from_submission(
                create_test_child_submission_with_independent_tasks(2),
            )
            .await,
            JobState::Running,
            Visibility::Committed,
        )
        .await;

        assert_eq!(child.get_ready_task_indices().await?, vec![0, 1]);
        Ok(())
    }

    /// # Returns
    ///
    /// A running JCB of `job_id` with two independent tasks.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedJobControlBlock::apply_tree_state`]'s errors.
    async fn create_running_test_jcb(job_id: JobId) -> Result<TestJcb, CacheError> {
        let (jcb, _receivers) = create_test_jcb_with_independent_tasks(job_id, 2).await;
        jcb.apply_tree_state(JobState::Ready, JobState::Running)
            .await?;
        Ok(jcb)
    }

    /// Registers the instance `task_instance_id` of the task `task_index` of `jcb`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedTaskControlBlock::register_task_instance`]'s errors.
    async fn register_test_task_instance(
        jcb: &TestJcb,
        task_index: TaskIndex,
        task_instance_id: TaskInstanceId,
    ) -> Result<(), CacheError> {
        task_control_block(jcb, task_index)
            .await
            .register_task_instance(task_instance_id, &JobAggregators::default(), None)
            .await?;
        Ok(())
    }

    /// # Returns
    ///
    /// The control block of the task `task_index` of `jcb`.
    ///
    /// # Panics
    ///
    /// Panics if `jcb` has no task `task_index`.
    async fn task_control_block(jcb: &TestJcb, task_index: TaskIndex) -> SharedTaskControlBlock {
        jcb.inner
            .job_execution_state
            .read()
            .await
            .task_graph
            .get_task_control_block(task_index)
            .expect("the job should have the task")
    }
}
