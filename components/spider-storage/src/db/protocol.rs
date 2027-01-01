use std::collections::HashMap;
use std::net::IpAddr;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use spider_core::job::JobState;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::MapResult;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::TaskOutput;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::RegisteredScheduler;
use spider_map_aggregator::result::Outcome;

use crate::aggregator::JobAggregatorState;
use crate::aggregator::StoredContribution;
use crate::db::error::DbError;
use crate::job_submission::ValidatedCompressedJobSubmission;
use crate::job_submission::ValidatedJobSubmission;

/// A job persisted in the database that should be rebuilt in the storage cache on startup. Jobs in
/// the following states are considered recoverable:
///
/// * [`JobState::Ready`]
/// * [`JobState::Running`]
/// * [`JobState::BlockingOnChildren`]
/// * [`JobState::CommitReady`]
/// * [`JobState::CleanupReady`]
pub struct RecoverableJobContext {
    id: JobId,
    resource_group_id: ResourceGroupId,
    state: RecoverableJobState,
    submission: ValidatedJobSubmission,

    /// The job's parent and its tree's root, or [`None`] for a root.
    lineage: Option<JobLineage>,

    /// The job's depth in its tree, 0 for a root.
    depth: u32,

    /// The child whose result is the job's, if any.
    continuation_id: Option<JobId>,
}

impl RecoverableJobContext {
    /// Factory function.
    ///
    /// Takes the data that the job's state needs from `submission` and `stored_results`.
    ///
    /// # Returns
    ///
    /// The context of the job `id` in `state` at `depth` in its tree, under the parent of `lineage`
    /// if it is a child, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if:
    ///   * `state` is not recoverable.
    ///   * The job has no outputs, or no states of the aggregators that its task graph defines,
    ///     while it blocks on its children or is commit-ready.
    ///   * The job is commit-ready without a commit task, or cleanup-ready without a cleanup task.
    pub fn create(
        id: JobId,
        resource_group_id: ResourceGroupId,
        state: JobState,
        submission: ValidatedJobSubmission,
        stored_results: StoredJobResults,
        lineage: Option<JobLineage>,
        depth: u32,
    ) -> Result<Self, DbError> {
        let StoredJobResults {
            outputs,
            aggregator_state,
            continuation_id,
        } = stored_results;
        let corrupted = |what: &str| DbError::CorruptedDbState(format!("job `{id}` {what}"));
        let task_graph = submission.task_graph();
        let matching_aggregator_state = || {
            let descriptors = task_graph.get_aggregators();
            if aggregator_state
                .as_ref()
                .map_or(descriptors.is_empty(), |state| state.matches(descriptors))
            {
                Ok(aggregator_state)
            } else {
                Err(corrupted(
                    "has no aggregator state that matches its task graph",
                ))
            }
        };
        let state = match state {
            JobState::Ready => RecoverableJobState::Ready,
            JobState::Running => RecoverableJobState::Running,
            JobState::BlockingOnChildren => RecoverableJobState::BlockingOnChildren {
                outputs: outputs
                    .ok_or_else(|| corrupted("blocks on its children without outputs"))?,
                aggregator_state: matching_aggregator_state()?,
            },
            JobState::CommitReady => RecoverableJobState::CommitReady {
                commit_task: task_graph
                    .get_commit_task_descriptor()
                    .cloned()
                    .ok_or_else(|| corrupted("is commit-ready without a commit task"))?,
                outputs: outputs.ok_or_else(|| corrupted("is commit-ready without outputs"))?,
                aggregator_state: matching_aggregator_state()?,
            },
            JobState::CleanupReady => RecoverableJobState::CleanupReady {
                cleanup_task: task_graph
                    .get_cleanup_task_descriptor()
                    .cloned()
                    .ok_or_else(|| corrupted("is cleanup-ready without a cleanup task"))?,
            },
            state @ (JobState::Succeeded | JobState::Failed | JobState::Cancelled) => {
                return Err(corrupted(&format!("is loaded for recovery while {state}")));
            }
        };
        Ok(Self {
            id,
            resource_group_id,
            state,
            submission,
            lineage,
            depth,
            continuation_id,
        })
    }

    #[must_use]
    pub const fn id(&self) -> JobId {
        self.id
    }

    #[must_use]
    pub const fn state(&self) -> &RecoverableJobState {
        &self.state
    }

    /// # Returns
    ///
    /// The parts of the context.
    #[must_use]
    pub fn into_parts(self) -> RecoverableJobParts {
        RecoverableJobParts {
            id: self.id,
            resource_group_id: self.resource_group_id,
            state: self.state,
            submission: self.submission,
            lineage: self.lineage,
            depth: self.depth,
            continuation_id: self.continuation_id,
        }
    }

    #[must_use]
    pub(crate) const fn submission(&self) -> &ValidatedJobSubmission {
        &self.submission
    }

    #[must_use]
    pub(crate) const fn lineage(&self) -> Option<JobLineage> {
        self.lineage
    }

    #[must_use]
    pub(crate) const fn continuation_id(&self) -> Option<JobId> {
        self.continuation_id
    }

    /// # Returns
    ///
    /// The ID of the root of the job's tree: the lineage's root, or the job's own ID for a root.
    #[must_use]
    pub(crate) const fn root_id(&self) -> JobId {
        match self.lineage {
            Some(lineage) => lineage.root_id,
            None => self.id,
        }
    }
}

/// The parts of a [`RecoverableJobContext`].
pub struct RecoverableJobParts {
    pub id: JobId,
    pub resource_group_id: ResourceGroupId,

    /// The job's state, with the data that the state needs.
    pub state: RecoverableJobState,

    pub submission: ValidatedJobSubmission,

    /// The job's parent and its tree's root, or [`None`] for a root.
    pub lineage: Option<JobLineage>,

    /// The job's depth in its tree, 0 for a root.
    pub depth: u32,

    /// The child whose result is the job's, if any.
    pub continuation_id: Option<JobId>,
}

/// The results that the row of a recoverable job stores.
#[derive(Debug, Default)]
pub struct StoredJobResults {
    pub outputs: Option<Vec<TaskOutput>>,
    pub aggregator_state: Option<JobAggregatorState>,

    /// The child whose result is the job's, if any.
    pub continuation_id: Option<JobId>,
}

/// The state of a recoverable job, with the data that the state needs.
#[derive(Debug, PartialEq)]
pub enum RecoverableJobState {
    Ready,
    Running,
    BlockingOnChildren {
        outputs: Vec<TaskOutput>,
        aggregator_state: Option<JobAggregatorState>,
    },
    CommitReady {
        commit_task: TerminationTaskDescriptor,
        outputs: Vec<TaskOutput>,
        aggregator_state: Option<JobAggregatorState>,
    },
    CleanupReady {
        cleanup_task: TerminationTaskDescriptor,
    },
}

impl RecoverableJobState {
    /// # Returns
    ///
    /// The job state.
    #[must_use]
    pub const fn job_state(&self) -> JobState {
        match self {
            Self::Ready => JobState::Ready,
            Self::Running => JobState::Running,
            Self::BlockingOnChildren { .. } => JobState::BlockingOnChildren,
            Self::CommitReady { .. } => JobState::CommitReady,
            Self::CleanupReady { .. } => JobState::CleanupReady,
        }
    }

    /// # Returns
    ///
    /// What the job stored about its aggregators once its regular tasks were done, if anything.
    #[must_use]
    pub const fn aggregator_state(&self) -> Option<&JobAggregatorState> {
        match self {
            Self::BlockingOnChildren {
                aggregator_state, ..
            }
            | Self::CommitReady {
                aggregator_state, ..
            } => aggregator_state.as_ref(),
            Self::Ready | Self::Running | Self::CleanupReady { .. } => None,
        }
    }
}

/// The parent of a child job and the root of its tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobLineage {
    pub parent_id: JobId,
    pub root_id: JobId,
}

/// The number of child rows of a job in one state.
#[derive(Debug, PartialEq, Eq)]
pub struct ChildStateCount {
    pub state: JobState,
    pub num_children: u64,
}

/// A child of a job, with its result.
#[derive(Debug, PartialEq, Eq)]
pub struct ChildResult {
    pub job_id: JobId,

    /// The child's outputs, or those of the last job in its chain of continuations. [`None`] if the
    /// child hasn't succeeded.
    pub outputs: Option<Vec<TaskOutput>>,
}

/// One guarded job state update of a tree transition.
#[derive(Debug, Clone, PartialEq)]
pub struct JobStateUpdate {
    pub job_id: JobId,

    /// The exact state the job's row must be in.
    pub from: JobState,

    pub to: JobState,

    /// The job outputs to persist, if any.
    pub outputs: Option<Vec<TaskOutput>>,

    /// The error message to persist, if any.
    pub error_message: Option<String>,

    /// The aggregator state to persist, if any.
    pub aggregator_state: Option<JobAggregatorState>,

    /// The positions of the aggregators of maps among those that the job defines, if the update
    /// makes their maps final.
    pub final_map_positions: Vec<u16>,

    /// The positions of aggregators of maps among those that the job defines, and what their maps
    /// leave behind instead of their pairs.
    pub map_outcomes: Vec<(u16, Outcome)>,
}

impl JobStateUpdate {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// An update of `job_id` from `from` to `to` that writes no outputs, no error message and no
    /// aggregator state.
    #[must_use]
    pub const fn new(job_id: JobId, from: JobState, to: JobState) -> Self {
        Self {
            job_id,
            from,
            to,
            outputs: None,
            error_message: None,
            aggregator_state: None,
            final_map_positions: Vec::new(),
            map_outcomes: Vec::new(),
        }
    }
}

/// One child job row to insert in `state` in a tree transition, under `parent_id` at
/// `depth` in the tree of `root_id`. Its compressed job submission is stored verbatim.
#[derive(Clone, PartialEq, Eq)]
pub struct ChildJobInsertion {
    pub parent_id: JobId,
    pub root_id: JobId,
    pub depth: u32,
    pub resource_group_id: ResourceGroupId,

    /// Whether the child is the continuation of its parent, whose row names it.
    pub is_continuation: bool,

    /// [`JobState::Running`], or [`JobState::Ready`] for a continuation that waits for its
    /// siblings.
    pub state: JobState,

    pub compressed_job_submission: Arc<ValidatedCompressedJobSubmission>,
}

impl ChildJobInsertion {
    /// # Returns
    ///
    /// The total size of the child's compressed serialized task graph and job inputs.
    #[must_use]
    pub fn payload_size(&self) -> u64 {
        self.compressed_job_submission.size()
    }
}

impl std::fmt::Debug for ChildJobInsertion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChildJobInsertion")
            .field("parent_id", &self.parent_id)
            .field("root_id", &self.root_id)
            .field("depth", &self.depth)
            .field("resource_group_id", &self.resource_group_id)
            .field("is_continuation", &self.is_continuation)
            .field("state", &self.state)
            .field(
                "compressed_serialized_task_graph_size",
                &self
                    .compressed_job_submission
                    .compressed_serialized_task_graph()
                    .len(),
            )
            .field(
                "compressed_serialized_job_inputs_size",
                &self
                    .compressed_job_submission
                    .compressed_serialized_job_inputs()
                    .len(),
            )
            .finish()
    }
}

/// The database part of one tree state transaction: every job row it updates and every child row it
/// inserts.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeTransition {
    /// At most one update per job.
    pub updates: Vec<JobStateUpdate>,

    pub child_insertions: Vec<ChildJobInsertion>,
}

/// The root job row in [`JobState::Running`], which carries its submission token, that the creation
/// of a submitted job inserts. Its compressed job submission is stored verbatim.
pub struct RootJobInsertion {
    pub job_id: JobId,
    pub resource_group_id: ResourceGroupId,
    pub compressed_job_submission: ValidatedCompressedJobSubmission,
    pub submission_token: SubmissionToken,

    /// Whether the submission is the first attempt of a submission token that its caller has just
    /// generated: its creation doesn't look the token up, and creates the job even if a job of the
    /// token exists.
    pub first_attempt: bool,
}

impl RootJobInsertion {
    /// # Returns
    ///
    /// Whether the job defines aggregators of maps, whose rows its creation inserts too.
    pub(crate) fn has_maps(&self) -> bool {
        !self.compressed_job_submission.map_positions().is_empty()
    }
}

/// What the opening of a submitted job's creation transaction finds for the submission's token.
///
/// # Type Parameters
///
/// * `PendingRootCreationType` - The type of the pending creation.
pub enum SubmissionLookup<PendingRootCreationType> {
    /// No job has been created for the token, or the submission is a first attempt, whose token is
    /// not looked up: the pending creation, whose transaction is open or, for a deferred first
    /// attempt, not started yet.
    Unsubmitted(PendingRootCreationType),

    /// A committed job has been created for the token, in `resource_group_id`: the job of the
    /// lowest ID if more than one has. Nothing is open.
    Submitted {
        job_id: JobId,
        resource_group_id: ResourceGroupId,
    },
}

/// Where the start of a submitted job's pending creation leaves it.
///
/// # Type Parameters
///
/// * `OpenRootCreationType` - The type of an open creation transaction.
pub enum StartedRootCreation<OpenRootCreationType> {
    /// The creation, a deferred first attempt's, is written and committed.
    Committed,

    /// The creation's transaction is open, and nothing is written yet.
    Open(OpenRootCreationType),
}

/// A range of consecutive job IDs that the database has reserved for one storage service, which
/// hands them out from the bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobIdRange {
    next: u64,
    end: u64,
}

impl JobIdRange {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The range of the `num_ids` consecutive job IDs from `first` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if the range ends beyond the largest job ID.
    pub fn new(first: JobId, num_ids: NonZeroU64) -> Result<Self, DbError> {
        let end = first.get().checked_add(num_ids.get()).ok_or_else(|| {
            DbError::CorruptedDbState(format!(
                "the {num_ids} job IDs from `{first}` end beyond the largest job ID"
            ))
        })?;
        Ok(Self {
            next: first.get(),
            end,
        })
    }

    /// # Returns
    ///
    /// The lowest ID left in the range, or [`Self::end`] if no ID is left.
    #[must_use]
    pub const fn first(&self) -> JobId {
        JobId::from(self.next)
    }

    /// # Returns
    ///
    /// The ID right after the last ID of the range.
    #[must_use]
    pub const fn end(&self) -> JobId {
        JobId::from(self.end)
    }

    /// # Returns
    ///
    /// The number of IDs left in the range.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.end - self.next
    }

    /// # Returns
    ///
    /// Whether no ID is left in the range.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.next == self.end
    }

    /// Takes the lowest IDs left in the range, at most `max_num_ids` of them.
    ///
    /// # Returns
    ///
    /// The taken IDs, in increasing order.
    pub(crate) fn take(&mut self, max_num_ids: u64) -> impl Iterator<Item = JobId> + use<> {
        let first = self.next;
        self.next += max_num_ids.min(self.len());
        (first..self.next).map(JobId::from)
    }
}

/// The database storage interface. A database storage must implement the following traits:
///
/// * [`ExternalJobOrchestration`]
/// * [`InternalJobOrchestration`], and with it [`JobIdRangeReservation`]
/// * [`ResourceGroupManagement`]
/// * [`ExecutionManagerLivenessManagement`]
/// * [`SchedulerRegistrationManagement`]
/// * [`SessionManagement`]
#[async_trait]
pub trait DbStorage:
    ExternalJobOrchestration
    + InternalJobOrchestration
    + ResourceGroupManagement
    + ExecutionManagerLivenessManagement
    + SchedulerRegistrationManagement
    + SessionManagement {
}

/// Defines the user-facing storage interface for job storage in the database.
#[async_trait]
pub trait ExternalJobOrchestration {
    /// Registers a job in the database under an ID that the caller has allocated.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the created job, which no job may have had before.
    /// * `resource_group_id` - The owner of the created job.
    /// * `compressed_job_submission` - The compressed serializations of a validated job submission
    ///   to persist verbatim.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if the `resource_group_id` does not exist.
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if:
    ///   * A job with the ID `job_id` exists already.
    ///   * The data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn register(
        &self,
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        compressed_job_submission: &ValidatedCompressedJobSubmission,
    ) -> Result<(), DbError>;

    /// Gets the state of a job.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The state of the job on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_state(&self, job_id: JobId) -> Result<JobState, DbError>;

    /// Gets the state of a job and the ID of its parent.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The state of the job.
    /// * The ID of the job's parent, or [`None`] if the job is a root.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_state_and_parent(
        &self,
        job_id: JobId,
    ) -> Result<(JobState, Option<JobId>), DbError>;

    /// Gets the outputs of a job.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The outputs of the job on success. If the job has a continuation, the outputs of the last
    /// job in its chain of continuations.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist, or if a job in its chain of
    ///   continuations doesn't, because the tree is deleted at the same time.
    /// * [`DbError::UnexpectedJobState`] if the job is not in [`JobState::Succeeded`] state.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::ValueDeserializationFailure`] if the job outputs deserialization fails.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_outputs(&self, job_id: JobId) -> Result<Vec<TaskOutput>, DbError>;

    /// Gets the stored aggregator state of a job.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The aggregator state of the job on success, or [`None`] if the job stored none, as a job
    /// without aggregators does. The job's task graph isn't checked, so a job with aggregators
    /// whose stored state is missing gives [`None`] too.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist.
    /// * [`DbError::UnexpectedJobState`] if the job is not in [`JobState::Succeeded`] state.
    /// * [`DbError::ValueDeserializationFailure`] if the aggregator state deserialization fails.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_aggregator_state(
        &self,
        job_id: JobId,
    ) -> Result<Option<JobAggregatorState>, DbError>;

    /// Gets pairs of the final map of an aggregator.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job that defines the aggregator.
    /// * `position` - The position of the aggregator among those that the job defines.
    /// * `result` - What the job leaves behind for the aggregator.
    /// * `query` - Which pairs to get. It must be valid.
    ///
    /// # Returns
    ///
    /// The page of pairs that answers `query` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::AggregatorMapNotFinal`] if the job hasn't succeeded, if its tree failed later,
    ///   or if there is no such aggregator of maps.
    /// * [`DbError::AggregatorMapUnanswerable`] if `result` can't answer `query`.
    /// * [`DbError::CorruptedDbState`] if what is stored isn't `result`.
    /// * [`DbError::AggregatorMapOverflow`] if a sum among the pairs that are read doesn't fit in
    ///   [`i64`].
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_aggregator_map(
        &self,
        job_id: JobId,
        position: u16,
        result: MapResult,
        query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, DbError>;

    /// Gets the direct children of a job.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The IDs of the job's children, in ascending order, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_child_ids(&self, job_id: JobId) -> Result<Vec<JobId>, DbError>;

    /// Gets the error message of a job.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The error message of the job on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::JobNotFound`] if the `job_id` does not exist.
    /// * [`DbError::UnexpectedJobState`] if the job is not in [`JobState::Failed`] state.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_error(&self, job_id: JobId) -> Result<String, DbError>;
}

/// Defines the storage interface for reserving ranges of job IDs in the database.
#[async_trait]
pub trait JobIdRangeReservation: Clone + Send + Sync {
    /// Reserves the next `num_ids` job IDs in one fenced transaction. Every ID of the returned
    /// range is larger than every ID reserved before, by any storage session, and than every ID of
    /// a job in the database when this session started; no ID is ever reserved twice.
    ///
    /// # Parameters
    ///
    /// * `num_ids` - The number of IDs to reserve.
    /// * `lock_wait_timeout` - How long the reservation waits for the job ID counter's lock at
    ///   most.
    ///
    /// # Returns
    ///
    /// The reserved range on success, once its reservation has committed.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if:
    ///   * The job ID counter does not exist.
    ///   * The range ends beyond the largest job ID.
    ///   * The storage fence row does not exist.
    /// * [`DbError::Sql`] if a DB operation fails, or if the reservation waits for the job ID
    ///   counter's lock for longer than `lock_wait_timeout`.
    async fn reserve_job_id_range(
        &self,
        num_ids: NonZeroU64,
        lock_wait_timeout: Duration,
    ) -> Result<JobIdRange, DbError>;
}

/// Defines the internal storage interface for job storage in the database.
#[async_trait]
pub trait InternalJobOrchestration: JobIdRangeReservation {
    /// A tree transition that [`Self::prepare_tree_transition`] has checked and cut into its
    /// statements, ready to be bound. It owns everything it writes.
    type PreparedTreeTransition: Send;

    /// A prepared tree transition that [`Self::bind_tree_transition`] has bound to its child job
    /// IDs, ready to be opened.
    type BoundTreeTransition: Send;

    /// A bound tree transition that [`Self::open_tree_transition`] has, unless it writes in one
    /// autocommit statement, bound to an open, fenced database transaction, ready to be written.
    type OpenTreeTransition: Send;

    /// A submitted root job's creation that the service hands to the root's committer: either its
    /// transaction, opened by [`Self::open_root_creation`], or, by [`Self::defer_root_creation`], a
    /// first attempt that is not started yet.
    type PendingRootCreation: Send;

    /// A submitted root job's creation transaction that [`Self::start_root_creation`] has left
    /// open, ready to be finished.
    type OpenRootCreation: Send;

    /// Checks a tree transition against the database's payload limits and cuts it into the
    /// statements that write it, without any I/O.
    ///
    /// # Parameters
    ///
    /// * `transition` - The updates and the child insertions to write.
    ///
    /// # Returns
    ///
    /// The prepared transition on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::OutputsTooLarge`] if an update's serialized outputs, aggregator state and error
    ///   message together, or what one of its maps leaves behind, are too large for one statement.
    /// * [`DbError::ErrorMessageTooLarge`] if an update's error message alone is too large for one
    ///   statement.
    /// * [`DbError::ChildTooLarge`] if a child insertion's payload is too large for one statement.
    /// * [`DbError::ValueSerializationFailure`] if an update's outputs fail to serialize.
    /// * [`DbError::CorruptedDbState`] if a child insertion's depth doesn't fit in the database.
    fn prepare_tree_transition(
        &self,
        transition: TreeTransition,
    ) -> Result<Self::PreparedTreeTransition, DbError>;

    /// Binds the child insertions of a prepared tree transition to their job IDs, without any I/O.
    ///
    /// # Parameters
    ///
    /// * `prepared` - The prepared transition to bind.
    /// * `child_ids` - The ID of each child insertion of the transition, in order.
    ///
    /// # Returns
    ///
    /// The bound transition on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ChildIdCountMismatch`] if `child_ids` doesn't have exactly one ID per child
    ///   insertion.
    fn bind_tree_transition(
        &self,
        prepared: Self::PreparedTreeTransition,
        child_ids: &[JobId],
    ) -> Result<Self::BoundTreeTransition, DbError>;

    /// Opens a bound tree transition: unless the transition writes in one autocommit statement,
    /// opens a database transaction that holds this storage session's fence until it ends. Nothing
    /// is written.
    ///
    /// # Parameters
    ///
    /// * `bound` - The bound transition to open.
    ///
    /// # Returns
    ///
    /// The open transition on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if the storage fence row does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn open_tree_transition(
        &self,
        bound: Self::BoundTreeTransition,
    ) -> Result<Self::OpenTreeTransition, DbError>;

    /// Writes an open tree transition and commits it.
    ///
    /// Every update is guarded by its exact `from` state, and every child is inserted under its ID
    /// in [`JobState::Running`] after every update. Nothing is written unless every update matches
    /// its row and every child is inserted.
    ///
    /// # Parameters
    ///
    /// * `open` - The open transition to write.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::PayloadRejected`] if the database rejects a child insertion's payload as too
    ///   large, including by breaking the connection while the payload is sent.
    /// * [`DbError::CorruptedDbState`] if:
    ///   * An update's row is missing or not in its `from` state.
    ///   * The storage fence row does not exist.
    ///   * A child's ID is the ID of an existing job.
    ///   * The database inserts a different number of child rows than it was asked to insert.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn write_tree_transition(&self, open: Self::OpenTreeTransition) -> Result<(), DbError>;

    /// Writes one tree transition in a single fenced database transaction: prepares it, binds it,
    /// opens it and writes it.
    ///
    /// # Parameters
    ///
    /// * `transition` - The updates and the child insertions to write.
    /// * `child_ids` - The ID of each child insertion of `transition`, in order.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::prepare_tree_transition`]'s errors.
    /// * [`Self::bind_tree_transition`]'s errors.
    /// * [`Self::open_tree_transition`]'s errors.
    /// * [`Self::write_tree_transition`]'s errors.
    async fn apply_tree_transition(
        &self,
        transition: TreeTransition,
        child_ids: &[JobId],
    ) -> Result<(), DbError> {
        let prepared = self.prepare_tree_transition(transition)?;
        let bound = self.bind_tree_transition(prepared, child_ids)?;
        let open = self.open_tree_transition(bound).await?;
        self.write_tree_transition(open).await
    }

    /// Opens the creation transaction of a submitted root job: begins a database transaction that
    /// holds this storage session's fence until it ends, then, unless the submission is a first
    /// attempt, looks the job's submission token up. Nothing is written.
    ///
    /// # Parameters
    ///
    /// * `insertion` - The root job and its submission token, which the transaction inserts once it
    ///   is finished.
    ///
    /// # Returns
    ///
    /// On success, either:
    ///
    /// * The pending creation, whose transaction is open, if the submission is a first attempt or
    ///   no job has been created for the submission token.
    /// * The job created for the submission token, the one of the lowest ID if more than one has
    ///   been, and its resource group, after the transaction has rolled back.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if the storage fence row does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn open_root_creation(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<Self::PendingRootCreation>, DbError>;

    /// Defers the creation of a submitted root job, a first attempt, to
    /// [`Self::start_root_creation`], without any I/O.
    ///
    /// # Parameters
    ///
    /// * `insertion` - The root job and its submission token, which the creation inserts.
    ///
    /// # Returns
    ///
    /// The pending creation, which is not started.
    fn defer_root_creation(&self, insertion: RootJobInsertion) -> Self::PendingRootCreation;

    /// Starts a pending creation. A deferred first attempt is written and committed at once: its
    /// root job is inserted in [`JobState::Running`], with its submission token, in one autocommit
    /// statement that writes only while this storage session holds the fence. A creation whose
    /// transaction is open stays open, without any I/O.
    ///
    /// # Parameters
    ///
    /// * `pending` - The pending creation.
    ///
    /// # Returns
    ///
    /// Whether the creation is committed or its transaction is open, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if:
    ///   * The storage fence row does not exist, or the statement writes no row while this session
    ///     holds the fence.
    ///   * The root job's ID is the ID of an existing job.
    ///   * The root job's resource group does not exist.
    ///   * The statement reports another number of rows than one.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn start_root_creation(
        &self,
        pending: Self::PendingRootCreation,
    ) -> Result<StartedRootCreation<Self::OpenRootCreation>, DbError>;

    /// Inserts the root job of an open creation transaction in [`JobState::Running`], with its
    /// submission token, then commits the transaction.
    ///
    /// # Parameters
    ///
    /// * `open` - The open creation transaction to finish.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if:
    ///   * The root job's ID is the ID of an existing job.
    ///   * The root job's resource group does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn finish_root_creation(&self, open: Self::OpenRootCreation) -> Result<(), DbError>;

    /// Computes what a map leaves behind from its stored pairs. Nobody may add to the map any more.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The ID of the job that defines the aggregator.
    /// * `position` - The position of the aggregator among those that the job defines.
    /// * `result` - What the job leaves behind for the aggregator, other than
    ///   [`MapResult::AllPairs`].
    ///
    /// # Returns
    ///
    /// What the map leaves behind on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if `result` is [`MapResult::AllPairs`], or if a sum isn't a
    ///   number.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn compute_map_outcome(
        &self,
        job_id: JobId,
        position: u16,
        result: MapResult,
    ) -> Result<Outcome, DbError>;

    /// # Returns
    ///
    /// The maximum payload of one statement of a tree transition, which also bounds the compressed
    /// serialized size of one child job.
    fn max_statement_payload(&self) -> u64;

    /// # Returns
    ///
    /// The maximum payload of one row that a tree transition or a submitted job's creation writes:
    /// of one child job's compressed serialized submission, of one submitted root job's merged
    /// payload, and of one job's serialized outputs, aggregator state and error message together.
    fn max_row_payload(&self) -> u64;

    /// Checks that a resource group exists, without any I/O for a resource group that this
    /// connector loaded, created or found before.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The ID of the resource group to check.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if the resource group does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn ensure_resource_group_exists(
        &self,
        resource_group_id: ResourceGroupId,
    ) -> Result<(), DbError>;

    /// Deletes all expired terminated jobs, except those whose tree's root exists and isn't
    /// terminated and expired too: recovering the tree needs their rows, and the root's result can
    /// be that of a job below it. The pairs of their maps are deleted later.
    ///
    /// # Parameters
    ///
    /// * `expire_after_sec` - The duration after termination which a job is considered expired, in
    ///   seconds.
    ///
    /// # Returns
    ///
    /// The IDs of the deleted jobs on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session has fenced this one off.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn delete_expired_terminated_jobs(
        &self,
        expire_after_sec: u64,
    ) -> Result<Vec<JobId>, DbError>;

    /// Gets all jobs that should be recovered and cached in the storage service startup.
    ///
    /// # Returns
    ///
    /// All persisted jobs in [`JobState::Ready`], [`JobState::Running`],
    /// [`JobState::BlockingOnChildren`], [`JobState::CommitReady`] or [`JobState::CleanupReady`],
    /// each with its depth in its tree and, if it is a child, its [`JobLineage`], on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if a persisted job's row is corrupted:
    ///   * Its submission is invalid.
    ///   * It has only one of a parent and a root.
    ///   * It has no outputs while it blocks on its children or is commit-ready.
    ///   * It is commit-ready without a commit task, or cleanup-ready without a cleanup task.
    ///   * It defines aggregators, but has no aggregator state that matches them, while it blocks
    ///     on its children or is commit-ready.
    /// * [`DbError::ValueDeserializationFailure`] if persisted outputs or aggregator states are
    ///   invalid.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_recoverable_jobs(&self) -> Result<Vec<RecoverableJobContext>, DbError>;

    /// Counts the child rows of each job of `parent_ids` by state.
    ///
    /// This method doesn't guarantee atomicity: the counts of different jobs may reflect their
    /// child rows at different points in time. It's meant for recovery at startup, before serving
    /// starts and while the fence keeps a previous instance from writing, so no job changes while
    /// it runs.
    ///
    /// # Parameters
    ///
    /// * `parent_ids` - The IDs of the jobs whose child rows to count.
    ///
    /// # Returns
    ///
    /// A map from each job of `parent_ids` that has child rows to the number of its child rows in
    /// each state in which it has at least one, on success. A job without child rows has no entry,
    /// and a job given more than once is counted once.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if a job has a negative number of child rows in a state.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn count_children_by_state(
        &self,
        parent_ids: &[JobId],
    ) -> Result<HashMap<JobId, Vec<ChildStateCount>>, DbError>;

    /// Gets what the succeeded descendants of the jobs `ancestor_ids` contributed to the
    /// aggregators of their ancestors. A descendant counts if every job between it and one of
    /// `ancestor_ids` has succeeded too.
    ///
    /// This method doesn't guarantee atomicity. It's meant for recovery at startup, before serving
    /// starts and while the fence keeps a previous instance from writing, so no job changes while
    /// it runs.
    ///
    /// # Parameters
    ///
    /// * `ancestor_ids` - The IDs of the jobs whose succeeded descendants to visit. None of them
    ///   may have succeeded, and the tasks of each must be able to use aggregators.
    ///
    /// # Returns
    ///
    /// The contributions of each visited descendant on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if a visited descendant has no aggregator state.
    /// * [`DbError::ValueDeserializationFailure`] if a persisted aggregator state is invalid.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_succeeded_descendant_contributions(
        &self,
        ancestor_ids: &[JobId],
    ) -> Result<Vec<StoredContribution>, DbError>;

    /// Gets the children of a job with the results of those that have succeeded.
    ///
    /// This method doesn't guarantee atomicity, which a result doesn't need, since it never
    /// changes.
    ///
    /// # Parameters
    ///
    /// * `parent_id` - The ID of the job.
    ///
    /// # Returns
    ///
    /// The children on success, in ascending order of their IDs, which is the order in which the
    /// job's tasks submitted them.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if a child has succeeded, but a job in its chain of
    ///   continuations is missing, hasn't succeeded, or has no outputs, or if the chain is longer
    ///   than a tree is deep.
    /// * [`DbError::ValueDeserializationFailure`] if the outputs of a job are invalid.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_child_results(&self, parent_id: JobId) -> Result<Vec<ChildResult>, DbError>;
}

/// Defines the storage interface for resource group management in the database.
#[async_trait]
pub trait ResourceGroupManagement {
    /// Adds a resource group to the database.
    ///
    /// # Parameters
    ///
    /// * `credentials` - The external ID and password of the resource group to add.
    ///
    /// # Returns
    ///
    /// The ID of the created resource group on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupAlreadyExists`] if the external resource group ID already exists.
    /// * [`DbError::CorruptedDbState`] if the data in the DB is corrupted.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn add(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError>;

    /// Adds a resource group or verifies the password of an existing resource group.
    ///
    /// Existing resource groups keep their ID and password.
    ///
    /// # Parameters
    ///
    /// * `credentials` - The external ID and password of the resource group.
    ///
    /// # Returns
    ///
    /// The ID of the created or authenticated resource group on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::InvalidPassword`] if the existing resource group's password is incorrect.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn add_or_verify(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError>;

    /// Verifies the password of a resource group.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The ID of the resource group to verify.
    /// * `password` - The hashed password to verify.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if the `resource_group_id` does not exist.
    /// * [`DbError::InvalidPassword`] if the password is incorrect.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn verify(
        &self,
        resource_group_id: ResourceGroupId,
        password: &[u8],
    ) -> Result<(), DbError>;

    /// Deletes a resource group from the database.
    ///
    /// This function deletes all jobs belonging to the resource group before deleting the resource
    /// group.
    ///
    /// # Parameters
    ///
    /// * `resource_group_id` - The ID of the resource group to delete.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if the `resource_group_id` does not exist.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn delete(&self, resource_group_id: ResourceGroupId) -> Result<(), DbError>;
}

/// Defines the storage interface for execution manager liveness management in the database.
#[async_trait]
pub trait ExecutionManagerLivenessManagement: Clone + Send + Sync {
    /// Registers an execution manager in the database.
    ///
    /// # Parameters
    ///
    /// * `ip_address` - The execution manager IP address.
    /// * `resource_group_credentials` - The external ID and password of the resource group to bind
    ///   the execution manager to, or [`None`] for a general execution manager.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The ID of the registered execution manager.
    /// * The ID of the resource group to which the execution manager is dedicated, if any.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ExternalResourceGroupNotFound`] if the external resource group ID does not
    ///   exist.
    /// * [`DbError::InvalidPassword`] if the resource group password is incorrect.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn register_execution_manager(
        &self,
        ip_address: IpAddr,
        resource_group_credentials: Option<ExternalResourceGroupCredentials>,
    ) -> Result<(ExecutionManagerId, Option<ResourceGroupId>), DbError>;

    /// Updates the heartbeat of an alive execution manager.
    ///
    /// # Parameters
    ///
    /// * `execution_manager_id` - The ID of the execution manager to update.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::IllegalExecutionManagerId`] if the execution manager ID is illegal.
    /// * [`DbError::ExecutionManagerAlreadyDead`] if the execution manager is dead.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn update_execution_manager_heartbeat(
        &self,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<(), DbError>;

    /// Checks whether the execution manager with the given ID is alive.
    ///
    /// # Parameters
    ///
    /// * `execution_manager_id` - The execution manager ID to check.
    ///
    /// # Returns
    ///
    /// Whether the execution manager is alive on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::IllegalExecutionManagerId`] if the execution manager ID is illegal.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn is_execution_manager_alive(
        &self,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<bool, DbError>;

    /// Marks stale execution managers dead and returns their IDs.
    ///
    /// This operation is atomic: once an execution manager is marked dead and returned by a call of
    /// this method, it will not be returned again in subsequent calls.
    ///
    /// # Parameters
    ///
    /// * `stale_after_sec` - The seconds after the last heartbeat which makes an execution manager
    ///   stale.
    ///
    /// # Returns
    ///
    /// A vector of dead execution manager IDs on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Fenced`] if a newer storage session took over.
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_dead_execution_managers(
        &self,
        stale_after_sec: u64,
    ) -> Result<Vec<ExecutionManagerId>, DbError>;
}

/// Defines the storage interface for scheduler registration in the database.
#[async_trait]
pub trait SchedulerRegistrationManagement: Clone + Send + Sync {
    /// Registers the scheduler in the database.
    ///
    /// For now, only one scheduler can be registered at a time. Registering a new scheduler removes
    /// any previously registered scheduler before allocating the new scheduler ID.
    ///
    /// # Parameters
    ///
    /// * `host` - The scheduler host.
    /// * `port` - The scheduler port.
    ///
    /// # Returns
    ///
    /// The ID of the registered scheduler on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn register_scheduler(&self, host: &str, port: u16) -> Result<SchedulerId, DbError>;

    /// Gets registered schedulers.
    ///
    /// # Returns
    ///
    /// The registered schedulers on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn get_schedulers(&self) -> Result<Vec<RegisteredScheduler>, DbError>;

    /// Checks whether the scheduler with the given ID is registered.
    ///
    /// # Parameters
    ///
    /// * `scheduler_id` - The scheduler ID to check.
    ///
    /// # Returns
    ///
    /// Whether the scheduler is registered on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::Sql`] if a DB operation fails.
    async fn is_scheduler_registered(&self, scheduler_id: SchedulerId) -> Result<bool, DbError>;
}

/// Defines the storage interface for session management.
///
/// A session ID is a monotonically increasing value that bumps each time the storage layer
/// reconnects. Callers can use it to detect and reject stale requests from previous sessions.
pub trait SessionManagement {
    /// # Returns
    ///
    /// The current session ID.
    fn session_id(&self) -> SessionId;
}

#[cfg(test)]
mod tests {
    use spider_core::job::JobState;
    use spider_core::task::AggregatorDescriptor;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorOperation;
    use spider_core::task::AggregatorValueType;
    use spider_core::task::TdlContext;
    use spider_core::task::TerminationTaskDescriptor;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::io::TaskOutput;

    use super::RecoverableJobContext;
    use super::RecoverableJobState;
    use super::StoredJobResults;
    use crate::aggregator::JobAggregatorState;
    use crate::aggregator::StoredAggregatorState;
    use crate::db::error::DbError;
    use crate::job_submission::ValidatedJobSubmission;
    use crate::job_submission::create_validated_submission;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::state::test_utils::create_test_task_graph_with_aggregators;
    use crate::state::test_utils::create_test_task_graph_with_termination_tasks;

    const JOB_ID: JobId = JobId::from(3);

    fn termination_task(task_func: &str) -> TerminationTaskDescriptor {
        TerminationTaskDescriptor {
            tdl_context: TdlContext {
                package: "test_pkg".to_owned(),
                task_func: task_func.to_owned(),
            },
            execution_policy: None,
        }
    }

    fn outputs() -> Vec<TaskOutput> {
        vec![vec![7u8; 4]]
    }

    /// # Returns
    ///
    /// A submission with a commit task and a cleanup task.
    fn submission() -> ValidatedJobSubmission {
        create_validated_submission(
            create_test_task_graph_with_termination_tasks(
                Some(termination_task("commit")),
                Some(termination_task("cleanup")),
            ),
            create_test_task_graph_input(),
        )
    }

    /// # Returns
    ///
    /// A submission with neither a commit task nor a cleanup task.
    fn submission_without_termination_tasks() -> ValidatedJobSubmission {
        create_validated_submission(
            create_test_task_graph_with_termination_tasks(None, None),
            create_test_task_graph_input(),
        )
    }

    #[test]
    fn a_context_is_created_with_the_data_that_its_state_needs() -> anyhow::Result<()> {
        for (state, expected_state) in [
            (JobState::Ready, RecoverableJobState::Ready),
            (JobState::Running, RecoverableJobState::Running),
            (
                JobState::BlockingOnChildren,
                RecoverableJobState::BlockingOnChildren {
                    outputs: outputs(),
                    aggregator_state: None,
                },
            ),
            (
                JobState::CommitReady,
                RecoverableJobState::CommitReady {
                    commit_task: termination_task("commit"),
                    outputs: outputs(),
                    aggregator_state: None,
                },
            ),
            (
                JobState::CleanupReady,
                RecoverableJobState::CleanupReady {
                    cleanup_task: termination_task("cleanup"),
                },
            ),
        ] {
            let context = RecoverableJobContext::create(
                JOB_ID,
                ResourceGroupId::random(),
                state,
                submission(),
                StoredJobResults {
                    outputs: Some(outputs()),
                    aggregator_state: None,
                    continuation_id: None,
                },
                None,
                0,
            )?;
            assert_eq!(context.state(), &expected_state, "state: {state}");
        }
        Ok(())
    }

    #[test]
    fn a_context_in_an_unrecoverable_state_or_without_the_data_of_its_state_is_rejected() {
        for (state, submission, outputs, expected_message) in [
            (
                JobState::BlockingOnChildren,
                submission(),
                None,
                "blocks on its children without outputs".to_owned(),
            ),
            (
                JobState::CommitReady,
                submission(),
                None,
                "is commit-ready without outputs".to_owned(),
            ),
            (
                JobState::CommitReady,
                submission_without_termination_tasks(),
                Some(outputs()),
                "is commit-ready without a commit task".to_owned(),
            ),
            (
                JobState::CleanupReady,
                submission_without_termination_tasks(),
                Some(outputs()),
                "is cleanup-ready without a cleanup task".to_owned(),
            ),
            (
                JobState::Succeeded,
                submission(),
                Some(outputs()),
                format!("is loaded for recovery while {}", JobState::Succeeded),
            ),
            (
                JobState::Failed,
                submission(),
                Some(outputs()),
                format!("is loaded for recovery while {}", JobState::Failed),
            ),
            (
                JobState::Cancelled,
                submission(),
                Some(outputs()),
                format!("is loaded for recovery while {}", JobState::Cancelled),
            ),
        ] {
            let expected_message = format!("job `{JOB_ID}` {expected_message}");
            let error = RecoverableJobContext::create(
                JOB_ID,
                ResourceGroupId::random(),
                state,
                submission,
                StoredJobResults {
                    outputs,
                    aggregator_state: None,
                    continuation_id: None,
                },
                None,
                0,
            )
            .err();
            assert!(
                matches!(
                    &error,
                    Some(DbError::CorruptedDbState(message)) if *message == expected_message
                ),
                "expected `{expected_message}`, got {error:?}"
            );
        }
    }

    #[test]
    fn a_context_needs_a_matching_aggregator_state_only_after_its_regular_tasks()
    -> anyhow::Result<()> {
        const SUM: AggregatorDescriptor = AggregatorDescriptor {
            operation: AggregatorOperation::Sum,
            value_type: AggregatorValueType::Int64,
        };

        let create_state =
            |state: JobState,
             descriptors: &[AggregatorDescriptor],
             aggregator_state: Option<JobAggregatorState>| {
                RecoverableJobContext::create(
                    JOB_ID,
                    ResourceGroupId::random(),
                    state,
                    create_validated_submission(
                        create_test_task_graph_with_aggregators(descriptors),
                        create_test_task_graph_input(),
                    ),
                    StoredJobResults {
                        outputs: Some(outputs()),
                        aggregator_state,
                        continuation_id: None,
                    },
                    None,
                    0,
                )
                .map(|context| context.into_parts().state)
            };
        let state_of = |num_aggregators: usize| JobAggregatorState {
            first_aggregator_id: AggregatorId::new(0),
            owned: vec![StoredAggregatorState::new(AggregatorOperation::Sum); num_aggregators],
            contributions: Vec::new(),
        };

        assert_eq!(
            create_state(JobState::Running, &[SUM], None)?,
            RecoverableJobState::Running
        );
        for (descriptors, stored_state) in [
            ([].as_slice(), None),
            (&[], Some(state_of(0))),
            (&[SUM], Some(state_of(1))),
        ] {
            assert_eq!(
                create_state(
                    JobState::BlockingOnChildren,
                    descriptors,
                    stored_state.clone()
                )?,
                RecoverableJobState::BlockingOnChildren {
                    outputs: outputs(),
                    aggregator_state: stored_state,
                }
            );
        }
        for stored_state in [None, Some(state_of(0)), Some(state_of(2))] {
            let result = create_state(JobState::BlockingOnChildren, &[SUM], stored_state.clone());
            assert!(
                matches!(
                    &result,
                    Err(DbError::CorruptedDbState(message))
                        if message.ends_with("has no aggregator state that matches its task graph")
                ),
                "{stored_state:?} gave {result:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn job_state_maps_every_recoverable_state() {
        for (state, expected) in [
            (RecoverableJobState::Ready, JobState::Ready),
            (RecoverableJobState::Running, JobState::Running),
            (
                RecoverableJobState::BlockingOnChildren {
                    outputs: outputs(),
                    aggregator_state: None,
                },
                JobState::BlockingOnChildren,
            ),
            (
                RecoverableJobState::CommitReady {
                    commit_task: termination_task("commit"),
                    outputs: outputs(),
                    aggregator_state: None,
                },
                JobState::CommitReady,
            ),
            (
                RecoverableJobState::CleanupReady {
                    cleanup_task: termination_task("cleanup"),
                },
                JobState::CleanupReady,
            ),
        ] {
            assert_eq!(state.job_state(), expected, "state: {state:?}");
        }
    }
}
