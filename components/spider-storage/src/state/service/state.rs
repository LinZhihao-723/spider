use std::net::IpAddr;
use std::pin::Pin;
use std::pin::pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;
use std::time::Duration;

use spider_core::job::JobProgress;
use spider_core::job::JobState;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorValue;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::TaskOutput;
use spider_core::types::io::TaskOutputsSerializer;
use spider_core::types::io::serialize_stage_result;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::RegisteredScheduler;
use spider_map_aggregator::store::MapStore;
use spider_tdl::error::TdlError;
use spider_utils::config::Host;
use spider_utils::shutdown::ShutdownHandle;
use tokio::sync::oneshot;
use tokio::task::JoinError;
use tokio::task::JoinHandle;
use tokio_util::task::TaskTracker;

use crate::cache::CheckedSuccessReport;
use crate::cache::aggregator::JobAggregators;
use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::ReportRejection;
use crate::cache::error::StaleStateError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::job::Visibility;
use crate::cache::tree::EventReceivers;
use crate::cache::tree::TreeControlBlock;
use crate::db::DbError;
use crate::db::DbStorage;
use crate::db::RootJobInsertion;
use crate::db::SubmissionLookup;
use crate::inbound_queue::CleanupTaskMarker;
use crate::inbound_queue::CommitTaskMarker;
use crate::inbound_queue::InboundBatch;
use crate::inbound_queue::InboundQueueEntry;
use crate::inbound_queue::InboundQueueReceiverHandle;
use crate::inbound_queue::InboundQueueSender;
use crate::job_submission::ChildJobSubmission;
use crate::job_submission::CompressedJobSubmission;
use crate::job_submission::ValidatedJobSubmission;
use crate::partial_mutation::PartialMutationGuard;
use crate::state::CommitterEnv;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocator;
use crate::state::JobIdAllocatorConfig;
use crate::state::JobLookup;
use crate::state::StorageServerError;
use crate::state::recovery::RecoveredJobTree;
use crate::state::service::inbound_slot::InboundPoll;
use crate::state::service::inbound_slot::InboundSlot;
use crate::state::service::submission_claims::ClaimOutcome;
use crate::state::service::submission_claims::SubmissionClaims;
use crate::state::spawn_committer;
use crate::state::tree_committer::RootCreation;
use crate::state::tree_committer::spawn_recovered_committer;
use crate::state::tree_committer::spawn_root_creation;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::HookContext;
use crate::test_hooks::HookPoint;
use crate::test_hooks::TestHooks;

/// Bundle of constructor parameters for [`ServiceState::new`].
///
/// This is a work-around for silencing the ` clippy::too_many_arguments ` warning.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `DbConnectorType` - The type of the DB-layer connector.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
pub struct ServiceStateParams<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> {
    pub db: DbConnectorType,
    pub session_id: SessionId,
    pub job_cache: JobCache<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    pub inbound_queue_sender: InboundQueueSenderType,
    pub inbound_queue_receiver: InboundQueueReceiverHandle,
    pub task_instance_pool_connector: TaskInstancePoolConnectorType,
    pub job_cache_gc_handle: JobCacheGcHandle,
    pub job_id_allocator_config: JobIdAllocatorConfig,
    pub job_creation_config: JobCreationConfig,
    pub shutdown_handle: ShutdownHandle,
    pub hooks: TestHooks,

    /// Adds up the maps of the service's jobs. Without it, the service rejects reports with maps.
    pub map_store: Option<Arc<MapStore>>,
}

/// A job that a submission created, or found created for its submission token, and the job's state
/// when the submission is answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmittedJob {
    pub job_id: JobId,
    pub state: JobState,
}

/// Per-request service state providing access to the storage layer.
///
/// Internally wraps a single [`Arc`] around [`ServiceStateInner`] so that cloning is cheap (one Arc
/// clone instead of cloning each field).
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `DbConnectorType` - The type of the DB-layer connector.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
#[derive(Clone)]
pub struct ServiceState<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> {
    pub(in crate::state) inner: Arc<
        ServiceStateInner<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>,
    >,
}

impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> ServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created [`ServiceState`] whose tree committers notify the GC actor when cached jobs
    /// terminate.
    #[must_use]
    pub fn new(
        params: ServiceStateParams<
            InboundQueueSenderType,
            DbConnectorType,
            TaskInstancePoolConnectorType,
        >,
    ) -> Self {
        let ServiceStateParams {
            db,
            session_id,
            job_cache,
            inbound_queue_sender,
            inbound_queue_receiver,
            task_instance_pool_connector,
            job_cache_gc_handle,
            job_id_allocator_config,
            job_creation_config,
            shutdown_handle,
            hooks,
            map_store,
        } = params;
        hooks.register_runtime(&shutdown_handle);
        let task_tracker = TaskTracker::new();
        let committer_env = Arc::new(CommitterEnv {
            db: db.clone(),
            job_cache: job_cache.clone(),
            job_cache_gc_handle,
            job_id_allocator: JobIdAllocator::new(
                db.clone(),
                job_id_allocator_config,
                task_tracker.clone(),
                shutdown_handle.clone(),
                hooks.clone(),
            ),
            job_creation: job_creation_config,
            inbound_queue_sender: inbound_queue_sender.clone(),
            shutdown_handle: shutdown_handle.clone(),
            hooks: hooks.clone(),
        });
        Self {
            inner: Arc::new(ServiceStateInner {
                db,
                session_id,
                job_cache,
                inbound_queue_sender,
                inbound_queue_receiver,
                task_instance_pool_connector,
                committer_env,
                submission_claims: SubmissionClaims::default(),
                has_previous_scheduler_connection: tokio::sync::Mutex::new(false),
                inbound_slot: InboundSlot::default(),
                shutdown_handle,
                task_tracker,
                hooks,
                map_store,
            }),
        }
    }

    /// # Returns
    ///
    /// The storage session ID owned by this service state.
    #[must_use]
    pub fn session_id(&self) -> SessionId {
        self.inner.session_id
    }

    /// Allocates a job ID, caches the job's control block under it as provisional, registers the
    /// job in the database, then makes the job visible and spawns its tree's committer. If the
    /// registration fails, the job's control block leaves the cache.
    ///
    /// # Returns
    ///
    /// The ID of the registered job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_body`]'s errors.
    /// * [`JobIdAllocator::allocate_one`]'s errors.
    /// * [`SharedJobControlBlock::create`]'s errors.
    /// * [`JobCache::insert`]'s errors.
    /// * [`validate_root_submission`]'s errors.
    /// * [`ExternalJobOrchestration::register`]'s errors, as [`StorageServerError`].
    /// * [`TestHooks::hit`]'s errors, as [`CacheError`].
    pub async fn register_job(
        &self,
        resource_group_id: ResourceGroupId,
        compressed_serialized_task_graph: Vec<u8>,
        compressed_serialized_task_graph_input: Vec<u8>,
    ) -> Result<JobId, StorageServerError> {
        let job_submission = validate_root_submission(
            compressed_serialized_task_graph,
            compressed_serialized_task_graph_input,
        )?;

        let this = self.clone();
        self.spawn_body(async move {
            let job_id = this
                .inner
                .committer_env
                .job_id_allocator
                .allocate_one()
                .await?;
            let (tree, receivers) = TreeControlBlock::new(this.inner.shutdown_handle.clone());
            let tree = tree.with_map_store(this.inner.map_store.clone());
            let (jcb, compressed_job_submission) = SharedJobControlBlock::create(
                job_id,
                resource_group_id,
                job_submission,
                this.inner.inbound_queue_sender.clone(),
                this.inner.task_instance_pool_connector.clone(),
                this.inner.hooks.clone(),
                tree,
            )
            .await?;
            this.inner.job_cache.insert(jcb.clone()).await?;
            tracing::info!(
                job_id = ? job_id,
                rg_id = ? resource_group_id,
                "Job inserted in cache.",
            );

            if let Err(error) = this
                .inner
                .db
                .register(job_id, resource_group_id, &compressed_job_submission)
                .await
            {
                this.inner.job_cache.remove(job_id).await;
                return Err(error.into());
            }
            let partial_mutation_guard =
                PartialMutationGuard::new(&this.inner.shutdown_handle, job_id);
            tracing::info!(
                job_id = ? job_id,
                rg_id = ? resource_group_id,
                "Job registered in DB."
            );

            this.inner
                .hooks
                .hit(HookPoint::RegisterJobAfterInsert, || -> HookContext {
                    HookContext::job(job_id)
                })
                .await
                .map_err(CacheError::from)?;

            this.spawn_tree_committer(jcb.clone(), receivers);
            partial_mutation_guard.disarm();
            debug_assert_eq!(
                jcb.visibility(),
                Visibility::Committed,
                "a registered job should be visible once its registration returns"
            );

            Ok(job_id)
        })
        .await
    }

    /// Submits a job: registers it and starts it, creating at most one job per `submission_token`
    /// unless the submission is a `first_attempt`.
    ///
    /// A new job is created [`JobState::Running`] and handed to its tree's committer, whose
    /// creation round caches it as provisional, publishes its ready tasks if early publication is
    /// enabled, inserts it with `submission_token` and marks it committed. The submission is
    /// answered once the job is committed; without early publication, the job's ready tasks are
    /// published once the submission is answered. A submission whose token names a job of a
    /// concurrent submission of the token creates nothing and is answered with that job. A
    /// submission that is not a `first_attempt` whose token names a job created by this process or
    /// an earlier one creates nothing and is answered with the job of the lowest ID. A
    /// `first_attempt` doesn't look its token up: with early publication, its job is inserted, with
    /// its token, in one fenced statement in the creation round while the job's ready tasks are
    /// published. If a job of its token exists, another job carrying the same token is created, and
    /// repeats are answered with the job of the lowest ID.
    ///
    /// # Returns
    ///
    /// The submitted job, in its current state, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::BadRequest`] if:
    ///   * The job's submission is larger than one row of the database can hold.
    ///   * The job has no ready task.
    ///   * `submission_token` names a job of another resource group.
    /// * [`StorageServerError::Stopping`] if the service is shutting down before the job is handed
    ///   to its committer.
    /// * [`CacheError::Internal`] if the job's creation round fails, with
    ///   [`InternalError::TreePoisoned`] as its cause.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_body_to_completion`]'s errors.
    /// * [`Self::answer_with_submitted_job`]'s errors.
    /// * [`InternalJobOrchestration::ensure_resource_group_exists`]'s errors.
    /// * [`JobIdAllocator::allocate_one`]'s errors.
    /// * [`SharedJobControlBlock::create_started`]'s errors.
    /// * [`SharedJobControlBlock::get_ready_task_indices`]'s errors.
    /// * [`Self::open_or_defer_root_creation`]'s errors.
    /// * [`validate_root_submission`]'s errors.
    pub async fn submit_job(
        &self,
        resource_group_id: ResourceGroupId,
        compressed_serialized_task_graph: Vec<u8>,
        compressed_serialized_task_graph_input: Vec<u8>,
        submission_token: SubmissionToken,
        first_attempt: bool,
    ) -> Result<SubmittedJob, StorageServerError> {
        let job_submission = validate_root_submission(
            compressed_serialized_task_graph,
            compressed_serialized_task_graph_input,
        )?;
        let submission_size = job_submission.compressed().merged_len();
        let max_row_payload = self.inner.db.max_row_payload();
        if submission_size > max_row_payload {
            return Err(StorageServerError::BadRequest(format!(
                "the job submission of {submission_size} bytes exceeds the limit of \
                 {max_row_payload} bytes"
            )));
        }

        let this = self.clone();
        self.spawn_body_to_completion(async move {
            let claim = match this
                .inner
                .submission_claims
                .claim(submission_token, resource_group_id)
                .await
            {
                ClaimOutcome::Claimed(claim) => claim,
                ClaimOutcome::Submitted(job_id) => {
                    return this.answer_with_submitted_job(job_id).await;
                }
                ClaimOutcome::SubmittedInAnotherResourceGroup => {
                    return Err(token_of_another_resource_group());
                }
            };
            if this.inner.shutdown_handle.is_cancelled() {
                return Err(Self::stopping_error());
            }
            this.inner
                .db
                .ensure_resource_group_exists(resource_group_id)
                .await?;
            let job_id = this.job_id_allocator().allocate_one().await?;
            let (tree, receivers) = TreeControlBlock::new(this.inner.shutdown_handle.clone());
            let tree = tree.with_map_store(this.inner.map_store.clone());
            let (jcb, compressed_job_submission) = SharedJobControlBlock::create_started(
                job_id,
                resource_group_id,
                job_submission,
                this.inner.inbound_queue_sender.clone(),
                this.inner.task_instance_pool_connector.clone(),
                this.inner.hooks.clone(),
                tree,
            )
            .await?;
            let ready_task_indices = jcb.get_ready_task_indices().await?;
            if ready_task_indices.is_empty() {
                return Err(StorageServerError::BadRequest(
                    "the job has no ready task".to_owned(),
                ));
            }

            let lookup = this
                .open_or_defer_root_creation(RootJobInsertion {
                    job_id,
                    resource_group_id,
                    compressed_job_submission,
                    submission_token,
                    first_attempt,
                })
                .await?;
            let pending = match lookup {
                SubmissionLookup::Unsubmitted(pending) => pending,
                SubmissionLookup::Submitted {
                    job_id: submitted_job_id,
                    resource_group_id: submitted_resource_group_id,
                } => {
                    if submitted_resource_group_id != resource_group_id {
                        return Err(token_of_another_resource_group());
                    }
                    return this.answer_with_submitted_job(submitted_job_id).await;
                }
            };
            if this.inner.shutdown_handle.is_cancelled() {
                return Err(Self::stopping_error());
            }
            let (creation_reply, creation_outcome) = oneshot::channel();
            spawn_root_creation(
                &this.inner.task_tracker,
                Arc::clone(&this.inner.committer_env),
                jcb,
                receivers,
                RootCreation {
                    ready_task_indices,
                    pending,
                },
                creation_reply,
            );
            let state = creation_outcome
                .await
                .map_err(|_| CacheError::Internal(InternalError::TreePoisoned))?;
            claim.succeed(job_id);
            Ok(SubmittedJob { job_id, state })
        })
        .await
    }

    /// Starts a root job for execution.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Cache`] if the job is not in the cache and is in a terminal state in
    ///   the database, with [`StaleStateError::JobAlreadyTerminated`] as its cause.
    /// * [`StorageServerError::BadRequest`] if the job is a child job (cache path).
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_body`]'s errors.
    /// * [`Self::look_up_for_client`]'s errors, with [`Self::uncached_root_state`] as its read.
    /// * [`SharedJobControlBlock::start`]'s errors, if the job is in the cache.
    /// * [`Self::reread_non_terminal_uncached_root`]'s errors, if the job is not in the cache (DB
    ///   fallback).
    pub async fn start_job(&self, job_id: JobId) -> Result<(), StorageServerError> {
        let this = self.clone();
        self.spawn_body(async move {
            let state = match this
                .look_up_for_client(job_id, this.uncached_root_state(job_id))
                .await?
            {
                ClientLookup::Cached(jcb) => {
                    if !jcb.is_root() {
                        return Err(not_a_root_job(job_id));
                    }
                    jcb.start().await?;
                    tracing::info!(
                        job_id = ? job_id,
                        "Job started.",
                    );
                    return Ok(());
                }
                ClientLookup::Uncached(state) => state,
            };
            let state = this
                .reread_non_terminal_uncached_root(job_id, state)
                .await?;
            Err(StorageServerError::Cache(CacheError::StaleState(
                StaleStateError::JobAlreadyTerminated(state),
            )))
        })
        .await
    }

    /// Cancels a root job and the rest of its tree.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The job state after the cancellation operation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache and not in the
    ///   database.
    /// * [`StorageServerError::BadRequest`] if the job is a child job (cache path).
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_body`]'s errors.
    /// * [`Self::look_up_for_client`]'s errors, with [`Self::uncached_root_state`] as its read,
    ///   except [`DbError::JobNotFound`].
    /// * [`SharedJobControlBlock::cancel`]'s errors, if the job is in the cache.
    /// * [`Self::reread_non_terminal_uncached_root`]'s errors, if the job is not in the cache (DB
    ///   fallback).
    pub async fn cancel_job(&self, job_id: JobId) -> Result<JobState, StorageServerError> {
        let this = self.clone();
        self.spawn_body(async move {
            let lookup = match this
                .look_up_for_client(job_id, this.uncached_root_state(job_id))
                .await
            {
                Err(StorageServerError::Db(DbError::JobNotFound(_))) => {
                    return Err(StorageServerError::JobNotFound(job_id));
                }
                lookup => lookup?,
            };
            match lookup {
                ClientLookup::Cached(jcb) => {
                    if !jcb.is_root() {
                        return Err(not_a_root_job(job_id));
                    }
                    let state = jcb.cancel().await?;
                    jcb.held_tasks().wait_until_none().await;
                    tracing::info!(
                        job_id = ? job_id,
                        "Job cancelled.",
                    );
                    Ok(state)
                }
                ClientLookup::Uncached(state) => {
                    this.reread_non_terminal_uncached_root(job_id, state).await
                }
            }
        })
        .await
    }

    /// Gets the state of a job.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The state of the job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::look_up_for_client`]'s errors.
    /// * [`ExternalJobOrchestration::get_state`]'s errors, if the job is not in the cache (DB
    ///   fallback).
    pub async fn get_job_state(&self, job_id: JobId) -> Result<JobState, StorageServerError> {
        let db_read = async { Ok(self.inner.db.get_state(job_id).await?) };
        match self.look_up_for_client(job_id, db_read).await? {
            ClientLookup::Cached(jcb) => Ok(jcb.state().await),
            ClientLookup::Uncached(state) => Ok(state),
        }
    }

    /// Gets the result of a root job: its outputs, or the result of its continuation if it has one.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The result of the job on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::BadRequest`] if the job is a child job (cache path).
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::look_up_for_client`]'s errors.
    /// * [`Self::cached_job_result`]'s errors, if the job is in the cache.
    /// * [`Self::uncached_root_state`]'s errors, if the job is not in the cache (DB fallback).
    /// * [`ExternalJobOrchestration::get_outputs`]'s errors, if the job is not in the cache (DB
    ///   fallback).
    pub async fn get_job_outputs(
        &self,
        job_id: JobId,
    ) -> Result<Vec<TaskOutput>, StorageServerError> {
        let db_read = async {
            self.uncached_root_state(job_id).await?;
            Ok(self.inner.db.get_outputs(job_id).await?)
        };
        match self.look_up_for_client(job_id, db_read).await? {
            ClientLookup::Cached(jcb) => {
                if !jcb.is_root() {
                    return Err(not_a_root_job(job_id));
                }
                self.cached_job_result(jcb).await
            }
            ClientLookup::Uncached(outputs) => Ok(outputs),
        }
    }

    /// Gets the values of the aggregators that a succeeded job, a root or a child, defines.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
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
    /// * [`Self::look_up_for_client`]'s errors.
    /// * [`SharedJobControlBlock::get_aggregator_values`]'s errors, if the job is in the cache.
    /// * [`ExternalJobOrchestration::get_aggregator_state`]'s errors, if the job is not in the
    ///   cache (DB fallback).
    pub async fn get_job_aggregator_values(
        &self,
        job_id: JobId,
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, StorageServerError> {
        let db_read = async { Ok(self.inner.db.get_aggregator_state(job_id).await?) };
        match self.look_up_for_client(job_id, db_read).await? {
            ClientLookup::Cached(jcb) => Ok(jcb.get_aggregator_values().await?),
            ClientLookup::Uncached(state) => {
                Ok(state.map_or_else(Vec::new, |state| state.owned_values()))
            }
        }
    }

    /// Gets pairs of the map of an aggregator that a succeeded job defines.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The page of pairs that answers `query` on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::BadRequest`] if the query is invalid, or if the job doesn't define
    ///   `aggregator_id` as an aggregator of maps.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::look_up_for_client`]'s errors.
    /// * [`crate::db::ExternalJobOrchestration::get_aggregator_state`]'s errors.
    /// * [`crate::db::ExternalJobOrchestration::get_aggregator_map`]'s errors.
    pub async fn get_job_aggregator_map(
        &self,
        job_id: JobId,
        aggregator_id: AggregatorId,
        query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, StorageServerError> {
        query
            .validate()
            .map_err(|e| StorageServerError::BadRequest(e.to_string()))?;
        let db_read = async { Ok(self.inner.db.get_aggregator_state(job_id).await?) };
        let state = match self.look_up_for_client(job_id, db_read).await? {
            ClientLookup::Cached(_) => self.inner.db.get_aggregator_state(job_id).await?,
            ClientLookup::Uncached(state) => state,
        };
        let (position, result) = state
            .and_then(|state| state.find_map(aggregator_id))
            .ok_or_else(|| {
                StorageServerError::BadRequest(format!(
                    "job {job_id} doesn't define aggregator {} as one of maps",
                    aggregator_id.get()
                ))
            })?;
        Ok(self
            .inner
            .db
            .get_aggregator_map(job_id, position, result, query)
            .await?)
    }

    /// Gets the direct children of a job, without provisional ones.
    ///
    /// # Returns
    ///
    /// The IDs of the job's children, in ascending order, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ExternalJobOrchestration::get_child_ids`]'s errors.
    pub async fn get_child_job_ids(&self, job_id: JobId) -> Result<Vec<JobId>, StorageServerError> {
        let mut child_ids = Vec::new();
        for child_id in self.inner.db.get_child_ids(job_id).await? {
            if !matches!(
                self.inner.job_cache.get_visible(child_id).await,
                JobLookup::Provisional
            ) {
                child_ids.push(child_id);
            }
        }
        Ok(child_ids)
    }

    /// Gets the error message of a job from the database.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The error message of the job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::look_up_for_client`]'s errors.
    /// * [`ExternalJobOrchestration::get_error`]'s errors.
    pub async fn get_job_error(&self, job_id: JobId) -> Result<String, StorageServerError> {
        let db_read = async { Ok(self.inner.db.get_error(job_id).await?) };
        match self.look_up_for_client(job_id, db_read).await? {
            ClientLookup::Cached(_) => Ok(self.inner.db.get_error(job_id).await?),
            ClientLookup::Uncached(error_message) => Ok(error_message),
        }
    }

    /// Waits until a root job has ended, but at most for `wait`.
    ///
    /// A provisional job is answered as absent (see [`Self::look_up_for_client`]).
    ///
    /// # Returns
    ///
    /// The state of the job, with its result (see [`Self::get_job_outputs`]) or its error message if
    /// it has ended, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::BadRequest`] if the job is a child job (cache path).
    /// * [`StorageServerError::Stopping`] if the service shuts down first.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::look_up_for_client`]'s errors, with [`Self::uncached_root_state`] as its read.
    /// * [`Self::cached_job_result`]'s errors, if the job is in the cache.
    /// * [`Self::uncached_root_state`]'s errors, if the job is not in the cache (DB fallback).
    /// * [`ExternalJobOrchestration::get_outputs`]'s errors, if the job is not in the cache (DB
    ///   fallback).
    /// * [`ExternalJobOrchestration::get_error`]'s errors.
    pub async fn wait_job(
        &self,
        job_id: JobId,
        wait: Duration,
    ) -> Result<JobProgress, StorageServerError> {
        let lookup = self
            .look_up_for_client(job_id, self.uncached_root_state(job_id))
            .await?;
        let end = async {
            match &lookup {
                ClientLookup::Uncached(state) if state.is_terminal() => Ok(*state),
                ClientLookup::Uncached(_) => std::future::pending().await,
                ClientLookup::Cached(jcb) if !jcb.is_root() => Err(not_a_root_job(job_id)),
                ClientLookup::Cached(jcb) => Ok(jcb.wait_for_end().await),
            }
        };
        let state = tokio::select! {
            biased;
            state = end => state?,
            () = self.inner.shutdown_handle.cancelled() => return Err(Self::stopping_error()),
            () = tokio::time::sleep(wait) => match &lookup {
                ClientLookup::Cached(jcb) => jcb.state().await,
                ClientLookup::Uncached(_) => self.uncached_root_state(job_id).await?,
            },
        };
        let outputs = match &lookup {
            _ if state != JobState::Succeeded => None,
            ClientLookup::Cached(jcb) => Some(self.cached_job_result(jcb.clone()).await?),
            ClientLookup::Uncached(_) => Some(self.inner.db.get_outputs(job_id).await?),
        };
        let error = if state == JobState::Failed {
            Some(self.inner.db.get_error(job_id).await?)
        } else {
            None
        };
        Ok(JobProgress {
            state,
            outputs,
            error,
        })
    }

    /// Resends ready tasks for all jobs in the cache to the inbound queue, provisional jobs
    /// included only if early publication is enabled.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobCache::resend_ready_tasks`]'s errors.
    pub async fn resend_ready_tasks(&self) -> Result<(), StorageServerError> {
        self.inner
            .job_cache
            .resend_ready_tasks(self.includes_provisional_jobs_in_resends())
            .await
    }

    pub(super) async fn cached_job(
        &self,
        job_id: JobId,
    ) -> Result<
        SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        StorageServerError,
    > {
        self.inner
            .job_cache
            .get(job_id)
            .await
            .ok_or(StorageServerError::JobNotFound(job_id))
    }

    /// Creates a task instance for the given task and registers it in the task instance pool.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_session`]'s errors.
    /// * [`Self::spawn_body`]'s errors.
    /// * [`Self::create_instance`]'s errors.
    pub async fn create_task_instance(
        &self,
        session_id: SessionId,
        job_id: JobId,
        task_id: TaskId,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, StorageServerError> {
        self.validate_session(session_id)?;
        let this = self.clone();
        self.spawn_body(async move {
            let jcb = this
                .inner
                .job_cache
                .get(job_id)
                .await
                .ok_or(StorageServerError::JobNotFound(job_id))?;
            let exe_context = this
                .create_instance(&jcb, task_id, execution_manager_id)
                .await?;
            tracing::info!(
                job_id = ? job_id,
                task_id = ? task_id,
                execution_manager_id = ? execution_manager_id,
                task_instance_id = ? exe_context.task_instance_id,
                "Task instance created.",
            );
            Ok(exe_context)
        })
        .await
    }

    /// Marks a task instance as succeeded, with the child jobs that its report creates, its
    /// serialized [`AggregatorUpdates`](spider_core::task::AggregatorUpdates), and its serialized
    /// [`AggregatorMaps`](spider_core::task::AggregatorMaps). The last two are empty if there are
    /// none.
    ///
    /// A job's reports with children are serialized once they reach the job's child job quota lock,
    /// in the order they reach it (see [`SharedJobControlBlock::succeed_task_instance`]).
    ///
    /// A report may be rejected instead:
    ///
    /// * A report is rejected if it breaks a limit of [`crate::limits`], if a child fails to
    ///   decode, if its number of outputs doesn't match its task's, or if its contributions to
    ///   aggregators are invalid (see [`ReportRejection`]).
    /// * A rejected report fails its task instance (see [`Self::fail_task_instance`]).
    /// * The call still succeeds, with the job state after the failure, so the caller isn't told
    ///   that the report was rejected.
    ///
    /// # Returns
    ///
    /// The current job state after the operation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_session`]'s errors.
    /// * [`Self::spawn_body`]'s errors.
    /// * [`SharedJobControlBlock::succeed_task_instance`]'s errors, except
    ///   [`CacheError::ReportRejected`], which fails the task instance instead.
    /// * [`Self::fail_rejected_report`]'s errors, if the report is rejected.
    /// * [`spider_core::types::io::TaskOutputsSerializer::deserialize`]'s errors, as
    ///   [`StorageServerError::Tdl`], with their message in a [`TdlError::DeserializationError`].
    #[expect(
        clippy::too_many_arguments,
        reason = "a report has four payloads and four identifiers"
    )]
    pub async fn succeed_task_instance(
        &self,
        session_id: SessionId,
        job_id: JobId,
        task_instance_id: TaskInstanceId,
        task_index: TaskIndex,
        serialized_outputs: Vec<u8>,
        children: Vec<ChildJobSubmission>,
        serialized_aggregator_updates: Vec<u8>,
        serialized_aggregator_maps: Vec<u8>,
    ) -> Result<JobState, StorageServerError> {
        self.validate_session(session_id)?;
        let task_outputs = TaskOutputsSerializer::deserialize(&serialized_outputs)
            .map_err(|e| StorageServerError::Tdl(TdlError::DeserializationError(e.to_string())))?;
        let this = self.clone();
        self.spawn_body(async move {
            let jcb = this
                .inner
                .job_cache
                .get(job_id)
                .await
                .ok_or(StorageServerError::JobNotFound(job_id))?;
            let report = match CheckedSuccessReport::create(
                task_outputs,
                children,
                serialized_aggregator_updates,
                serialized_aggregator_maps,
                this.inner.db.max_statement_payload(),
            ) {
                Ok(report) => report,
                Err(rejection) => {
                    return Self::fail_rejected_report(
                        &jcb,
                        task_instance_id,
                        task_index,
                        &rejection,
                    )
                    .await;
                }
            };
            let state = match jcb
                .succeed_task_instance(task_instance_id, task_index, report)
                .await
            {
                Err(CacheError::ReportRejected(rejection)) => {
                    return Self::fail_rejected_report(
                        &jcb,
                        task_instance_id,
                        task_index,
                        &rejection,
                    )
                    .await;
                }
                result => result?,
            };
            tracing::info!(
                job_id = ? job_id,
                task_id = ? TaskId::Index(task_index),
                task_instance_id = ? task_instance_id,
                job_state = ? state,
                "Task instance succeeded.",
            );
            Ok(state)
        })
        .await
    }

    /// Marks a commit task instance as succeeded.
    ///
    /// # Returns
    ///
    /// The current job state after the operation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_session`]'s errors.
    /// * [`Self::spawn_body`]'s errors.
    /// * [`SharedJobControlBlock::succeed_commit_task_instance`]'s errors.
    pub async fn succeed_commit_task_instance(
        &self,
        session_id: SessionId,
        job_id: JobId,
        task_instance_id: TaskInstanceId,
    ) -> Result<JobState, StorageServerError> {
        self.validate_session(session_id)?;
        let this = self.clone();
        self.spawn_body(async move {
            let jcb = this
                .inner
                .job_cache
                .get(job_id)
                .await
                .ok_or(StorageServerError::JobNotFound(job_id))?;
            let state = jcb.succeed_commit_task_instance(task_instance_id).await?;
            tracing::info!(
                job_id = ? job_id,
                task_id = ? TaskId::Commit,
                task_instance_id = ? task_instance_id,
                job_state = ? state,
                "Task instance succeeded.",
            );
            Ok(state)
        })
        .await
    }

    /// Marks a cleanup task instance as succeeded.
    ///
    /// # Returns
    ///
    /// The current job state after the operation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_session`]'s errors.
    /// * [`Self::spawn_body`]'s errors.
    /// * [`SharedJobControlBlock::succeed_cleanup_task_instance`]'s errors.
    pub async fn succeed_cleanup_task_instance(
        &self,
        session_id: SessionId,
        job_id: JobId,
        task_instance_id: TaskInstanceId,
    ) -> Result<JobState, StorageServerError> {
        self.validate_session(session_id)?;
        let this = self.clone();
        self.spawn_body(async move {
            let jcb = this
                .inner
                .job_cache
                .get(job_id)
                .await
                .ok_or(StorageServerError::JobNotFound(job_id))?;
            let state = jcb.succeed_cleanup_task_instance(task_instance_id).await?;
            tracing::info!(
                job_id = ? job_id,
                task_id = ? TaskId::Cleanup,
                task_instance_id = ? task_instance_id,
                job_state = ? state,
                "Task instance succeeded.",
            );
            Ok(state)
        })
        .await
    }

    /// Marks a task instance as failed.
    ///
    /// A failure with no retry left fails the job, and the job's tree if the job's parent blocks on
    /// its children (see [`SharedJobControlBlock::fail_task_instance`]).
    ///
    /// # Returns
    ///
    /// The current job state after the operation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is not in the cache.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::validate_session`]'s errors.
    /// * [`Self::spawn_body`]'s errors.
    /// * [`SharedJobControlBlock::fail_task_instance`]'s errors.
    pub async fn fail_task_instance(
        &self,
        session_id: SessionId,
        job_id: JobId,
        task_instance_id: TaskInstanceId,
        task_id: TaskId,
        error: String,
    ) -> Result<JobState, StorageServerError> {
        self.validate_session(session_id)?;
        let this = self.clone();
        self.spawn_body(async move {
            let jcb = this
                .inner
                .job_cache
                .get(job_id)
                .await
                .ok_or(StorageServerError::JobNotFound(job_id))?;
            let state = jcb
                .fail_task_instance(task_instance_id, task_id, error)
                .await?;
            tracing::info!(
                job_id = ? job_id,
                task_id = ? task_id,
                task_instance_id = ? task_instance_id,
                job_state = ? state,
                "Task instance failed.",
            );
            Ok(state)
        })
        .await
    }

    /// Adds a resource group with the given credentials.
    ///
    /// # Returns
    ///
    /// The ID of the created resource group on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ResourceGroupManagement::add`]'s errors.
    pub async fn add_resource_group(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, StorageServerError> {
        let rg_id = self.inner.db.add(credentials).await?;
        tracing::info!(
            rg_id = ? rg_id,
            "Resource group added.",
        );
        Ok(rg_id)
    }

    /// Adds a resource group or verifies the password of an existing resource group.
    ///
    /// # Returns
    ///
    /// The ID of the created or verified resource group on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ResourceGroupManagement::add_or_verify`]'s errors.
    pub async fn add_or_verify_resource_group(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, StorageServerError> {
        let rg_id = self.inner.db.add_or_verify(credentials).await?;
        tracing::info!(
            rg_id = ? rg_id,
            "Resource group added or verified.",
        );
        Ok(rg_id)
    }

    /// Verifies the password of a resource group.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ResourceGroupManagement::verify`]'s errors, as [`StorageServerError`].
    pub async fn verify_resource_group(
        &self,
        resource_group_id: ResourceGroupId,
        password: &[u8],
    ) -> Result<(), StorageServerError> {
        self.inner
            .db
            .verify(resource_group_id, password)
            .await
            .map_err(StorageServerError::from)
    }

    /// Polls the inbound queue for task entries.
    ///
    /// # Returns
    ///
    /// Up to `max_tasks` inbound queue entries received within the `wait` duration on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueReceiverHandle::recv_tasks`]'s errors, as [`CacheError::Internal`].
    pub async fn poll_ready_tasks(
        &self,
        max_tasks: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<TaskIndex>>, StorageServerError> {
        self.inner
            .inbound_queue_receiver
            .recv_tasks(max_tasks, wait)
            .await
            .map_err(|e| CacheError::Internal(e).into())
    }

    /// Polls the inbound queue for commit-ready task entries.
    ///
    /// # Returns
    ///
    /// Up to `max_tasks` commit-ready task entries received within the `wait` duration on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueReceiverHandle::recv_commits`]'s errors, as [`CacheError::Internal`].
    pub async fn poll_commit_ready_tasks(
        &self,
        max_tasks: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<CommitTaskMarker>>, StorageServerError> {
        self.inner
            .inbound_queue_receiver
            .recv_commits(max_tasks, wait)
            .await
            .map_err(|e| CacheError::Internal(e).into())
    }

    /// Polls the inbound queue for cleanup-ready task entries.
    ///
    /// # Returns
    ///
    /// Up to `max_tasks` cleanup-ready task entries received within the `wait` duration on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueReceiverHandle::recv_cleanups`]'s errors, as [`CacheError::Internal`].
    pub async fn poll_cleanup_ready_tasks(
        &self,
        max_tasks: usize,
        wait: Duration,
    ) -> Result<Vec<InboundQueueEntry<CleanupTaskMarker>>, StorageServerError> {
        self.inner
            .inbound_queue_receiver
            .recv_cleanups(max_tasks, wait)
            .await
            .map_err(|e| CacheError::Internal(e).into())
    }

    /// Polls all lanes of the inbound queue.
    ///
    /// If this replaces an older scheduler, all ready tasks are re-enqueued as in
    /// [`Self::register_scheduler`].
    ///
    /// # Returns
    ///
    /// The next batch on success, or an empty one if:
    ///
    /// * `session_id` is not the storage session.
    /// * No entry arrives within the `wait` duration.
    /// * The service is shutting down.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundSlot::begin_poll`]'s errors.
    /// * [`InboundSlot::next_batch`]'s errors.
    pub async fn poll_inbound(
        &self,
        scheduler_id: SchedulerId,
        session_id: SessionId,
        acked_seq: u64,
        max_ready: usize,
        wait: Duration,
    ) -> Result<Arc<InboundBatch>, StorageServerError> {
        let receiver = &self.inner.inbound_queue_receiver;
        let slot = &self.inner.inbound_slot;
        let InboundPoll {
            generation,
            has_replaced_owner,
        } = slot.begin_poll(scheduler_id)?;
        receiver.arrival().notify_waiters();
        if has_replaced_owner {
            self.spawn_ready_task_resend();
        }
        if session_id != self.inner.session_id {
            return Ok(Arc::default());
        }
        let mut deadline = pin!(tokio::time::sleep(wait));
        loop {
            let mut arrived = pin!(receiver.arrival().notified());
            arrived.as_mut().enable();
            let batch = slot.next_batch(scheduler_id, generation, acked_seq, || {
                receiver.try_drain(max_ready, MAX_TASKS_PER_BATCH, MAX_TERMINATIONS_PER_BATCH)
            })?;
            if let Some(batch) = batch {
                return Ok(batch);
            }
            tokio::select! {
                biased;
                () = self.inner.shutdown_handle.cancelled() => return Ok(Arc::default()),
                () = &mut deadline => return Ok(Arc::default()),
                () = arrived => {}
            }
        }
    }

    /// Registers an execution manager.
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
    /// ## Forwarded from calls
    ///
    /// * [`ExecutionManagerLivenessManagement::register_execution_manager`]'s errors.
    pub async fn register_execution_manager(
        &self,
        ip_address: IpAddr,
        resource_group_credentials: Option<ExternalResourceGroupCredentials>,
    ) -> Result<(ExecutionManagerId, Option<ResourceGroupId>), StorageServerError> {
        let registration = self
            .inner
            .db
            .register_execution_manager(ip_address, resource_group_credentials)
            .await?;
        tracing::info!(
            em_id = ? registration.0,
            rg_id = ? registration.1,
            ip = ? ip_address,
            "Execution manager registered.",
        );
        Ok(registration)
    }

    /// Updates the heartbeat of an execution manager.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ExecutionManagerLivenessManagement::update_execution_manager_heartbeat`]'s errors.
    pub async fn update_execution_manager_heartbeat(
        &self,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<(), StorageServerError> {
        self.inner
            .db
            .update_execution_manager_heartbeat(execution_manager_id)
            .await?;
        tracing::info!(
            em_id = ? execution_manager_id,
            "Execution manager heartbeat updated.",
        );
        Ok(())
    }

    /// Registers a scheduler.
    ///
    /// Scheduler registration is mutually exclusive: only one registration request can be processed
    /// at a time. Registering a scheduler invalidates any scheduler that was previously registered.
    ///
    /// If this replaces an existing scheduler, including one that has polled this service without
    /// registering with it, all ready tasks are re-enqueued in a background task so they become
    /// visible in the inbound queue for the newly registered scheduler, as
    /// [`Self::resend_ready_tasks`] does.
    ///
    /// # Returns
    ///
    /// The ID of the registered scheduler on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SchedulerRegistrationManagement::register_scheduler`]'s errors.
    pub async fn register_scheduler(
        &self,
        host: Host,
        port: u16,
    ) -> Result<SchedulerId, StorageServerError> {
        let mut has_previous_scheduler_connection =
            self.inner.has_previous_scheduler_connection.lock().await;
        let scheduler_id = self
            .inner
            .db
            .register_scheduler(host.as_str(), port)
            .await?;
        tracing::info!(
            scheduler_id = ? scheduler_id,
            host = % host,
            port,
            "Scheduler registered.",
        );
        let has_consumer = self.inner.inbound_slot.register(scheduler_id);
        self.inner.inbound_queue_receiver.arrival().notify_waiters();
        if *has_previous_scheduler_connection || has_consumer {
            self.spawn_ready_task_resend();
        }
        *has_previous_scheduler_connection = true;
        drop(has_previous_scheduler_connection);
        Ok(scheduler_id)
    }

    /// Gets registered schedulers.
    ///
    /// # Returns
    ///
    /// The registered schedulers on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SchedulerRegistrationManagement::get_schedulers`]'s errors, as [`StorageServerError`].
    pub async fn get_schedulers(&self) -> Result<Vec<RegisteredScheduler>, StorageServerError> {
        self.inner
            .db
            .get_schedulers()
            .await
            .map_err(StorageServerError::from)
    }

    /// # Returns
    ///
    /// A snapshot of the control blocks of the cached jobs (see [`JobCache::snapshot`]).
    #[cfg(any(test, feature = "test-hooks"))]
    pub async fn cached_jobs(
        &self,
    ) -> Vec<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>> {
        self.inner.job_cache.snapshot().await
    }

    /// # Returns
    ///
    /// The tracker of the service's spawned handler bodies, tree committers and job ID range
    /// reservations.
    #[must_use]
    pub(crate) fn task_tracker(&self) -> &TaskTracker {
        &self.inner.task_tracker
    }

    /// # Returns
    ///
    /// The allocator of the service's job IDs.
    #[must_use]
    pub(crate) fn job_id_allocator(&self) -> &JobIdAllocator<DbConnectorType> {
        &self.inner.committer_env.job_id_allocator
    }

    /// Makes `root`, the cached provisional root job of a new one-job tree whose row has committed,
    /// visible, and spawns into the service's task tracker the tree's committer, which receives the
    /// tree's events from `receivers`.
    ///
    /// The caller must run in a task of the service's task tracker, or before the service serves
    /// requests, so that [`crate::state::Runtime::stop`] cannot miss the committer.
    pub(crate) fn spawn_tree_committer(
        &self,
        root: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        receivers: EventReceivers,
    ) {
        spawn_committer(
            &self.inner.task_tracker,
            Arc::clone(&self.inner.committer_env),
            root,
            receivers,
        );
    }

    /// Runs a handler body as a task in the service's task tracker, so that dropping the caller's
    /// future does not cut the body short, and waits for its result, raced against the service's
    /// shutdown.
    ///
    /// If the caller stops waiting for the result, a panic of the body still shuts the service down
    /// fatally, and so does a fatal error (see [`StorageServerError::is_fatal`]) unless the service
    /// is already shutting down gracefully.
    ///
    /// # Type Parameters
    ///
    /// * `ReturnType` - The type of the value that the body returns on success.
    ///
    /// # Returns
    ///
    /// The body's result on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Stopping`] if the service is shutting down before the body finishes.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_tracked_body`]'s errors.
    /// * [`Self::handler_body_result`]'s errors.
    pub(super) async fn spawn_body<ReturnType: Send + 'static>(
        &self,
        body: impl Future<Output = Result<ReturnType, StorageServerError>> + Send + 'static,
    ) -> Result<ReturnType, StorageServerError> {
        let mut handler_body_join_guard = self.spawn_tracked_body(body)?;
        tokio::select! {
            biased;
            result = &mut handler_body_join_guard => self.handler_body_result(result),
            () = self.inner.shutdown_handle.cancelled() => Err(Self::stopping_error()),
        }
    }

    /// Runs a handler body as [`Self::spawn_body`] does, but waits for its result even while the
    /// service shuts down, for a body that must report what it did once it has mutated anything.
    ///
    /// # Type Parameters
    ///
    /// * `ReturnType` - The type of the value that the body returns on success.
    ///
    /// # Returns
    ///
    /// The body's result on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::spawn_tracked_body`]'s errors.
    /// * [`Self::handler_body_result`]'s errors.
    pub(super) async fn spawn_body_to_completion<ReturnType: Send + 'static>(
        &self,
        body: impl Future<Output = Result<ReturnType, StorageServerError>> + Send + 'static,
    ) -> Result<ReturnType, StorageServerError> {
        let handler_body_join_guard = self.spawn_tracked_body(body)?;
        self.handler_body_result(handler_body_join_guard.await)
    }

    /// Factory function.
    ///
    /// Creates the service state as [`Self::new`] does, then, for each tree of `recovered_trees`:
    ///
    /// * Inserts the control blocks of the tree's non-terminal jobs into the cache.
    /// * Spawns into the service's task tracker the tree's committer.
    ///
    /// # Returns
    ///
    /// The newly created [`ServiceState`], with the recovered trees, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::recover_job_tree`]'s errors.
    pub(in crate::state) async fn recover(
        params: ServiceStateParams<
            InboundQueueSenderType,
            DbConnectorType,
            TaskInstancePoolConnectorType,
        >,
        recovered_trees: Vec<
            RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        >,
    ) -> Result<Self, StorageServerError> {
        let service_state = Self::new(params);
        for tree in recovered_trees {
            service_state.recover_job_tree(tree).await?;
        }
        Ok(service_state)
    }

    /// Reads a job that is not in the cache from the database, and rejects it if it is not a root.
    ///
    /// # Returns
    ///
    /// The job's state on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::BadRequest`] if the job is a child job.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ExternalJobOrchestration::get_state_and_parent`]'s errors.
    async fn uncached_root_state(&self, job_id: JobId) -> Result<JobState, StorageServerError> {
        let (state, parent_id) = self.inner.db.get_state_and_parent(job_id).await?;
        if parent_id.is_some() {
            return Err(not_a_root_job(job_id));
        }
        Ok(state)
    }

    /// Creates an instance of the task `task_id` of `jcb` and registers it in the task instance
    /// pool, after the job's stage result is read if it is the first instance that needs it.
    ///
    /// # Returns
    ///
    /// The execution context for the created task instance on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::read_stage_result`]'s errors.
    /// * [`SharedJobControlBlock::create_task_instance`]'s errors.
    pub(super) async fn create_instance(
        &self,
        jcb: &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        task_id: TaskId,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<ExecutionContext, StorageServerError> {
        if let Some(stage_result) = jcb.stage_result_of_task(task_id).await {
            stage_result.read_once(self.read_stage_result(jcb)).await?;
        }
        Ok(jcb
            .create_task_instance(task_id, execution_manager_id)
            .await?)
    }

    /// Reads the stage result of `jcb`, a running continuation, from the database. A failed read is
    /// repeated up to [`MAX_STAGE_RESULT_READS`] times in all.
    ///
    /// # Returns
    ///
    /// The payload of a task input with the results of the job's siblings on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if the job has no parent, or a sibling that hasn't
    ///   succeeded.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::get_child_results`]'s errors.
    async fn read_stage_result(
        &self,
        jcb: &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Result<Vec<u8>, StorageServerError> {
        let job_id = jcb.id();
        let parent_id = jcb.parent_id().ok_or_else(|| {
            DbError::CorruptedDbState(format!("the root `{job_id}` reads a stage result"))
        })?;
        // A pause that the service's shutdown ends lets the read go on, as it would without the
        // hook.
        let _ = self
            .inner
            .hooks
            .hit(HookPoint::StageResultBeforeRead, || HookContext::job(job_id))
            .await;
        let mut num_reads = 1;
        let children = loop {
            match self.inner.db.get_child_results(parent_id).await {
                Err(DbError::Sql(error)) if num_reads < MAX_STAGE_RESULT_READS => {
                    tracing::warn!(
                        job_id = job_id.get(),
                        num_reads,
                        error = % error,
                        "Failed to read the stage result. Retrying."
                    );
                    tokio::time::sleep(STAGE_RESULT_READ_RETRY_DELAY * num_reads).await;
                    num_reads += 1;
                }
                result => break result?,
            }
        };
        let results = children
            .into_iter()
            .filter(|child| child.job_id != job_id)
            .map(|child| {
                child.outputs.ok_or_else(|| {
                    DbError::CorruptedDbState(format!(
                        "job `{job_id}` reads the stage result, but its sibling `{}` hasn't \
                         succeeded",
                        child.job_id
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(serialize_stage_result(&results))
    }

    /// Gets the result of `jcb`, a cached job: its outputs, or those of the last job in its chain of
    /// continuations. The rest of the chain is read from the database from the first job on that has
    /// left the cache.
    ///
    /// # Returns
    ///
    /// The result of the job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedJobControlBlock::ensure_succeeded`]'s errors, if the job has a continuation.
    /// * [`SharedJobControlBlock::get_outputs`]'s errors.
    /// * [`ExternalJobOrchestration::get_outputs`]'s errors.
    async fn cached_job_result(
        &self,
        mut jcb: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Result<Vec<TaskOutput>, StorageServerError> {
        while let Some(continuation_id) = jcb.continuation_id() {
            jcb.ensure_succeeded().await?;
            let Some(continuation) = self.inner.job_cache.get(continuation_id).await else {
                return Ok(self.inner.db.get_outputs(continuation_id).await?);
            };
            jcb = continuation;
        }
        Ok(jcb.get_outputs().await?)
    }

    /// Looks a job up for a client job request, which must treat a provisional job as absent:
    ///
    /// * A visible job is answered from the cache, without `db_read`.
    /// * A provisional job is answered as absent, without `db_read`.
    /// * An uncached job is read with `db_read`. Unless the read finds no row, the job is looked up
    ///   in the cache again, since it may have been cached and committed since the first lookup: a
    ///   job visible now is answered from the cache, a job provisional now as absent, and a job
    ///   still not cached with the read's answer.
    ///
    /// # Type Parameters
    ///
    /// * `DbAnswerType` - The type of what `db_read` answers.
    ///
    /// # Returns
    ///
    /// The source to answer the request from on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::JobNotFound`] if the job is provisional.
    ///
    /// ## Forwarded from values
    ///
    /// * `db_read`'s errors, if the job is not cached when it is read and not cached after the
    ///   read.
    async fn look_up_for_client<DbAnswerType>(
        &self,
        job_id: JobId,
        db_read: impl Future<Output = Result<DbAnswerType, StorageServerError>>,
    ) -> Result<
        ClientLookup<DbAnswerType, InboundQueueSenderType, TaskInstancePoolConnectorType>,
        StorageServerError,
    > {
        match self.inner.job_cache.get_visible(job_id).await {
            JobLookup::Visible(jcb) => return Ok(ClientLookup::Cached(jcb)),
            JobLookup::Provisional => return Err(StorageServerError::JobNotFound(job_id)),
            JobLookup::Absent => {}
        }
        let db_answer = db_read.await;
        if matches!(
            db_answer,
            Err(StorageServerError::Db(DbError::JobNotFound(_)))
        ) {
            // yscope-linter: allow(errors-doc-opaque): the read's own answer, documented as
            // `db_read`'s errors
            return db_answer.map(ClientLookup::Uncached);
        }
        match self.inner.job_cache.get_visible(job_id).await {
            JobLookup::Visible(jcb) => Ok(ClientLookup::Cached(jcb)),
            JobLookup::Provisional => Err(StorageServerError::JobNotFound(job_id)),
            // yscope-linter: allow(errors-doc-opaque): the read's own answer, documented as
            // `db_read`'s errors
            JobLookup::Absent => db_answer.map(ClientLookup::Uncached),
        }
    }

    /// Checks `state`, the state of the root job `job_id` that the database fallback of a client
    /// job request read while the job is not cached. A non-terminal state is read once more, since
    /// the job may have terminated and left the cache in between.
    ///
    /// # Returns
    ///
    /// The job's terminal state on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Cache`] if the job's state is not terminal in either read, with
    ///   [`InternalError::JobNotFound`] as its cause: a non-terminal root job must be cached.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::uncached_root_state`]'s errors.
    async fn reread_non_terminal_uncached_root(
        &self,
        job_id: JobId,
        state: JobState,
    ) -> Result<JobState, StorageServerError> {
        if state.is_terminal() {
            return Ok(state);
        }
        let state = self.uncached_root_state(job_id).await?;
        if !state.is_terminal() {
            return Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::JobNotFound(job_id),
            )));
        }
        Ok(state)
    }

    /// # Returns
    ///
    /// Whether the cache-wide resends of ready tasks include provisional jobs, which is the case
    /// only if early publication is enabled.
    fn includes_provisional_jobs_in_resends(&self) -> bool {
        self.inner.committer_env.job_creation.early_publication
    }

    /// Inserts the control blocks of the non-terminal jobs of `tree`, a recovered tree, into the
    /// cache, and spawns into the service's task tracker the tree's committer.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobCache::insert_many`]'s errors, as [`CacheError`].
    async fn recover_job_tree(
        &self,
        tree: RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Result<(), StorageServerError> {
        self.inner
            .job_cache
            .insert_many(tree.jcbs().to_vec())
            .await
            .map_err(CacheError::from)?;
        spawn_recovered_committer(
            &self.inner.task_tracker,
            self.inner.committer_env.clone(),
            tree,
        );
        Ok(())
    }

    /// Validates that the given `session_id` matches the session ID captured at service creation
    /// time.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::StaleSession`] if the session IDs don't match.
    pub(super) fn validate_session(&self, session_id: SessionId) -> Result<(), StorageServerError> {
        if session_id != self.inner.session_id {
            return Err(StorageServerError::StaleSession(self.inner.session_id));
        }
        Ok(())
    }

    /// Fails the task instance `task_instance_id` of the task `task_index` of `jcb`, whose success
    /// report is rejected for `rejection`.
    ///
    /// # Returns
    ///
    /// The current job state after the failure on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedJobControlBlock::fail_task_instance`]'s errors.
    async fn fail_rejected_report(
        jcb: &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        task_instance_id: TaskInstanceId,
        task_index: TaskIndex,
        rejection: &ReportRejection,
    ) -> Result<JobState, StorageServerError> {
        let job_id = jcb.id();
        let task_id = TaskId::Index(task_index);
        tracing::warn!(
            job_id = ? job_id,
            task_id = ? task_id,
            task_instance_id = ? task_instance_id,
            error = % rejection,
            "Task success report rejected. Failing the task instance."
        );
        let state = jcb
            .fail_task_instance(task_instance_id, task_id, rejection.to_string())
            .await?;
        tracing::info!(
            job_id = ? job_id,
            task_id = ? task_id,
            task_instance_id = ? task_instance_id,
            job_state = ? state,
            "Task instance failed for its rejected success report.",
        );
        Ok(state)
    }

    /// Re-enqueues all ready tasks in a background task, which shuts the service down fatally if it
    /// fails, as [`Self::resend_ready_tasks`] does.
    fn spawn_ready_task_resend(&self) {
        tracing::info!(
            "Previous scheduler connection has been invalidated. Resending all ready-tasks in a \
             background task."
        );
        let job_cache = self.inner.job_cache.clone();
        let shutdown_handle = self.inner.shutdown_handle.clone();
        let includes_provisional_jobs = self.includes_provisional_jobs_in_resends();
        tokio::spawn(async move {
            if let Err(e) = job_cache
                .resend_ready_tasks(includes_provisional_jobs)
                .await
            {
                tracing::error!(
                    error = % e,
                    "Failed to resend ready-tasks after a scheduler was replaced. Cancelling the \
                     service."
                );
                shutdown_handle.shut_down_fatally();
            }
        });
    }

    /// Spawns a handler body as a task in the service's task tracker, unless the service is
    /// shutting down.
    ///
    /// # Type Parameters
    ///
    /// * `ReturnType` - The type of the value that the body returns on success.
    ///
    /// # Returns
    ///
    /// The guard of the spawned body's join handle on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Stopping`] if the service is already shutting down, in which case
    ///   the body is not run.
    fn spawn_tracked_body<ReturnType: Send + 'static>(
        &self,
        body: impl Future<Output = Result<ReturnType, StorageServerError>> + Send + 'static,
    ) -> Result<HandlerBodyJoinGuard<ReturnType>, StorageServerError> {
        let shutdown_handle = &self.inner.shutdown_handle;
        // Keeps the tracker non-empty between the shutdown check and the spawn, so that
        // `Runtime::stop`'s `wait()` cannot return in that gap and miss the body.
        let task_tracker_token = self.inner.task_tracker.token();
        if shutdown_handle.is_cancelled() {
            return Err(Self::stopping_error());
        }
        let join_handle = self.inner.task_tracker.spawn(body);
        drop(task_tracker_token);
        Ok(HandlerBodyJoinGuard {
            join_handle: Some(join_handle),
            task_tracker: self.inner.task_tracker.clone(),
            shutdown_handle: shutdown_handle.clone(),
        })
    }

    /// Converts `result`, a joined handler body's result, into the handler's result.
    ///
    /// # Type Parameters
    ///
    /// * `ReturnType` - The type of the value that the body returns on success.
    ///
    /// # Returns
    ///
    /// The body's result on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Stopping`] if the body failed while the service is shutting down
    ///   without a fatal error.
    /// * [`CacheError::Internal`], as [`StorageServerError`], if the body panicked, with
    ///   [`InternalError::HandlerBodyFailed`] as its cause.
    ///
    /// ## Forwarded from values
    ///
    /// * The body's errors, which `result` holds, unless the body failed while the service is
    ///   shutting down without a fatal error.
    fn handler_body_result<ReturnType>(
        &self,
        result: Result<Result<ReturnType, StorageServerError>, JoinError>,
    ) -> Result<ReturnType, StorageServerError> {
        let shutdown_handle = &self.inner.shutdown_handle;
        match result {
            Ok(Err(e)) if shutdown_handle.is_cancelled() && !shutdown_handle.is_fatal() => {
                tracing::warn!(
                    error = % e,
                    "Handler body failed while the service is shutting down."
                );
                Err(Self::stopping_error())
            }
            // yscope-linter: allow(errors-doc-opaque): the body's own result, documented as the
            // body's errors
            Ok(result) => result,
            Err(e) => {
                Err(CacheError::Internal(InternalError::HandlerBodyFailed(e.to_string())).into())
            }
        }
    }

    /// Answers a job submission with `job_id`, the committed job that a submission of the same
    /// token created, in its current state.
    ///
    /// # Returns
    ///
    /// The job, in its state as a client job request reads it, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Stopping`] if the job is cached as provisional: its creation round
    ///   failed after its commit, and the service is shutting down.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ExternalJobOrchestration::get_state`]'s errors, if the job is not cached.
    async fn answer_with_submitted_job(
        &self,
        job_id: JobId,
    ) -> Result<SubmittedJob, StorageServerError> {
        let state = match self.inner.job_cache.get_visible(job_id).await {
            JobLookup::Visible(jcb) => jcb.state().await,
            JobLookup::Provisional => {
                return Err(StorageServerError::Stopping(format!(
                    "the job {job_id} of the submission is still being created"
                )));
            }
            JobLookup::Absent => self.inner.db.get_state(job_id).await?,
        };
        tracing::info!(
            job_id = ? job_id,
            job_state = ? state,
            "Job submission answered with the job of its submission token."
        );
        Ok(SubmittedJob { job_id, state })
    }
    /// # Returns
    ///
    /// The error of a handler that the service's shutdown stopped.
    pub(super) fn stopping_error() -> StorageServerError {
        StorageServerError::Stopping("storage is shutting down".to_owned())
    }

    /// Opens the creation transaction of `insertion`, a submitted root job, unless `insertion` is a
    /// first attempt and early publication is enabled, in which case the creation, one fenced
    /// insert, is deferred to the job's creation round.
    ///
    /// # Returns
    ///
    /// The pending creation, or the job that the opened transaction finds for the submission's
    /// token, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::open_root_creation`]'s errors.
    async fn open_or_defer_root_creation(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<DbConnectorType::PendingRootCreation>, DbError> {
        if insertion.first_attempt && self.inner.committer_env.job_creation.early_publication {
            return Ok(SubmissionLookup::Unsubmitted(
                self.inner.db.defer_root_creation(insertion),
            ));
        }
        self.inner.db.open_root_creation(insertion).await
    }
}

/// Inner data for [`ServiceState`], holding all storage services.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `DbConnectorType` - The type of the DB-layer connector.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
pub(in crate::state) struct ServiceStateInner<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> {
    db: DbConnectorType,
    session_id: SessionId,
    pub(in crate::state) job_cache: JobCache<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    inbound_queue_sender: InboundQueueSenderType,
    inbound_queue_receiver: InboundQueueReceiverHandle,
    task_instance_pool_connector: TaskInstancePoolConnectorType,
    committer_env:
        Arc<CommitterEnv<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>>,
    submission_claims: SubmissionClaims,
    has_previous_scheduler_connection: tokio::sync::Mutex<bool>,
    inbound_slot: InboundSlot,
    pub(in crate::state) shutdown_handle: ShutdownHandle,
    pub(super) task_tracker: TaskTracker,
    pub(super) hooks: TestHooks,
    map_store: Option<Arc<MapStore>>,
}

const MAX_TASKS_PER_BATCH: usize = 8192;

const MAX_TERMINATIONS_PER_BATCH: usize = 4096;

/// How often the stage result is read from the database before its error is returned.
const MAX_STAGE_RESULT_READS: u32 = 5;

/// How long a failed read of the stage result waits before it is repeated, times the number of the
/// reads so far.
const STAGE_RESULT_READ_RETRY_DELAY: Duration = Duration::from_millis(100);

/// # Returns
///
/// The validated submission of a root job on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`StorageServerError::BadRequest`] if a task reads the stage result.
///
/// ## Forwarded from calls
///
/// * [`ValidatedJobSubmission::create`]'s errors, as [`StorageServerError::BadRequest`].
/// * [`JobAggregators::check_child`]'s errors, as [`StorageServerError::BadRequest`], if the task
///   graph doesn't number its aggregators from 0.
fn validate_root_submission(
    compressed_serialized_task_graph: Vec<u8>,
    compressed_serialized_task_graph_input: Vec<u8>,
) -> Result<ValidatedJobSubmission, StorageServerError> {
    let job_submission = ValidatedJobSubmission::create(CompressedJobSubmission {
        compressed_serialized_task_graph,
        compressed_serialized_job_inputs: compressed_serialized_task_graph_input,
    })
    .map_err(|e| StorageServerError::BadRequest(e.to_string()))?;
    let task_graph = job_submission.task_graph();
    if task_graph.reads_stage_result() {
        return Err(StorageServerError::BadRequest(
            TdlError::StageResultOutsideContinuation.to_string(),
        ));
    }
    JobAggregators::default()
        .check_child(
            task_graph.get_first_aggregator_id(),
            task_graph.get_aggregators(),
        )
        .map_err(|e| StorageServerError::BadRequest(e.to_string()))?;
    Ok(job_submission)
}

/// Where a client job request finds the job it answers about (see
/// [`ServiceState::look_up_for_client`]).
///
/// # Type Parameters
///
/// * `DbAnswerType` - The type of the answer that the request reads from the database.
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
enum ClientLookup<
    DbAnswerType,
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    /// The job is cached and visible: the request answers from its control block.
    Cached(SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>),

    /// The job is not cached: the request answers with what it read from the database.
    Uncached(DbAnswerType),
}

/// The [`JoinHandle`] of a handler body spawned by [`ServiceState::spawn_body`], which resolves to
/// the body's result.
///
/// If dropped before the result is read, it spawns a task into the task tracker that waits for the
/// body and shuts the service down fatally on a panic, or on a fatal error unless the service is
/// already shutting down gracefully.
///
/// # Type Parameters
///
/// * `ReturnType` - The type of the value that the body returns on success.
struct HandlerBodyJoinGuard<ReturnType: Send + 'static> {
    join_handle: Option<JoinHandle<Result<ReturnType, StorageServerError>>>,
    task_tracker: TaskTracker,
    shutdown_handle: ShutdownHandle,
}

impl<ReturnType: Send + 'static> Future for HandlerBodyJoinGuard<ReturnType> {
    type Output = Result<Result<ReturnType, StorageServerError>, JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let join_handle = self
            .join_handle
            .as_mut()
            .expect("the handler body's result should not be read twice");
        let output = std::task::ready!(Pin::new(join_handle).poll(cx));
        self.join_handle = None;
        Poll::Ready(output)
    }
}

impl<ReturnType: Send + 'static> Drop for HandlerBodyJoinGuard<ReturnType> {
    fn drop(&mut self) {
        let Some(join_handle) = self.join_handle.take() else {
            return;
        };
        let shutdown_handle = self.shutdown_handle.clone();
        self.task_tracker.spawn(async move {
            match join_handle.await {
                Ok(Err(e)) if e.is_fatal() => {
                    if shutdown_handle.is_cancelled() && !shutdown_handle.is_fatal() {
                        tracing::warn!(
                            error = % e,
                            "Abandoned handler body failed while the service is shutting down."
                        );
                    } else {
                        tracing::error!(
                            error = % e,
                            "Abandoned handler body failed with a fatal error. Cancelling service."
                        );
                        shutdown_handle.shut_down_fatally();
                    }
                }
                Err(e) if e.is_panic() => {
                    tracing::error!(
                        error = % e,
                        "Abandoned handler body panicked. Cancelling service."
                    );
                    shutdown_handle.shut_down_fatally();
                }
                _ => {}
            }
        });
    }
}

/// # Returns
///
/// The [`StorageServerError::BadRequest`] that rejects a job submission whose submission token
/// names a job of another resource group.
fn token_of_another_resource_group() -> StorageServerError {
    StorageServerError::BadRequest(
        "the submission token names a job of another resource group".to_owned(),
    )
}

/// # Returns
///
/// The [`StorageServerError::BadRequest`] that rejects `job_id`, a child job, from an RPC that
/// accepts only root jobs.
fn not_a_root_job(job_id: JobId) -> StorageServerError {
    StorageServerError::BadRequest(format!("job {job_id} is not a root job"))
}
