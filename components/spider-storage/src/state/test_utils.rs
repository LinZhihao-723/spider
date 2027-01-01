use std::collections::HashMap;
use std::collections::VecDeque;
use std::future::poll_fn;
use std::net::IpAddr;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Poll;
use std::time::Duration;

use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use rand::Rng;
use rand::SeedableRng;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::AggregatorOperation;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskGraph as SubmittedTaskGraph;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::io::TaskOutput;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_core::types::scheduler::RegisteredScheduler;
use spider_map_aggregator::result::Outcome;
use spider_utils::shutdown::ShutdownHandle;
use tokio::sync::oneshot;

use crate::aggregator::JobAggregatorState;
use crate::aggregator::StoredContribution;
use crate::cache::CheckedSuccessReport;
use crate::cache::error::InternalError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::task::PreparedChild;
use crate::cache::task::SharedTaskControlBlock;
use crate::cache::task::SharedTerminationTaskControlBlock;
use crate::cache::tree::EventReceivers;
use crate::cache::tree::TreeControlBlock;
use crate::db::ChildResult;
use crate::db::ChildStateCount;
use crate::db::DbError;
use crate::db::DbStorage;
use crate::db::ExecutionManagerLivenessManagement;
use crate::db::ExpectedStates;
use crate::db::ExternalJobOrchestration;
use crate::db::InternalJobOrchestration;
use crate::db::JobIdRange;
use crate::db::JobIdRangeReservation;
use crate::db::RecoverableJobContext;
use crate::db::ResourceGroupManagement;
use crate::db::RootJobInsertion;
use crate::db::SchedulerRegistrationManagement;
use crate::db::SessionManagement;
use crate::db::StartedRootCreation;
use crate::db::SubmissionLookup;
use crate::db::TreeTransition;
use crate::inbound_queue::InboundQueueSender;
use crate::job_submission::ChildJobSubmission;
use crate::job_submission::CompressedJobSubmission;
use crate::job_submission::ValidatedCompressedJobSubmission;
use crate::job_submission::ValidatedJobSubmission;
use crate::job_submission::compress_job_inputs;
use crate::job_submission::compress_task_graph;
use crate::job_submission::create_validated_submission;
use crate::task_instance_pool::TaskInstanceMetadata;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::TestHooks;

/// The maximum row payload that [`MockDbConnector`] reports and accepts in a tree transition: of
/// one job's outputs, in total, and of one child insertion's payload.
pub const MOCK_MAX_ROW_PAYLOAD: u64 = 64 * 1024;

/// The maximum statement payload that [`MockDbConnector`] reports.
pub const MOCK_MAX_STATEMENT_PAYLOAD: u64 = 4 * 1024 * 1024;

/// The first job ID that [`MockDbConnector`] reserves, above the small fixed IDs that tests use.
pub const MOCK_FIRST_JOB_ID: u64 = 1_000_000;

/// How long [`MockDbPause::reached`] waits for the paused call to start.
pub const MOCK_DB_PAUSE_TIMEOUT: Duration = Duration::from_secs(5);

pub type TestJcb = SharedJobControlBlock<MockInboundQueueSender, MockTaskInstancePoolConnector>;

/// A mock inbound queue sender for testing.
#[derive(Clone, Default)]
pub struct MockInboundQueueSender;

#[async_trait::async_trait]
impl InboundQueueSender for MockInboundQueueSender {
    async fn send_task_ready(
        &self,
        _rg_id: ResourceGroupId,
        _job_id: JobId,
        _task_indices: Vec<usize>,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn send_commit_ready(
        &self,
        _rg_id: ResourceGroupId,
        _job_id: JobId,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn send_cleanup_ready(
        &self,
        _rg_id: ResourceGroupId,
        _job_id: JobId,
    ) -> Result<(), InternalError> {
        Ok(())
    }
}

/// A tree transition that [`MockDbConnector`] has prepared.
pub struct MockPreparedTreeTransition {
    transition: TreeTransition,
}

/// A tree transition that [`MockDbConnector`] has bound to the ID of each of its child insertions,
/// in order.
pub struct MockBoundTreeTransition {
    transition: TreeTransition,
    child_ids: Vec<JobId>,
}

/// A tree transition that [`MockDbConnector`] has opened, with the ID of each of its child
/// insertions, in order.
pub struct MockOpenTreeTransition {
    transition: TreeTransition,
    child_ids: Vec<JobId>,
}

/// A submitted root job's creation that [`MockDbConnector`] has opened or deferred.
pub enum MockPendingRootCreation {
    /// The creation transaction is open and has found no job for the submission token.
    Open(MockOpenRootCreation),

    /// The creation of a first attempt, which is inserted once the root's committer runs the
    /// creation round.
    Deferred(RootJobInsertion),
}

/// A submitted root job's creation transaction that [`MockDbConnector`] has opened.
pub struct MockOpenRootCreation {
    insertion: RootJobInsertion,
}

/// The job that [`MockDbConnector`] has created for a submission token, in its resource group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MockSubmission {
    pub job_id: JobId,
    pub resource_group_id: ResourceGroupId,
}

/// A call of [`MockDbConnector`] that a test can pause (see [`MockDbConnector::pause_next`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MockDbCall {
    Register,
    OpenTreeTransition,
    OpenRootCreation,
    InsertFirstAttempt,
    FinishRootCreation,
    GetState,
    GetStateAndParent,
    GetOutputs,
    GetError,
}

/// The test's side of a pause of a [`MockDbConnector`] call.
pub struct MockDbPause {
    reached: oneshot::Receiver<()>,
    release: oneshot::Sender<()>,
}

impl MockDbPause {
    /// Waits until the paused call has started.
    ///
    /// # Panics
    ///
    /// Panics if the call does not start within [`MOCK_DB_PAUSE_TIMEOUT`].
    pub async fn reached(&mut self) {
        tokio::time::timeout(MOCK_DB_PAUSE_TIMEOUT, &mut self.reached)
            .await
            .expect("the paused call should start in time")
            .expect("the paused call should report that it started");
    }

    /// # Returns
    ///
    /// Whether the paused call has started, without waiting for it.
    pub fn is_reached(&mut self) -> bool {
        self.reached.try_recv().is_ok()
    }

    /// Lets the paused call go on.
    pub fn release(self) {
        // The call may have been dropped while paused, in which case there is nothing to release.
        if self.release.send(()).is_err() {
            tracing::debug!("The paused call is gone.");
        }
    }
}

/// The call's side of a pause of a [`MockDbConnector`] call.
pub struct PausedCall {
    /// Reports to the test that the call has started.
    reached: oneshot::Sender<()>,

    /// Releases the call once the test sends to it or drops it.
    release: oneshot::Receiver<()>,
}

/// A mock DB connector for testing that implements [`DbStorage`].
#[derive(Clone)]
pub struct MockDbConnector {
    pub states: Arc<DashMap<JobId, JobState>>,
    pub errors: Arc<DashMap<JobId, String>>,
    pub outputs: Arc<DashMap<JobId, Vec<TaskOutput>>>,
    pub aggregator_states: Arc<DashMap<JobId, JobAggregatorState>>,

    /// The parent of every inserted child job.
    pub parents: Arc<DashMap<JobId, JobId>>,

    /// The continuation of every job that has one.
    pub continuations: Arc<DashMap<JobId, JobId>>,

    /// How often the results of the children of a job were read.
    pub num_child_result_reads: Arc<AtomicUsize>,

    /// The root of every inserted child job's tree.
    pub roots: Arc<DashMap<JobId, JobId>>,

    /// The resource group of every inserted child job.
    pub child_owner_ids: Arc<DashMap<JobId, ResourceGroupId>>,

    /// The job created for every submission token whose creation has committed.
    pub submissions: Arc<DashMap<SubmissionToken, MockSubmission>>,

    /// The first job ID of the next reserved range.
    pub next_job_id: Arc<AtomicU64>,

    /// The errors that the next job ID range reservations return, in order, before they reserve
    /// anything.
    pub injected_reservation_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next opens of a bound tree transition return, in order, before they
    /// check anything.
    pub injected_open_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next writes of an open tree transition return, in order, before they
    /// check or write anything.
    pub injected_write_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next reads of a job's state return, in order, without reading anything.
    pub injected_state_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next reads of a job's state and parent return, in order, before they
    /// read anything.
    pub injected_state_and_parent_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next registrations of a job return, in order, before they insert
    /// anything.
    pub injected_register_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next opens of a submitted root job's creation transaction return, in
    /// order, before they check anything.
    pub injected_root_creation_open_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next inserts of a deferred first attempt return, in order, before they
    /// insert anything.
    pub injected_first_attempt_insert_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The errors that the next finishes of a submitted root job's creation transaction return, in
    /// order, before they insert anything.
    pub injected_root_creation_finish_errors: Arc<Mutex<VecDeque<DbError>>>,

    /// The calls that the test has paused (see [`Self::pause_next`]).
    pub paused_calls: Arc<Mutex<HashMap<MockDbCall, PausedCall>>>,

    /// The number of reads of a job's row: of its state, its state and parent, its outputs or its
    /// error.
    pub num_job_reads: Arc<AtomicUsize>,

    /// The jobs that the next load of the recoverable jobs returns.
    pub recoverable_jobs: Arc<Mutex<Vec<RecoverableJobContext>>>,

    pub resource_groups: Arc<DashMap<ResourceGroupId, ExternalResourceGroupCredentials>>,
    pub resource_group_ids: Arc<DashMap<String, ResourceGroupId>>,
    pub next_resource_group_id: Arc<AtomicUsize>,
    pub execution_managers: Arc<DashMap<ExecutionManagerId, (IpAddr, Option<ResourceGroupId>)>>,
    pub next_execution_manager_id: Arc<AtomicUsize>,
    pub next_scheduler_id: Arc<AtomicUsize>,
    pub session_id: SessionId,
}

impl MockDbConnector {
    /// Makes the next job ID range reservation return `error` before it reserves anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_reservation_error(&self, error: DbError) {
        self.injected_reservation_errors
            .lock()
            .expect("the injected reservation errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next open of a bound tree transition return `error` before it checks anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_open_error(&self, error: DbError) {
        self.injected_open_errors
            .lock()
            .expect("the injected open errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next write of an open tree transition return `error` before it checks or writes
    /// anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_write_error(&self, error: DbError) {
        self.injected_write_errors
            .lock()
            .expect("the injected write errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next registration of a job return `error` before it inserts anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_register_error(&self, error: DbError) {
        self.injected_register_errors
            .lock()
            .expect("the injected register errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next open of a submitted root job's creation transaction return `error` before it
    /// checks anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_root_creation_open_error(&self, error: DbError) {
        self.injected_root_creation_open_errors
            .lock()
            .expect("the injected root creation open errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next insert of a deferred first attempt return `error` before it inserts anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_first_attempt_insert_error(&self, error: DbError) {
        self.injected_first_attempt_insert_errors
            .lock()
            .expect("the injected first attempt insert errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Makes the next finish of a submitted root job's creation transaction return `error` before
    /// it inserts anything.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the injected errors is poisoned.
    pub fn inject_root_creation_finish_error(&self, error: DbError) {
        self.injected_root_creation_finish_errors
            .lock()
            .expect("the injected root creation finish errors' mutex should not be poisoned")
            .push_back(error);
    }

    /// Pauses the next `call` when it starts, before it reads or writes anything, until the test
    /// releases it.
    ///
    /// # Returns
    ///
    /// The test's side of the pause.
    ///
    /// # Panics
    ///
    /// Panics if:
    ///
    /// * The mutex of the paused calls is poisoned.
    /// * The next `call` is paused already.
    pub fn pause_next(&self, call: MockDbCall) -> MockDbPause {
        let (reached_sender, reached) = oneshot::channel();
        let (release, release_receiver) = oneshot::channel();
        let previous = self
            .paused_calls
            .lock()
            .expect("the paused calls' mutex should not be poisoned")
            .insert(
                call,
                PausedCall {
                    reached: reached_sender,
                    release: release_receiver,
                },
            );
        assert!(
            previous.is_none(),
            "the next {call:?} should be paused once"
        );
        MockDbPause { reached, release }
    }

    /// Waits until the test releases `call`, if the test has paused it.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the paused calls is poisoned.
    async fn wait_if_paused(&self, call: MockDbCall) {
        let pause = self
            .paused_calls
            .lock()
            .expect("the paused calls' mutex should not be poisoned")
            .remove(&call);
        let Some(PausedCall { reached, release }) = pause else {
            return;
        };
        // The test may have dropped its side of the pause, which lets the call go on.
        if reached.send(()).is_err() || release.await.is_err() {
            tracing::debug!(call = ? call, "The paused call's test is gone.");
        }
    }

    /// Opens a submitted root job's creation transaction, after the test releases it if it is
    /// paused as [`MockDbCall::OpenRootCreation`].
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * The next error injected by [`Self::inject_root_creation_open_error`].
    async fn open_root_creation_transaction(&self) -> Result<(), DbError> {
        self.wait_if_paused(MockDbCall::OpenRootCreation).await;
        let injected_error = self
            .injected_root_creation_open_errors
            .lock()
            .expect("the injected root creation open errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            // yscope-linter: allow(errors-doc-opaque): the injected error, which `# Errors` lists
            return Err(error);
        }
        Ok(())
    }

    /// Inserts the root job of `insertion` in [`JobState::Running`] with its submission token. A
    /// token of an earlier job keeps naming that job.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::insert_job`]'s errors.
    fn insert_root_job(&self, insertion: &RootJobInsertion) -> Result<(), DbError> {
        let &RootJobInsertion {
            job_id,
            resource_group_id,
            submission_token,
            ..
        } = insertion;
        self.insert_job(job_id, JobState::Running)?;
        self.submissions
            .entry(submission_token)
            .or_insert(MockSubmission {
                job_id,
                resource_group_id,
            });
        Ok(())
    }

    /// Counts a read of a job's row, after the test releases it if it is paused as `call`.
    async fn start_job_read(&self, call: MockDbCall) {
        self.wait_if_paused(call).await;
        self.num_job_reads.fetch_add(1, Ordering::Relaxed);
    }

    /// Inserts a job row as `job_id` in `state`.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if a job with the ID `job_id` exists already.
    fn insert_job(&self, job_id: JobId, state: JobState) -> Result<(), DbError> {
        match self.states.entry(job_id) {
            Entry::Occupied(_) => Err(DbError::CorruptedDbState(format!(
                "job `{job_id}` was handed out twice"
            ))),
            Entry::Vacant(entry) => {
                entry.insert(state);
                Ok(())
            }
        }
    }
}

#[async_trait::async_trait]
impl ExternalJobOrchestration for MockDbConnector {
    async fn register(
        &self,
        job_id: JobId,
        _resource_group_id: ResourceGroupId,
        _compressed_job_submission: &ValidatedCompressedJobSubmission,
    ) -> Result<(), DbError> {
        self.wait_if_paused(MockDbCall::Register).await;
        let injected_error = self
            .injected_register_errors
            .lock()
            .expect("the injected register errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        self.insert_job(job_id, JobState::Ready)
    }

    async fn get_state(&self, job_id: JobId) -> Result<JobState, DbError> {
        self.start_job_read(MockDbCall::GetState).await;
        let injected_error = self
            .injected_state_errors
            .lock()
            .expect("the injected state errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        self.states
            .get(&job_id)
            .map(|v| *v)
            .ok_or(DbError::JobNotFound(job_id))
    }

    async fn get_state_and_parent(
        &self,
        job_id: JobId,
    ) -> Result<(JobState, Option<JobId>), DbError> {
        self.start_job_read(MockDbCall::GetStateAndParent).await;
        let injected_error = self
            .injected_state_and_parent_errors
            .lock()
            .expect("the injected state and parent errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        let state = self
            .states
            .get(&job_id)
            .map(|v| *v)
            .ok_or(DbError::JobNotFound(job_id))?;
        Ok((state, self.parents.get(&job_id).map(|parent_id| *parent_id)))
    }

    async fn get_outputs(&self, job_id: JobId) -> Result<Vec<TaskOutput>, DbError> {
        self.start_job_read(MockDbCall::GetOutputs).await;
        let mut result_job_id = job_id;
        while let Some(continuation_id) = self.continuations.get(&result_job_id) {
            result_job_id = *continuation_id;
        }
        self.outputs
            .get(&result_job_id)
            .map(|v| v.clone())
            .ok_or(DbError::JobNotFound(job_id))
    }

    async fn get_aggregator_state(
        &self,
        job_id: JobId,
    ) -> Result<Option<JobAggregatorState>, DbError> {
        let state = self.get_state(job_id).await?;
        if state != JobState::Succeeded {
            return Err(DbError::UnexpectedJobState {
                current: state,
                expected: ExpectedStates(vec![JobState::Succeeded]),
            });
        }
        Ok(self
            .aggregator_states
            .get(&job_id)
            .map(|state| state.clone()))
    }

    async fn get_aggregator_map(
        &self,
        job_id: JobId,
        position: u16,
        _result: MapResult,
        _query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, DbError> {
        Err(DbError::AggregatorMapNotFinal { job_id, position })
    }

    async fn get_child_ids(&self, job_id: JobId) -> Result<Vec<JobId>, DbError> {
        self.get_state(job_id).await?;
        let mut child_ids: Vec<JobId> = self
            .parents
            .iter()
            .filter(|entry| *entry.value() == job_id)
            .map(|entry| *entry.key())
            .collect();
        child_ids.sort_unstable_by_key(JobId::get);
        Ok(child_ids)
    }

    async fn get_error(&self, job_id: JobId) -> Result<String, DbError> {
        self.start_job_read(MockDbCall::GetError).await;
        self.errors
            .get(&job_id)
            .map(|v| v.clone())
            .ok_or(DbError::JobNotFound(job_id))
    }
}

#[async_trait::async_trait]
impl JobIdRangeReservation for MockDbConnector {
    async fn reserve_job_id_range(
        &self,
        num_ids: NonZeroU64,
        _lock_wait_timeout: Duration,
    ) -> Result<JobIdRange, DbError> {
        let injected_error = self
            .injected_reservation_errors
            .lock()
            .expect("the injected reservation errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        let first = self.next_job_id.fetch_add(num_ids.get(), Ordering::Relaxed);
        JobIdRange::new(JobId::from(first), num_ids)
    }
}

#[async_trait::async_trait]
impl InternalJobOrchestration for MockDbConnector {
    type BoundTreeTransition = MockBoundTreeTransition;
    type OpenRootCreation = MockOpenRootCreation;
    type OpenTreeTransition = MockOpenTreeTransition;
    type PendingRootCreation = MockPendingRootCreation;
    type PreparedTreeTransition = MockPreparedTreeTransition;

    fn prepare_tree_transition(
        &self,
        transition: TreeTransition,
    ) -> Result<MockPreparedTreeTransition, DbError> {
        for update in &transition.updates {
            let size: u64 = update
                .outputs
                .iter()
                .flatten()
                .map(|output| output.len() as u64)
                .sum();
            if size > MOCK_MAX_ROW_PAYLOAD {
                return Err(DbError::OutputsTooLarge {
                    job_id: update.job_id,
                    size,
                    limit: MOCK_MAX_ROW_PAYLOAD,
                });
            }
        }
        if let Some(insertion) = transition
            .child_insertions
            .iter()
            .find(|insertion| insertion.payload_size() > MOCK_MAX_ROW_PAYLOAD)
        {
            return Err(DbError::ChildTooLarge {
                parent_id: insertion.parent_id,
                size: insertion.payload_size(),
                limit: MOCK_MAX_ROW_PAYLOAD,
            });
        }
        Ok(MockPreparedTreeTransition { transition })
    }

    fn bind_tree_transition(
        &self,
        prepared: MockPreparedTreeTransition,
        child_ids: &[JobId],
    ) -> Result<MockBoundTreeTransition, DbError> {
        let num_children = prepared.transition.child_insertions.len();
        if child_ids.len() != num_children {
            return Err(DbError::ChildIdCountMismatch {
                num_child_ids: child_ids.len(),
                num_children,
            });
        }
        Ok(MockBoundTreeTransition {
            transition: prepared.transition,
            child_ids: child_ids.to_vec(),
        })
    }

    async fn open_tree_transition(
        &self,
        bound: MockBoundTreeTransition,
    ) -> Result<MockOpenTreeTransition, DbError> {
        self.wait_if_paused(MockDbCall::OpenTreeTransition).await;
        let injected_error = self
            .injected_open_errors
            .lock()
            .expect("the injected open errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        Ok(MockOpenTreeTransition {
            transition: bound.transition,
            child_ids: bound.child_ids,
        })
    }

    async fn write_tree_transition(&self, open: MockOpenTreeTransition) -> Result<(), DbError> {
        let injected_error = self
            .injected_write_errors
            .lock()
            .expect("the injected write errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        let MockOpenTreeTransition {
            transition,
            child_ids,
        } = open;
        for update in &transition.updates {
            let current = self.states.get(&update.job_id).map(|state| *state);
            if current != Some(update.from) {
                return Err(DbError::CorruptedDbState(format!(
                    "expected job {:?} in state {}, found {current:?}",
                    update.job_id, update.from
                )));
            }
        }
        for update in transition.updates {
            self.states.insert(update.job_id, update.to);
            if let Some(outputs) = update.outputs {
                self.outputs.insert(update.job_id, outputs);
            }
            if let Some(error_message) = update.error_message {
                self.errors.insert(update.job_id, error_message);
            }
            if let Some(aggregator_state) = update.aggregator_state {
                self.aggregator_states
                    .insert(update.job_id, aggregator_state);
            }
        }
        for (insertion, id) in transition.child_insertions.iter().zip(child_ids) {
            self.insert_job(id, insertion.state)?;
            self.parents.insert(id, insertion.parent_id);
            if insertion.is_continuation {
                self.continuations.insert(insertion.parent_id, id);
            }
            self.roots.insert(id, insertion.root_id);
            self.child_owner_ids.insert(id, insertion.resource_group_id);
        }
        Ok(())
    }

    async fn open_root_creation(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<MockPendingRootCreation>, DbError> {
        self.open_root_creation_transaction().await?;
        let submission = if insertion.first_attempt {
            None
        } else {
            self.submissions
                .get(&insertion.submission_token)
                .map(|submission| *submission)
        };
        Ok(match submission {
            Some(MockSubmission {
                job_id,
                resource_group_id,
            }) => SubmissionLookup::Submitted {
                job_id,
                resource_group_id,
            },
            None => {
                SubmissionLookup::Unsubmitted(MockPendingRootCreation::Open(MockOpenRootCreation {
                    insertion,
                }))
            }
        })
    }

    fn defer_root_creation(&self, insertion: RootJobInsertion) -> MockPendingRootCreation {
        MockPendingRootCreation::Deferred(insertion)
    }

    async fn start_root_creation(
        &self,
        pending: MockPendingRootCreation,
    ) -> Result<StartedRootCreation<MockOpenRootCreation>, DbError> {
        let insertion = match pending {
            MockPendingRootCreation::Open(open) => return Ok(StartedRootCreation::Open(open)),
            MockPendingRootCreation::Deferred(insertion) => insertion,
        };
        self.wait_if_paused(MockDbCall::InsertFirstAttempt).await;
        let injected_error = self
            .injected_first_attempt_insert_errors
            .lock()
            .expect("the injected first attempt insert errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        self.insert_root_job(&insertion)?;
        Ok(StartedRootCreation::Committed)
    }

    async fn finish_root_creation(&self, open: MockOpenRootCreation) -> Result<(), DbError> {
        self.wait_if_paused(MockDbCall::FinishRootCreation).await;
        let injected_error = self
            .injected_root_creation_finish_errors
            .lock()
            .expect("the injected root creation finish errors' mutex should not be poisoned")
            .pop_front();
        if let Some(error) = injected_error {
            return Err(error);
        }
        self.insert_root_job(&open.insertion)
    }

    async fn compute_map_outcome(
        &self,
        _job_id: JobId,
        _position: u16,
        result: MapResult,
    ) -> Result<Outcome, DbError> {
        Ok(match result {
            MapResult::KeyCount => Outcome::KeyCount(0),
            _ => Outcome::Top(Vec::new()),
        })
    }

    fn max_statement_payload(&self) -> u64 {
        MOCK_MAX_STATEMENT_PAYLOAD
    }

    fn max_row_payload(&self) -> u64 {
        MOCK_MAX_ROW_PAYLOAD
    }

    async fn ensure_resource_group_exists(
        &self,
        resource_group_id: ResourceGroupId,
    ) -> Result<(), DbError> {
        if self.resource_groups.contains_key(&resource_group_id) {
            Ok(())
        } else {
            Err(DbError::ResourceGroupNotFound(resource_group_id))
        }
    }

    async fn delete_expired_terminated_jobs(
        &self,
        _expire_after_sec: u64,
    ) -> Result<Vec<JobId>, DbError> {
        Ok(Vec::new())
    }

    async fn get_recoverable_jobs(&self) -> Result<Vec<RecoverableJobContext>, DbError> {
        Ok(std::mem::take(&mut *self.recoverable_jobs.lock().expect(
            "the recoverable jobs' mutex should not be poisoned",
        )))
    }

    async fn count_children_by_state(
        &self,
        parent_ids: &[JobId],
    ) -> Result<HashMap<JobId, Vec<ChildStateCount>>, DbError> {
        let mut child_state_counts: HashMap<JobId, Vec<ChildStateCount>> = HashMap::new();
        for entry in self.parents.iter() {
            let (child_id, parent_id) = (*entry.key(), *entry.value());
            if !parent_ids.contains(&parent_id) {
                continue;
            }
            let state = *self
                .states
                .get(&child_id)
                .expect("every inserted child job should have a state");
            let counts = child_state_counts.entry(parent_id).or_default();
            match counts.iter_mut().find(|count| count.state == state) {
                Some(count) => count.num_children += 1,
                None => counts.push(ChildStateCount {
                    state,
                    num_children: 1,
                }),
            }
        }
        Ok(child_state_counts)
    }

    async fn get_succeeded_descendant_contributions(
        &self,
        ancestor_ids: &[JobId],
    ) -> Result<Vec<StoredContribution>, DbError> {
        let mut contributions = Vec::new();
        let mut parent_ids = ancestor_ids.to_vec();
        while let Some(parent_id) = parent_ids.pop() {
            for child_id in self.get_child_ids(parent_id).await? {
                if self.get_state(child_id).await? != JobState::Succeeded {
                    continue;
                }
                let state = self.aggregator_states.get(&child_id).ok_or_else(|| {
                    DbError::CorruptedDbState(format!(
                        "job `{child_id}` has succeeded without an aggregator state"
                    ))
                })?;
                contributions.extend_from_slice(&state.contributions);
                drop(state);
                parent_ids.push(child_id);
            }
        }
        Ok(contributions)
    }

    async fn get_child_results(&self, parent_id: JobId) -> Result<Vec<ChildResult>, DbError> {
        self.num_child_result_reads.fetch_add(1, Ordering::Relaxed);
        let mut results = Vec::new();
        let mut child_ids = self.get_child_ids(parent_id).await?;
        child_ids.sort_unstable_by_key(JobId::get);
        for job_id in child_ids {
            let outputs = if self.get_state(job_id).await? == JobState::Succeeded {
                Some(self.get_outputs(job_id).await?)
            } else {
                None
            };
            results.push(ChildResult { job_id, outputs });
        }
        Ok(results)
    }
}

#[async_trait::async_trait]
impl ResourceGroupManagement for MockDbConnector {
    async fn add(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError> {
        let counter = self.next_resource_group_id.fetch_add(1, Ordering::Relaxed);
        let id = ResourceGroupId::from(counter as u64);
        let external_resource_group_id = credentials.get_external_resource_group_id().to_owned();
        self.resource_groups.insert(id, credentials);
        self.resource_group_ids
            .insert(external_resource_group_id, id);
        Ok(id)
    }

    async fn add_or_verify(
        &self,
        credentials: ExternalResourceGroupCredentials,
    ) -> Result<ResourceGroupId, DbError> {
        match self
            .resource_group_ids
            .entry(credentials.get_external_resource_group_id().to_owned())
        {
            Entry::Occupied(entry) => {
                let id = *entry.get();
                let stored = self
                    .resource_groups
                    .get(&id)
                    .expect("indexed resource group must exist in the mock");
                let matches = stored.get_password() == credentials.get_password();
                drop(stored);
                if !matches {
                    return Err(DbError::InvalidPassword(id));
                }
                Ok(id)
            }
            Entry::Vacant(entry) => {
                let counter = self.next_resource_group_id.fetch_add(1, Ordering::Relaxed);
                let id = ResourceGroupId::from(counter as u64);
                self.resource_groups.insert(id, credentials);
                entry.insert(id);
                Ok(id)
            }
        }
    }

    async fn verify(
        &self,
        resource_group_id: ResourceGroupId,
        password: &[u8],
    ) -> Result<(), DbError> {
        let stored = self
            .resource_groups
            .get(&resource_group_id)
            .ok_or(DbError::ResourceGroupNotFound(resource_group_id))?;
        let matches = stored.get_password() == password;
        drop(stored);
        if !matches {
            return Err(DbError::InvalidPassword(resource_group_id));
        }
        Ok(())
    }

    async fn delete(&self, resource_group_id: ResourceGroupId) -> Result<(), DbError> {
        self.resource_groups
            .remove(&resource_group_id)
            .ok_or(DbError::ResourceGroupNotFound(resource_group_id))?;
        self.resource_group_ids
            .retain(|_, stored_resource_group_id| *stored_resource_group_id != resource_group_id);
        Ok(())
    }
}

#[async_trait::async_trait]
impl ExecutionManagerLivenessManagement for MockDbConnector {
    async fn register_execution_manager(
        &self,
        ip_address: IpAddr,
        resource_group_credentials: Option<ExternalResourceGroupCredentials>,
    ) -> Result<(ExecutionManagerId, Option<ResourceGroupId>), DbError> {
        let resource_group_id = match resource_group_credentials {
            Some(credentials) => {
                let resource_group_id = self
                    .resource_group_ids
                    .get(credentials.get_external_resource_group_id())
                    .map(|entry| *entry.value())
                    .ok_or_else(|| {
                        DbError::ExternalResourceGroupNotFound(
                            credentials.get_external_resource_group_id().to_owned(),
                        )
                    })?;
                ResourceGroupManagement::verify(
                    self,
                    resource_group_id,
                    credentials.get_password(),
                )
                .await?;
                Some(resource_group_id)
            }
            None => None,
        };
        let counter = self
            .next_execution_manager_id
            .fetch_add(1, Ordering::Relaxed);
        let id = ExecutionManagerId::from(counter as u64);
        self.execution_managers
            .insert(id, (ip_address, resource_group_id));
        Ok((id, resource_group_id))
    }

    async fn update_execution_manager_heartbeat(
        &self,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<(), DbError> {
        if self.execution_managers.contains_key(&execution_manager_id) {
            Ok(())
        } else {
            Err(DbError::IllegalExecutionManagerId(execution_manager_id))
        }
    }

    async fn is_execution_manager_alive(
        &self,
        execution_manager_id: ExecutionManagerId,
    ) -> Result<bool, DbError> {
        Ok(self.execution_managers.contains_key(&execution_manager_id))
    }

    async fn get_dead_execution_managers(
        &self,
        _stale_after_sec: u64,
    ) -> Result<Vec<ExecutionManagerId>, DbError> {
        Ok(Vec::new())
    }
}

#[async_trait::async_trait]
impl SchedulerRegistrationManagement for MockDbConnector {
    async fn register_scheduler(&self, _host: &str, _port: u16) -> Result<SchedulerId, DbError> {
        let counter = self.next_scheduler_id.fetch_add(1, Ordering::Relaxed);
        Ok(SchedulerId::from(counter as u64))
    }

    async fn get_schedulers(&self) -> Result<Vec<RegisteredScheduler>, DbError> {
        unreachable!("not implemented for mock connector")
    }

    async fn is_scheduler_registered(&self, _scheduler_id: SchedulerId) -> Result<bool, DbError> {
        unreachable!("not implemented for mock connector")
    }
}

impl SessionManagement for MockDbConnector {
    fn session_id(&self) -> SessionId {
        self.session_id
    }
}

impl DbStorage for MockDbConnector {}

impl Default for MockDbConnector {
    fn default() -> Self {
        Self {
            states: Arc::new(DashMap::new()),
            errors: Arc::new(DashMap::new()),
            outputs: Arc::new(DashMap::new()),
            aggregator_states: Arc::new(DashMap::new()),
            parents: Arc::new(DashMap::new()),
            continuations: Arc::new(DashMap::new()),
            num_child_result_reads: Arc::default(),
            roots: Arc::new(DashMap::new()),
            child_owner_ids: Arc::new(DashMap::new()),
            submissions: Arc::new(DashMap::new()),
            next_job_id: Arc::new(AtomicU64::new(MOCK_FIRST_JOB_ID)),
            injected_reservation_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_open_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_write_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_state_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_state_and_parent_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_register_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_root_creation_open_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_first_attempt_insert_errors: Arc::new(Mutex::new(VecDeque::new())),
            injected_root_creation_finish_errors: Arc::new(Mutex::new(VecDeque::new())),
            paused_calls: Arc::new(Mutex::new(HashMap::new())),
            num_job_reads: Arc::new(AtomicUsize::new(0)),
            recoverable_jobs: Arc::new(Mutex::new(Vec::new())),
            resource_groups: Arc::new(DashMap::new()),
            resource_group_ids: Arc::new(DashMap::new()),
            next_resource_group_id: Arc::new(AtomicUsize::new(1)),
            execution_managers: Arc::new(DashMap::new()),
            next_execution_manager_id: Arc::new(AtomicUsize::new(1)),
            next_scheduler_id: Arc::new(AtomicUsize::new(1)),
            session_id: 0,
        }
    }
}

/// A mock task instance pool connector for testing.
#[derive(Clone, Default)]
pub struct MockTaskInstancePoolConnector;

#[async_trait::async_trait]
impl TaskInstancePoolConnector for MockTaskInstancePoolConnector {
    fn get_next_available_task_instance_id(&self) -> TaskInstanceId {
        1
    }

    async fn register_task_instance(
        &self,
        _tcb: SharedTaskControlBlock,
        _registration: TaskInstanceMetadata,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn register_termination_task_instance(
        &self,
        _termination_tcb: SharedTerminationTaskControlBlock,
        _registration: TaskInstanceMetadata,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn release_task_instance(
        &self,
        _task_instance_id: TaskInstanceId,
    ) -> Result<(), InternalError> {
        Ok(())
    }
}

pub fn create_test_task_graph() -> SubmittedTaskGraph {
    create_test_task_graph_with_termination_tasks(None, None)
}

pub fn create_test_task_graph_with_termination_tasks(
    commit_task: Option<TerminationTaskDescriptor>,
    cleanup_task: Option<TerminationTaskDescriptor>,
) -> SubmittedTaskGraph {
    let mut task_graph = SubmittedTaskGraph::new(commit_task, cleanup_task)
        .expect("task graph creation should succeed");
    task_graph
        .insert_task(create_test_task_descriptor(ExecutionPolicy::default()))
        .expect("task insertion should succeed");
    task_graph
}

/// # Returns
///
/// A task graph of one task that defines `aggregators`, whose only input is byte-typed and whose
/// outputs are the contributions to those `aggregators` that don't add up maps.
///
/// # Panics
///
/// Panics if the graph fails to build.
pub fn create_test_task_graph_with_aggregators(
    aggregators: &[AggregatorDescriptor],
) -> SubmittedTaskGraph {
    create_test_child_task_graph(0, aggregators)
}

/// # Returns
///
/// A task graph like [`create_test_task_graph_with_aggregators`]'s, for a job whose ancestors
/// define `num_ancestor_aggregators` aggregators, to which its task contributes too.
///
/// # Panics
///
/// Panics if the graph fails to build.
pub fn create_test_child_task_graph(
    num_ancestor_aggregators: u32,
    aggregators: &[AggregatorDescriptor],
) -> SubmittedTaskGraph {
    let first_aggregator_id = AggregatorId::new(num_ancestor_aggregators);
    let mut task_graph = SubmittedTaskGraph::new_child(first_aggregator_id, None, None)
        .expect("task graph creation should succeed");
    let own_ids = aggregators.iter().filter_map(|descriptor| {
        let aggregator = task_graph
            .insert_aggregator(*descriptor)
            .expect("aggregator insertion should succeed");
        let is_map = matches!(descriptor.operation, AggregatorOperation::MapSum { .. });
        (!is_map).then_some(aggregator)
    });
    let outputs = (0..num_ancestor_aggregators)
        .map(AggregatorId::new)
        .chain(own_ids)
        .map(DataTypeDescriptor::Aggregator)
        .collect();
    task_graph
        .insert_task(TaskDescriptor {
            outputs,
            ..create_test_task_descriptor(ExecutionPolicy::default())
        })
        .expect("task insertion should succeed");
    task_graph
}

/// # Returns
///
/// A task graph of `num_tasks` independent tasks, each like [`create_test_task_graph`]'s only task.
pub fn create_test_task_graph_with_independent_tasks(num_tasks: usize) -> SubmittedTaskGraph {
    create_test_task_graph_with_execution_policy(num_tasks, &ExecutionPolicy::default())
}

/// # Returns
///
/// A task graph input whose only positional input is the msgpack serialization of a 4-byte zero
/// array.
pub fn create_test_task_graph_input() -> TaskGraphInput {
    create_test_task_graph_input_with_num_inputs(1)
}

/// # Returns
///
/// A task graph input of `num_inputs` positional inputs, each the msgpack serialization of a 4-byte
/// zero array.
///
/// # Panics
///
/// Panics if the input serialization fails.
pub fn create_test_task_graph_input_with_num_inputs(num_inputs: usize) -> TaskGraphInput {
    let mut builder = TaskGraphInputBuilder::new();
    for _ in 0..num_inputs {
        builder
            .append_task_input(&[0u8; 4])
            .expect("task input appending should succeed");
    }
    builder.build()
}

/// # Returns
///
/// A success report with `task_outputs` and `children`, with no limit on the size of a child.
///
/// # Panics
///
/// Panics if the report is over a limit of one report.
pub fn create_test_checked_success_report(
    task_outputs: Vec<TaskOutput>,
    children: Vec<ChildJobSubmission>,
) -> CheckedSuccessReport {
    CheckedSuccessReport::create(task_outputs, children, Vec::new(), Vec::new(), u64::MAX)
        .expect("the report should be within the limits of one report")
}

/// # Returns
///
/// The submission of a child job with [`create_test_task_graph`]'s task graph, whose only
/// positional input is the msgpack serialization of a 4-byte array of `input_byte`.
///
/// # Panics
///
/// Panics if the input serialization or the compression fails.
pub fn create_test_child_submission(input_byte: u8) -> ChildJobSubmission {
    let mut builder = TaskGraphInputBuilder::new();
    builder
        .append_task_input(&[input_byte; 4])
        .expect("task input appending should succeed");
    CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(&create_test_task_graph()),
        compressed_serialized_job_inputs: compress_job_inputs(&builder.build()),
    }
    .into()
}

/// # Returns
///
/// The submission of a child job with [`create_test_task_graph_with_independent_tasks`]'s task
/// graph of `num_tasks` tasks and [`create_test_task_graph_input_with_num_inputs`]'s inputs.
///
/// # Panics
///
/// Panics if the compression fails.
pub fn create_test_child_submission_with_independent_tasks(
    num_tasks: usize,
) -> ChildJobSubmission {
    CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(
            &create_test_task_graph_with_independent_tasks(num_tasks),
        ),
        compressed_serialized_job_inputs: compress_job_inputs(
            &create_test_task_graph_input_with_num_inputs(num_tasks),
        ),
    }
    .into()
}

/// # Returns
///
/// The prepared child of [`create_test_child_submission`]'s submission for `input_byte`.
pub async fn create_test_prepared_child(input_byte: u8) -> PreparedChild {
    create_test_prepared_child_from_submission(create_test_child_submission(input_byte)).await
}

/// # Returns
///
/// The prepared child of `submission`.
///
/// # Panics
///
/// Panics if the submission is invalid, or if the child preparation fails.
pub async fn create_test_prepared_child_from_submission(
    submission: impl Into<ChildJobSubmission>,
) -> PreparedChild {
    let ChildJobSubmission {
        job,
        is_continuation,
    } = submission.into();
    PreparedChild::create(
        ValidatedJobSubmission::create(job).expect("the child's submission should be valid"),
        is_continuation,
    )
    .await
    .expect("child preparation should succeed")
}

/// # Returns
///
/// A prepared child with [`create_test_task_graph`]'s task graph whose only positional input is
/// `input_size` pseudo-random bytes, so that its payload exceeds `input_size`.
///
/// # Panics
///
/// Panics if:
///
/// * `input_size` does not fit in `usize`.
/// * The input serialization fails.
/// * The child's payload does not exceed `input_size`.
pub async fn create_test_incompressible_prepared_child(input_size: u64) -> PreparedChild {
    let mut input = vec![0u8; usize::try_from(input_size).expect("the size should fit in `usize`")];
    rand::rngs::StdRng::seed_from_u64(0).fill(input.as_mut_slice());
    let mut builder = TaskGraphInputBuilder::new();
    builder
        .append_task_input(&input)
        .expect("task input appending should succeed");
    let child = create_test_prepared_child_from_submission(CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(&create_test_task_graph()),
        compressed_serialized_job_inputs: compress_job_inputs(&builder.build()),
    })
    .await;
    assert!(
        child.submission().size() > input_size,
        "the child's payload should not compress below its input size"
    );
    child
}

/// # Returns
///
/// The prepared children of [`create_test_prepared_child`] for the input bytes from `0` to
/// `num_children - 1`, in order.
pub async fn create_test_prepared_children(num_children: u8) -> Vec<PreparedChild> {
    let mut children = Vec::with_capacity(usize::from(num_children));
    for input_byte in 0..num_children {
        children.push(create_test_prepared_child(input_byte).await);
    }
    children
}

/// # Returns
///
/// The submissions of [`create_test_child_submission`] for the input bytes from `0` to
/// `num_children - 1`, in order.
pub fn create_test_child_submissions(num_children: u8) -> Vec<ChildJobSubmission> {
    (0..num_children)
        .map(create_test_child_submission)
        .collect()
}

pub async fn create_test_jcb(job_id: JobId) -> (TestJcb, EventReceivers) {
    create_test_jcb_with_independent_tasks(job_id, 1).await
}

/// # Returns
///
/// A tuple containing:
///
/// * A JCB of `job_id` whose task graph is [`create_test_task_graph_with_independent_tasks`]'s
///   graph of `num_tasks` tasks.
/// * The receivers of its tree's events.
pub async fn create_test_jcb_with_independent_tasks(
    job_id: JobId,
    num_tasks: usize,
) -> (TestJcb, EventReceivers) {
    create_test_jcb_with_execution_policy(job_id, num_tasks, &ExecutionPolicy::default()).await
}

/// # Returns
///
/// A tuple containing:
///
/// * A JCB of `job_id` whose task graph is [`create_test_task_graph_with_execution_policy`]'s graph
///   of `num_tasks` tasks with `execution_policy`.
/// * The receivers of its tree's events.
///
/// # Panics
///
/// Panics if the JCB creation fails.
pub async fn create_test_jcb_with_execution_policy(
    job_id: JobId,
    num_tasks: usize,
    execution_policy: &ExecutionPolicy,
) -> (TestJcb, EventReceivers) {
    let job_submission = create_validated_submission(
        create_test_task_graph_with_execution_policy(num_tasks, execution_policy),
        create_test_task_graph_input_with_num_inputs(num_tasks),
    );
    let (tree, receivers) = TreeControlBlock::new(ShutdownHandle::new());

    let (jcb, _) = SharedJobControlBlock::create(
        job_id,
        ResourceGroupId::random(),
        job_submission,
        MockInboundQueueSender,
        MockTaskInstancePoolConnector,
        TestHooks::default(),
        tree,
    )
    .await
    .expect("JCB creation should succeed");
    (jcb, receivers)
}

/// Polls `future` once.
///
/// # Returns
///
/// Whether `future` is pending.
pub async fn is_pending(mut future: Pin<&mut impl Future>) -> bool {
    poll_fn(|context| Poll::Ready(future.as_mut().poll(context).is_pending())).await
}

/// # Returns
///
/// A task graph of `num_tasks` independent tasks, each like [`create_test_task_graph`]'s only task
/// but with `execution_policy`.
///
/// # Panics
///
/// Panics if the task graph creation or a task insertion fails.
fn create_test_task_graph_with_execution_policy(
    num_tasks: usize,
    execution_policy: &ExecutionPolicy,
) -> SubmittedTaskGraph {
    let mut task_graph =
        SubmittedTaskGraph::new(None, None).expect("task graph creation should succeed");
    for _ in 0..num_tasks {
        task_graph
            .insert_task(create_test_task_descriptor(execution_policy.clone()))
            .expect("task insertion should succeed");
    }
    task_graph
}

/// # Returns
///
/// The descriptor of a test task with `execution_policy`, one bytes input and one bytes output, and
/// no input sources.
fn create_test_task_descriptor(execution_policy: ExecutionPolicy) -> TaskDescriptor {
    let bytes_type = DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());
    TaskDescriptor {
        tdl_context: TdlContext {
            package: "test_pkg".to_owned(),
            task_func: "test_fn".to_owned(),
        },
        execution_policy: Some(execution_policy),
        inputs: vec![bytes_type.clone()],
        outputs: vec![bytes_type],
        input_sources: None,
        wait_for: Vec::new(),
    }
}
