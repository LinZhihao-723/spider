//! The recovery of job trees at startup.

use std::sync::Arc;

use spider_core::types::id::JobId;
use spider_map_aggregator::store::MapStore;
use spider_utils::shutdown::ShutdownHandle;
use tokio::task::JoinError;
use tokio::task::JoinSet;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::tree::EventReceivers;
use crate::cache::tree::LoadedTree;
use crate::cache::tree::TreeControlBlock;
use crate::cache::tree::TreeFailure;
use crate::cache::tree::TreeStructure;
use crate::db::DbError;
use crate::db::InternalJobOrchestration;
use crate::db::TreeTransition;
use crate::inbound_queue::InboundQueueSender;
use crate::state::StorageServerError;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::TestHooks;

/// A job tree recovered at startup, before its committer starts: its structure, which is not
/// quiescent, the control blocks of its non-terminal jobs, one per job of the structure, and the
/// receivers of the events of its tree control block. Only [`recover_trees`] builds one.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The inbound queue sender type.
/// * `TaskInstancePoolConnectorType` - The task instance pool connector type.
pub(super) struct RecoveredJobTree<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    structure: TreeStructure,
    jcbs: Vec<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
    receivers: EventReceivers,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    /// # Returns
    ///
    /// The ID of the tree's root.
    #[must_use]
    pub(super) const fn root_id(&self) -> JobId {
        self.structure.root_id()
    }

    /// # Returns
    ///
    /// The control blocks of the tree's non-terminal jobs.
    #[must_use]
    pub(super) fn jcbs(
        &self,
    ) -> &[SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>] {
        &self.jcbs
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The tree's structure.
    /// * The control blocks of the tree's non-terminal jobs, one per job of the structure.
    /// * The receivers of the tree's events.
    #[must_use]
    pub(super) fn into_parts(
        self,
    ) -> (
        TreeStructure,
        Vec<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
        EventReceivers,
    ) {
        (self.structure, self.jcbs, self.receivers)
    }
}

/// Recovers every job tree that has a recoverable job from the database, with `hooks` as the test
/// hooks of their jobs, which add their maps to `map_store`:
///
/// 1. Loads every recoverable job, counts the child rows of each by state, and groups the jobs into
///    trees by their roots (see [`LoadedTree::load_from_db`]).
/// 2. Checks every tree, and rebuilds the structure of each healthy one (see
///    [`LoadedTree::check`]).
/// 3. Starts recovering each healthy tree as soon as it passes its check, and the sizes of the
///    results that a waiting continuation reads are loaded (see [`LoadedTree::load_result_sizes`]),
///    each in its own task (see [`recover_tree`]). The healthy trees recover in parallel, and may
///    recover while the failures of the broken trees are written.
/// 4. Fails every broken tree as a whole, all in one fenced transaction (see [`fail_trees`]).
/// 5. Waits for the recoveries of the healthy trees.
///
/// A broken tree doesn't fail the startup. Otherwise, the recovery is fail-fast:
///
/// * A corrupted row (see [`InternalJobOrchestration::get_recoverable_jobs`]) fails every startup
///   before any tree is checked, until an operator fixes or removes the row.
/// * A failed write of the broken trees' failures fails the startup and writes none of them, so
///   that the next startup checks them all again. The recoveries of the healthy trees, which have
///   no side effects, are aborted, and the trees that they recovered are discarded.
/// * An error or a panic of any healthy tree's recovery fails the whole recovery, and so the
///   startup, and aborts the recoveries of the other trees. It's only seen once the failures of the
///   broken trees are written, so that they stay committed.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The inbound queue sender type.
/// * `DbConnectorType` - The database connector type.
/// * `TaskInstancePoolConnectorType` - The task instance pool connector type.
///
/// # Returns
///
/// The recovered trees that are not broken, in no particular order (the order that their recoveries
/// finish), on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`LoadedTree::load_from_db`]'s errors.
/// * [`LoadedTree::load_result_sizes`]'s errors.
/// * [`fail_trees`]'s errors.
/// * [`join_fail_fast`]'s errors, with [`recover_tree`]'s errors as the errors of the tasks.
pub(super) async fn recover_trees<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: InternalJobOrchestration,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
>(
    db: &DbConnectorType,
    shutdown_handle: &ShutdownHandle,
    inbound_queue_sender: &InboundQueueSenderType,
    task_instance_pool_connector: &TaskInstancePoolConnectorType,
    hooks: &TestHooks,
    map_store: Option<&Arc<MapStore>>,
) -> Result<
    Vec<RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
    StorageServerError,
> {
    let mut tree_recoveries = JoinSet::new();
    let mut failures = Vec::new();
    for tree in LoadedTree::load_from_db(db).await? {
        match tree.check() {
            Ok(mut structure) => {
                LoadedTree::load_result_sizes(db, &mut structure).await?;
                tree_recoveries.spawn(recover_tree(
                    tree,
                    structure,
                    shutdown_handle.clone(),
                    inbound_queue_sender.clone(),
                    task_instance_pool_connector.clone(),
                    hooks.clone(),
                    map_store.cloned(),
                ));
            }
            Err(failure) => failures.push(failure),
        }
    }
    fail_trees(db, failures).await?;
    join_fail_fast(tree_recoveries).await
}

/// Recovers `tree`, a tree that keeps every tree invariant, with `structure` as its rebuilt
/// structure (see [`LoadedTree::check`]): recovers the control block of each loaded job, under the
/// job's parent at its loaded depth, with its job-level events going to a new control block of the
/// tree, and then applies what the tree's succeeded jobs contributed to the aggregators of the
/// recovered jobs.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The inbound queue sender type.
/// * `TaskInstancePoolConnectorType` - The task instance pool connector type.
///
/// # Returns
///
/// The recovered tree, with the control blocks of its jobs, on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`SharedJobControlBlock::recover`]'s errors, as [`CacheError::Internal`], wrapped in
///   [`InternalError::JobRecoveryFailure`].
/// * [`JobAggregators::merge_descendant`]'s errors, as [`CacheError::Internal`], wrapped in
///   [`InternalError::JobRecoveryFailure`].
///
/// # Panics
///
/// Panics if a succeeded job contributed to an aggregator of a job that isn't loaded.
async fn recover_tree<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
>(
    tree: LoadedTree,
    structure: TreeStructure,
    shutdown_handle: ShutdownHandle,
    inbound_queue_sender: InboundQueueSenderType,
    task_instance_pool_connector: TaskInstancePoolConnectorType,
    hooks: TestHooks,
    map_store: Option<Arc<MapStore>>,
) -> Result<
    RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    StorageServerError,
> {
    let (root_id, contexts, descendant_contributions) = tree.into_parts();
    let (tree_control_block, receivers) = TreeControlBlock::new(shutdown_handle);
    let tree_control_block = tree_control_block.with_map_store(map_store);
    // The tree's succeeded jobs may have maps too, but aren't loaded.
    let _ = tree_control_block.use_map_store();
    let mut jcbs = Vec::with_capacity(contexts.len());
    for context in contexts {
        let (job_id, state, parent_id) = (
            context.id(),
            context.state().job_state(),
            context.lineage().map(|lineage| lineage.parent_id),
        );
        let jcb = SharedJobControlBlock::recover(
            context,
            inbound_queue_sender.clone(),
            task_instance_pool_connector.clone(),
            hooks.clone(),
            tree_control_block.clone(),
            parent_id.and_then(|parent_id| find_jcb(&jcbs, parent_id)),
        )
        .await
        .map_err(|source| {
            CacheError::Internal(InternalError::JobRecoveryFailure {
                job_id,
                root_id,
                source: Box::new(source),
            })
        })?;
        tracing::info!(
            job_id = ? job_id,
            job_state = ? state,
            parent_id = ? parent_id,
            depth = jcb.depth(),
            "Job recovered.",
        );
        jcbs.push(jcb);
    }
    for contribution in descendant_contributions {
        find_jcb(&jcbs, contribution.owner_id)
            .expect("the owner of a loaded contribution should be loaded")
            .aggregators()
            .merge_descendant(&contribution)
            .map_err(|source| {
                CacheError::Internal(InternalError::JobRecoveryFailure {
                    job_id: contribution.owner_id,
                    root_id,
                    source: Box::new(source.into()),
                })
            })?;
    }
    Ok(RecoveredJobTree {
        structure,
        jcbs,
        receivers,
    })
}

/// # Type Parameters
///
/// * `InboundQueueSenderType` - The inbound queue sender type.
/// * `TaskInstancePoolConnectorType` - The task instance pool connector type.
///
/// # Returns
///
/// The control block of `job_id` in `jcbs`, which must be in ascending order of the job IDs, or
/// [`None`] if it isn't there.
fn find_jcb<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
>(
    jcbs: &[SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>],
    job_id: JobId,
) -> Option<&SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>> {
    jcbs.binary_search_by_key(&job_id.get(), |jcb| jcb.id().get())
        .ok()
        .map(|index| &jcbs[index])
}

/// Fails each broken tree of `failures` as a whole: logs each failure, and writes the updates of
/// all of them in one fenced transaction. Writes nothing if `failures` is empty.
///
/// # Type Parameters
///
/// * `DbConnectorType` - The database connector type.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`InternalJobOrchestration::apply_tree_transition`]'s errors.
async fn fail_trees<DbConnectorType: InternalJobOrchestration>(
    db: &DbConnectorType,
    failures: Vec<TreeFailure>,
) -> Result<(), DbError> {
    if failures.is_empty() {
        return Ok(());
    }
    let mut updates = Vec::new();
    for failure in failures {
        let (root_id, violation, tree_updates) = failure.into_parts();
        let job_ids: Vec<JobId> = tree_updates.iter().map(|update| update.job_id).collect();
        tracing::error!(
            root_id = ? root_id,
            violation = % violation,
            job_ids = ? job_ids,
            updates = ? tree_updates,
            "Failing a job tree that breaks a tree invariant at startup."
        );
        updates.extend(tree_updates);
    }
    db.apply_tree_transition(
        TreeTransition {
            updates,
            child_insertions: Vec::new(),
        },
        &[],
    )
    .await?;
    Ok(())
}

/// Joins the tasks of `tasks` as they finish. On the first task that fails, returns its failure and
/// aborts the other tasks without waiting for them.
///
/// # Type Parameters
///
/// * `OutputType` - The output type of a task that succeeds.
///
/// # Returns
///
/// The outputs of the tasks, in the order that the tasks finish, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`CacheError::ServiceStopping`] if a task is cancelled.
/// * [`InternalError::TreeRecoveryPanicked`] if a task panics.
///
/// ## Forwarded from values
///
/// * The error of the first task that returns one.
async fn join_fail_fast<OutputType: 'static>(
    mut tasks: JoinSet<Result<OutputType, StorageServerError>>,
) -> Result<Vec<OutputType>, StorageServerError> {
    let mut outputs = Vec::with_capacity(tasks.len());
    while let Some(join_result) = tasks.join_next().await {
        // yscope-linter: allow(errors-doc-opaque): each task's result carries the task's error,
        // documented under `Forwarded from values`
        outputs.push(join_result.map_err(recovery_join_error_to_cache_error)??);
    }
    Ok(outputs)
}

/// # Returns
///
/// The cache error of `join_error`, the failure of the task that recovers a tree:
///
/// * [`CacheError::ServiceStopping`] if the task was cancelled.
/// * [`InternalError::TreeRecoveryPanicked`] if the task panicked.
fn recovery_join_error_to_cache_error(join_error: JoinError) -> CacheError {
    if join_error.is_cancelled() {
        CacheError::ServiceStopping
    } else {
        InternalError::TreeRecoveryPanicked(join_error).into()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::time::Duration;

    use spider_core::job::JobState;
    use spider_core::task::AggregatorDescriptor;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorOperation;
    use spider_core::task::AggregatorValueType;
    use spider_core::task::TaskGraph as SubmittedTaskGraph;
    use spider_core::types::id::ResourceGroupId;
    use tokio::sync::oneshot;

    use super::*;
    use crate::aggregator::JobAggregatorState;
    use crate::aggregator::OperationKind;
    use crate::aggregator::PartialState;
    use crate::aggregator::StoredAggregatorState;
    use crate::aggregator::StoredContribution;
    use crate::db::JobLineage;
    use crate::db::RecoverableJobContext;
    use crate::db::StoredJobResults;
    use crate::job_submission::create_validated_submission;
    use crate::state::test_utils::MockDbConnector;
    use crate::state::test_utils::MockInboundQueueSender;
    use crate::state::test_utils::MockTaskInstancePoolConnector;
    use crate::state::test_utils::create_test_child_task_graph;
    use crate::state::test_utils::create_test_task_graph;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::state::test_utils::create_test_task_graph_with_aggregators;

    const JOIN_TIMEOUT: Duration = Duration::from_secs(10);
    const OWNER_ID: JobId = JobId::from(1);

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_recovered_tree_is_returned_exactly_once() -> anyhow::Result<()> {
        const NUM_TREES: u64 = 64;

        let db = MockDbConnector::default();
        for root_id in (1..=NUM_TREES).rev() {
            let context = RecoverableJobContext::create(
                JobId::from(root_id),
                ResourceGroupId::random(),
                JobState::Ready,
                create_validated_submission(
                    create_test_task_graph(),
                    create_test_task_graph_input(),
                ),
                StoredJobResults::default(),
                None,
                0,
            )?;
            db.recoverable_jobs
                .lock()
                .expect("the recoverable jobs' mutex should not be poisoned")
                .push(context);
        }

        let recovered_trees = recover_trees(
            &db,
            &ShutdownHandle::new(),
            &MockInboundQueueSender,
            &MockTaskInstancePoolConnector,
            &TestHooks::default(),
            None,
        )
        .await?;
        let mut root_ids = recovered_trees
            .iter()
            .map(|tree| tree.root_id().get())
            .collect::<Vec<_>>();
        root_ids.sort_unstable();
        assert_eq!(root_ids, (1..=NUM_TREES).collect::<Vec<_>>());
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn broken_trees_fail_while_the_other_trees_are_recovered() -> anyhow::Result<()> {
        let db = MockDbConnector::default();
        load(&db, 1, JobState::Ready, None);
        load(&db, 2, JobState::BlockingOnChildren, None);
        db.states.insert(JobId::from(3), JobState::Succeeded);
        db.parents.insert(JobId::from(3), JobId::from(2));
        load(&db, 4, JobState::Ready, None);
        load(&db, 5, JobState::Running, Some(4));

        let recovered_trees = recover_trees(
            &db,
            &ShutdownHandle::new(),
            &MockInboundQueueSender,
            &MockTaskInstancePoolConnector,
            &TestHooks::default(),
            None,
        )
        .await?;
        assert_eq!(
            recovered_trees
                .iter()
                .map(RecoveredJobTree::root_id)
                .collect::<Vec<_>>(),
            [JobId::from(1)]
        );
        assert_eq!(
            states(&db, 5),
            [
                (1, JobState::Ready),
                (2, JobState::Failed),
                (3, JobState::Succeeded),
                (4, JobState::Cancelled),
                (5, JobState::Failed),
            ]
        );
        assert_eq!(
            errors(&db),
            [
                (
                    JobId::from(2),
                    "tree invariant violation: I2: the job 2 blocks on its children without an \
                     active child"
                        .to_owned()
                ),
                (
                    JobId::from(5),
                    "tree invariant violation: I1: the job 4 has child rows without having \
                     registered children"
                        .to_owned()
                ),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_stored_contribution_that_its_owner_does_not_take_fails_the_recovery()
    -> anyhow::Result<()> {
        const SUM: AggregatorOperation = AggregatorOperation::Sum;
        const SECOND_LARGEST: AggregatorOperation = AggregatorOperation::NthLargest {
            n: NonZeroU64::MIN.saturating_add(1),
        };
        const THIRD_LARGEST: AggregatorOperation = AggregatorOperation::NthLargest {
            n: NonZeroU64::MIN.saturating_add(2),
        };
        const SECOND_SMALLEST: AggregatorOperation = AggregatorOperation::NthSmallest {
            n: NonZeroU64::MIN.saturating_add(1),
        };

        let int64 = AggregatorValueType::Int64;
        let float64 = AggregatorValueType::Float64;
        for (owner_operation, operation, value_type, slot, is_valid) in [
            (SUM, SUM, int64, 0, true),
            (SUM, SUM, int64, 1, false),
            (SUM, AggregatorOperation::Max, int64, 0, false),
            (SUM, SUM, float64, 0, false),
            (SUM, SECOND_LARGEST, int64, 0, false),
            (SECOND_LARGEST, SECOND_LARGEST, int64, 0, true),
            (SECOND_LARGEST, SECOND_LARGEST, float64, 0, false),
            (SECOND_LARGEST, THIRD_LARGEST, int64, 0, false),
            (SECOND_LARGEST, SECOND_SMALLEST, int64, 0, false),
            (SECOND_LARGEST, SUM, int64, 0, false),
        ] {
            let has_ranges = OperationKind::from(operation).has_ranges();
            let payload = match (has_ranges, value_type) {
                (true, AggregatorValueType::Int64) => rmp_serde::to_vec(&[(1, 1)])?,
                (true, AggregatorValueType::Float64) => rmp_serde::to_vec(&[(1.0, 1)])?,
                (false, _) => rmp_serde::to_vec(&1)?,
            };
            let contribution = StoredContribution {
                owner_id: OWNER_ID,
                slot,
                state: StoredAggregatorState::from_partial(
                    operation,
                    PartialState::decode(operation.into(), value_type, &payload)?,
                ),
            };
            let error = recover_trees(
                &create_db_with_contribution(owner_operation, contribution.clone()),
                &ShutdownHandle::new(),
                &MockInboundQueueSender,
                &MockTaskInstancePoolConnector,
                &TestHooks::default(),
                None,
            )
            .await
            .err();
            if is_valid {
                assert!(error.is_none(), "{contribution:?} gave {error:?}");
                continue;
            }
            let Some(StorageServerError::Cache(CacheError::Internal(
                InternalError::JobRecoveryFailure {
                    job_id: OWNER_ID,
                    root_id: OWNER_ID,
                    source,
                },
            ))) = error
            else {
                panic!("{contribution:?} gave {error:?}");
            };
            assert!(
                matches!(
                    *source,
                    CacheError::Internal(InternalError::Db(DbError::CorruptedDbState(_)))
                ),
                "{contribution:?} gave {source:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn an_aggregator_state_that_is_missing_or_does_not_match_the_tree_fails_the_recovery()
    -> anyhow::Result<()> {
        const SUM: AggregatorOperation = AggregatorOperation::Sum;
        const CHILD_ID: JobId = JobId::from(2);
        const SUCCEEDED_GRANDCHILD_ID: JobId = JobId::from(3);
        const RUNNING_GRANDCHILD_ID: JobId = JobId::from(4);

        let descriptor = AggregatorDescriptor {
            operation: SUM,
            value_type: AggregatorValueType::Int64,
        };
        let state = |first_raw_id: u32| aggregator_state(first_raw_id, &[], Vec::new());
        for (what, child_state, grandchild_state, running_first_raw_id, is_valid) in [
            ("a valid tree", Some(state(1)), Some(state(1)), 1, true),
            ("no state of a job", None, Some(state(1)), 1, false),
            ("another first ID", Some(state(0)), Some(state(1)), 1, false),
            ("no state of a descendant", Some(state(1)), None, 1, false),
            (
                "a wrong task graph",
                Some(state(1)),
                Some(state(1)),
                2,
                false,
            ),
        ] {
            let db = MockDbConnector::default();
            load_with_aggregators(
                &db,
                OWNER_ID,
                JobState::BlockingOnChildren,
                create_test_task_graph_with_aggregators(&[descriptor]),
                Some(aggregator_state(0, &[SUM], Vec::new())),
                None,
            );
            load_with_aggregators(
                &db,
                CHILD_ID,
                JobState::BlockingOnChildren,
                create_test_child_task_graph(1, &[]),
                child_state,
                Some(OWNER_ID),
            );
            load_with_aggregators(
                &db,
                RUNNING_GRANDCHILD_ID,
                JobState::Running,
                create_test_child_task_graph(running_first_raw_id, &[]),
                None,
                Some(CHILD_ID),
            );
            db.states
                .insert(SUCCEEDED_GRANDCHILD_ID, JobState::Succeeded);
            db.parents.insert(SUCCEEDED_GRANDCHILD_ID, CHILD_ID);
            if let Some(grandchild_state) = grandchild_state {
                db.aggregator_states
                    .insert(SUCCEEDED_GRANDCHILD_ID, grandchild_state);
            }
            let error = recover_trees(
                &db,
                &ShutdownHandle::new(),
                &MockInboundQueueSender,
                &MockTaskInstancePoolConnector,
                &TestHooks::default(),
                None,
            )
            .await
            .err();
            if is_valid {
                assert!(error.is_none(), "{what} gave {error:?}");
            } else {
                assert!(
                    format!("{error:?}").contains("CorruptedDbState"),
                    "{what} gave {error:?}"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_write_of_the_broken_trees_fails_the_recovery_and_fails_no_tree()
    -> anyhow::Result<()> {
        let db = MockDbConnector::default();
        load(&db, 1, JobState::BlockingOnChildren, None);
        db.states.insert(JobId::from(2), JobState::Succeeded);
        db.parents.insert(JobId::from(2), JobId::from(1));
        load(&db, 3, JobState::Ready, None);
        load(&db, 4, JobState::Running, Some(3));
        db.states.insert(JobId::from(4), JobState::Succeeded);

        let result = recover_trees(
            &db,
            &ShutdownHandle::new(),
            &MockInboundQueueSender,
            &MockTaskInstancePoolConnector,
            &TestHooks::default(),
            None,
        )
        .await
        .map(|recovered_trees| {
            recovered_trees
                .iter()
                .map(RecoveredJobTree::root_id)
                .collect::<Vec<_>>()
        });
        let expected_message = format!(
            "expected job {:?} in state {}, found {:?}",
            JobId::from(4),
            JobState::Running,
            Some(JobState::Succeeded)
        );
        assert!(
            matches!(
                &result,
                Err(StorageServerError::Db(DbError::CorruptedDbState(message)))
                    if *message == expected_message
            ),
            "{result:?}"
        );
        assert_eq!(
            states(&db, 4),
            [
                (1, JobState::BlockingOnChildren),
                (2, JobState::Succeeded),
                (3, JobState::Ready),
                (4, JobState::Succeeded),
            ]
        );
        assert_eq!(errors(&db), []);
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_task_fails_the_join_at_once_and_aborts_the_pending_tasks()
    -> anyhow::Result<()> {
        const FAILED_JOB_ID: JobId = JobId::from(7);

        let (dropped_sender, dropped_receiver) = oneshot::channel::<()>();
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let _dropped_sender = dropped_sender;
            std::future::pending::<Result<(), StorageServerError>>().await
        });
        tasks.spawn(async { Err(StorageServerError::JobNotFound(FAILED_JOB_ID)) });

        let result = tokio::time::timeout(JOIN_TIMEOUT, join_fail_fast(tasks)).await?;
        assert!(
            matches!(
                result,
                Err(StorageServerError::JobNotFound(job_id)) if job_id == FAILED_JOB_ID
            ),
            "the join should fail with the failed task's error, got {result:?}"
        );
        assert!(
            tokio::time::timeout(JOIN_TIMEOUT, dropped_receiver)
                .await?
                .is_err(),
            "the pending task should be aborted"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_panicked_task_fails_the_join_as_a_panicked_tree_recovery() -> anyhow::Result<()> {
        let mut tasks: JoinSet<Result<(), StorageServerError>> = JoinSet::new();
        tasks.spawn(async { panic!("the tree recovery panics") });

        let result = tokio::time::timeout(JOIN_TIMEOUT, join_fail_fast(tasks)).await?;
        assert!(
            matches!(
                &result,
                Err(StorageServerError::Cache(CacheError::Internal(
                    InternalError::TreeRecoveryPanicked(join_error)
                ))) if join_error.is_panic()
            ),
            "the join should fail with a panicked tree recovery, got {result:?}"
        );
        Ok(())
    }

    /// # Returns
    ///
    /// A database with the tree of [`OWNER_ID`], a job that defines an aggregator of integers with
    /// `operation` and blocks on two children: a running one that contributes to the aggregator,
    /// and a succeeded one that stored `contribution`.
    fn create_db_with_contribution(
        operation: AggregatorOperation,
        contribution: StoredContribution,
    ) -> MockDbConnector {
        const RUNNING_CHILD_ID: JobId = JobId::from(2);
        const SUCCEEDED_CHILD_ID: JobId = JobId::from(3);

        let descriptor = AggregatorDescriptor {
            operation,
            value_type: AggregatorValueType::Int64,
        };
        let db = MockDbConnector::default();
        load_with_aggregators(
            &db,
            OWNER_ID,
            JobState::BlockingOnChildren,
            create_test_task_graph_with_aggregators(&[descriptor]),
            Some(aggregator_state(0, &[operation], Vec::new())),
            None,
        );
        load_with_aggregators(
            &db,
            RUNNING_CHILD_ID,
            JobState::Running,
            create_test_child_task_graph(1, &[]),
            None,
            Some(OWNER_ID),
        );
        db.states.insert(SUCCEEDED_CHILD_ID, JobState::Succeeded);
        db.parents.insert(SUCCEEDED_CHILD_ID, OWNER_ID);
        db.aggregator_states.insert(
            SUCCEEDED_CHILD_ID,
            aggregator_state(1, &[], vec![contribution]),
        );
        db
    }

    /// # Returns
    ///
    /// The stored state of a job whose ancestors define `first_raw_id` aggregators, and which
    /// defines one for each of `operations`, without values.
    fn aggregator_state(
        first_raw_id: u32,
        operations: &[AggregatorOperation],
        contributions: Vec<StoredContribution>,
    ) -> JobAggregatorState {
        JobAggregatorState {
            first_aggregator_id: AggregatorId::new(first_raw_id),
            owned: operations
                .iter()
                .copied()
                .map(StoredAggregatorState::new)
                .collect(),
            contributions,
        }
    }

    /// Loads the job `id` as a recoverable job in `state`, as a child of `parent_id` if any, with
    /// its row in `db`.
    fn load(db: &MockDbConnector, id: u64, state: JobState, parent_id: Option<u64>) {
        load_with_aggregators(
            db,
            JobId::from(id),
            state,
            create_test_task_graph(),
            None,
            parent_id.map(JobId::from),
        );
    }

    /// Loads a job like [`load`], with `task_graph` and with the stored `aggregator_state`.
    ///
    /// # Panics
    ///
    /// Panics if the job's context can't be created.
    fn load_with_aggregators(
        db: &MockDbConnector,
        job_id: JobId,
        state: JobState,
        task_graph: SubmittedTaskGraph,
        aggregator_state: Option<JobAggregatorState>,
        parent_id: Option<JobId>,
    ) {
        let root_id = parent_id.map(|parent_id| {
            db.parents
                .get(&parent_id)
                .map_or(parent_id, |grandparent_id| *grandparent_id)
        });
        let lineage = parent_id
            .zip(root_id)
            .map(|(parent_id, root_id)| JobLineage { parent_id, root_id });
        let context = RecoverableJobContext::create(
            job_id,
            ResourceGroupId::random(),
            state,
            create_validated_submission(task_graph, create_test_task_graph_input()),
            StoredJobResults {
                outputs: Some(Vec::new()),
                aggregator_state,
                continuation_id: None,
            },
            lineage,
            u32::from(lineage.is_some()),
        )
        .expect("the job's context should be created");
        db.recoverable_jobs
            .lock()
            .expect("the recoverable jobs' mutex should not be poisoned")
            .push(context);
        db.states.insert(job_id, state);
        if let Some(lineage) = lineage {
            db.parents.insert(job_id, lineage.parent_id);
        }
    }

    /// # Returns
    ///
    /// The states of the jobs `1..=max_id` in `db`, by ascending ID.
    ///
    /// # Panics
    ///
    /// Panics if a job has no state.
    fn states(db: &MockDbConnector, max_id: u64) -> Vec<(u64, JobState)> {
        (1..=max_id)
            .map(|id| {
                let state = *db
                    .states
                    .get(&JobId::from(id))
                    .expect("every job should have a state");
                (id, state)
            })
            .collect()
    }

    /// # Returns
    ///
    /// The error messages of the jobs in `db`, by ascending ID.
    fn errors(db: &MockDbConnector) -> Vec<(JobId, String)> {
        let mut errors: Vec<(JobId, String)> = db
            .errors
            .iter()
            .map(|entry| (*entry.key(), entry.value().clone()))
            .collect();
        errors.sort_unstable_by_key(|(job_id, _)| job_id.get());
        errors
    }
}
