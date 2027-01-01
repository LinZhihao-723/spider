//! A round of a tree's committer: its events planned, written, applied, answered and published.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;

use spider_core::job::JobState;
use spider_core::task::MapResult;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::job::Visibility;
use crate::cache::tree::EventReceivers;
use crate::cache::tree::Pending;
use crate::cache::tree::Plan;
use crate::cache::tree::Publication;
use crate::cache::tree::TreeNode;
use crate::cache::tree::TreeStructure;
use crate::db::ChildJobInsertion;
use crate::db::InternalJobOrchestration;
use crate::db::JobStateUpdate;
use crate::db::StartedRootCreation;
use crate::db::TreeTransition;
use crate::inbound_queue::InboundQueueSender;
use crate::state::recovery::RecoveredJobTree;
use crate::state::tree_committer::CommitterEnv;
use crate::state::tree_committer::planned_round::PlannedRound;
use crate::state::tree_committer::run::RootCreation;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::HookContext;
use crate::test_hooks::HookPoint;

/// The state that a tree's committer owns without a lock: its structure, which holds every
/// non-terminal job's state, and strong references to the control blocks of exactly those jobs.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `DbConnectorType` - The type of the DB-layer connector.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
pub(super) struct Committer<
    InboundQueueSenderType: InboundQueueSender,
    DbConnectorType: InternalJobOrchestration,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    env: Arc<CommitterEnv<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>>,
    structure: TreeStructure,
    jcbs: HashMap<
        JobId,
        SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    >,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    DbConnectorType: InternalJobOrchestration + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> Committer<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The committer of the one-job tree rooted at `root`.
    ///
    /// # Panics
    ///
    /// Panics if `root` is terminal.
    pub(super) async fn new_root(
        env: Arc<
            CommitterEnv<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>,
        >,
        root: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Self {
        let node = root.tree_node().await;
        assert!(
            !node.state.is_terminal(),
            "a tree's root should not be terminal when its committer starts"
        );
        let root_id = root.id();
        Self {
            env,
            structure: TreeStructure::new_root(root_id, node),
            jcbs: HashMap::from([(root_id, root)]),
        }
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The committer of `tree`, a recovered tree.
    /// * The receivers of the tree's events.
    pub(super) fn new_recovered(
        env: Arc<
            CommitterEnv<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>,
        >,
        tree: RecoveredJobTree<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> (Self, EventReceivers) {
        let (structure, jcbs, receivers) = tree.into_parts();
        let committer = Self {
            env,
            structure,
            jcbs: jcbs.into_iter().map(|jcb| (jcb.id(), jcb)).collect(),
        };
        (committer, receivers)
    }

    /// Runs the creation round of the tree's root, a provisional submitted root job: caches the
    /// root and, with early publication, publishes its ready tasks, while it starts the root's
    /// creation, which writes and commits a deferred first attempt (see
    /// [`Self::start_and_publish_created_root`]); then, if the creation's transaction is open,
    /// inserts the root and commits it; then marks the root committed.
    ///
    /// # Returns
    ///
    /// The indices of the root's ready tasks if they are not published yet (without early
    /// publication), to publish once the creation is replied to (see
    /// [`Self::publish_created_root`]), on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::start_and_publish_created_root`]'s errors.
    /// * [`InternalJobOrchestration::finish_root_creation`]'s errors.
    pub(super) async fn create_root(
        &self,
        creation: RootCreation<DbConnectorType::PendingRootCreation>,
    ) -> Result<Option<Vec<TaskIndex>>, CacheError> {
        let root = self.jcb(self.structure.root_id()).clone();
        let (started, unpublished_ready_task_indices) =
            self.start_and_publish_created_root(&root, creation).await?;
        if let StartedRootCreation::Open(open) = started {
            self.hit_root_hook(HookPoint::CommitterCreateRootBeforeInsert)
                .await;
            self.env.db.finish_root_creation(open).await?;
        }
        self.hit_root_hook(HookPoint::CommitterCreateRootAfterInsert)
            .await;
        root.mark_committed();
        tracing::info!(job_id = ? root.id(), "Job committed.");
        Ok(unpublished_ready_task_indices)
    }

    /// Publishes `ready_task_indices`, the ready tasks of the tree's root, a submitted root job, to
    /// the task lane of the inbound queue.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    pub(super) async fn publish_created_root(
        &self,
        ready_task_indices: Vec<TaskIndex>,
    ) -> Result<(), CacheError> {
        let root = self.jcb(self.structure.root_id());
        self.env
            .inbound_queue_sender
            .send_task_ready(root.owner_id(), root.id(), ready_task_indices)
            .await?;
        tracing::info!(job_id = ? root.id(), "Job started.");
        Ok(())
    }

    /// Runs one round over the events in `in_flight`:
    ///
    /// 1. Plans the events in their order.
    /// 2. Prepares the planned state changes and the registered child jobs for the database,
    ///    allocates the IDs of the registered child jobs and binds the child jobs to them, then
    ///    opens the round's database transaction. With early publication, builds the registered
    ///    child jobs, caches them as provisional and publishes their ready tasks while the
    ///    transaction opens (see [`Self::open_and_publish`]). Then, once the transaction is open,
    ///    writes the state changes and the child jobs in it.
    /// 3. Updates the numbers of active children and the result sizes in the tree's structure, then
    ///    applies the state changes to the cache, deepest job first and root last, and adds the
    ///    registered child jobs to the tree: with early publication, marks them committed;
    ///    otherwise, builds and caches them.
    /// 4. Answers each planned event and publishes the ready work.
    ///
    /// On return, `in_flight` holds the events that the committer puts back at the front of the
    /// pending queue, in their order:
    ///
    /// * Normally, the events that the round deferred.
    /// * If the database rejected a job's outputs or a registered child job as too large, every
    ///   event of the round, with that job's event replaced by the job's failure (see
    ///   [`PlannedRound::fail_job_with_oversized_payload`]). Nothing was allocated, cached,
    ///   published or written.
    /// * If a fast-forward event arrives in `receivers`, or the service shuts down, while the round
    ///   computes what maps leave behind, every event of the round and that event. Nothing was
    ///   allocated, cached, published or written.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TreeStructure::plan_events`]'s errors.
    /// * [`Self::compute_map_outcomes`]'s errors.
    /// * [`PlannedRound::new`]'s errors.
    /// * [`PlannedRound::fail_job_with_oversized_payload`]'s errors.
    /// * [`JobIdAllocator::allocate`](crate::state::JobIdAllocator::allocate)'s errors.
    /// * [`InternalJobOrchestration::bind_tree_transition`]'s errors.
    /// * [`Self::open_and_publish`]'s errors.
    /// * [`InternalJobOrchestration::write_tree_transition`]'s errors.
    /// * [`Self::build_registered_children`]'s errors.
    /// * [`TreeStructure::apply_num_active_children`]'s errors.
    /// * [`TreeStructure::apply_result_sizes`]'s errors.
    /// * [`Self::apply_to_cache`]'s errors.
    /// * [`Self::insert_registered_children_into_tree`]'s errors.
    /// * [`JobCache::insert_many`](crate::state::JobCache::insert_many)'s errors.
    /// * [`Self::publish`]'s errors.
    pub(super) async fn run_round(
        &mut self,
        in_flight: &mut Vec<Pending>,
        receivers: &mut EventReceivers,
    ) -> Result<(), CacheError> {
        let Plan {
            mut updates,
            mut publications,
            num_active_children,
            result_sizes,
            outcomes,
            ..
        } = self
            .structure
            .plan_events(in_flight.iter().map(|pending| &pending.event))?;
        let mut has_stored_pairs = false;
        for update in &mut updates {
            let computed = tokio::select! {
                biased;
                computed = self.compute_map_outcomes(update) => Some(computed?),
                Some(pending) = receivers.fast_forward.recv() => {
                    in_flight.push(pending);
                    None
                }
                () = self.env.shutdown_handle.cancelled() => None,
            };
            let Some(computed) = computed else {
                return Ok(());
            };
            has_stored_pairs |= computed;
        }
        let mut round = PlannedRound::new(in_flight, outcomes)?;

        if !updates.is_empty() {
            let mut transitions: Vec<Transition> = updates.iter().map(Transition::from).collect();
            // The cache applies the round's changes one job at a time, so a reader can see some
            // jobs changed and others not yet. Applying each job after its descendants means a
            // reader that sees a job's new state also sees the new states of the jobs below it.
            transitions.sort_by_key(|transition| Reverse(self.jcb(transition.job_id).depth()));
            for update in &mut updates {
                self.add_aggregator_state(update);
            }
            let prepared = match self.env.db.prepare_tree_transition(TreeTransition {
                updates,
                child_insertions: self.child_insertions(&round),
            }) {
                Ok(prepared) => prepared,
                Err(error) => return round.fail_job_with_oversized_payload(error),
            };
            let child_ids = if round.has_child_registration() {
                self.env
                    .job_id_allocator
                    .allocate(round.num_registered_children())
                    .await?
            } else {
                Vec::new()
            };
            let bound = self.env.db.bind_tree_transition(prepared, &child_ids)?;
            let (open, published_child_sets) = self
                .open_and_publish(&mut round, bound, &child_ids, &transitions)
                .await?;
            self.hit_hook(HookPoint::CommitterRoundBeforeDbWrite, &transitions)
                .await;
            self.env.db.write_tree_transition(open).await?;
            if has_stored_pairs {
                self.jcb(self.structure.root_id()).notify_map_cleaner();
            }
            self.hit_hook(HookPoint::CommitterRoundAfterDbWrite, &transitions)
                .await;
            for (job_id, new_num_active_children) in num_active_children {
                self.structure
                    .apply_num_active_children(job_id, new_num_active_children)?;
            }
            for (job_id, new_result_sizes) in result_sizes {
                self.structure
                    .apply_result_sizes(job_id, new_result_sizes)?;
            }
            for transition in transitions {
                self.apply_to_cache(transition).await?;
            }
            if let Some(child_sets) = published_child_sets {
                for child in self.insert_registered_children_into_tree(child_sets)? {
                    child.jcb.mark_committed();
                }
            } else if round.has_child_registration() {
                let child_sets = self
                    .build_registered_children(&mut round, &child_ids, Visibility::Committed)
                    .await?;
                let children = self.insert_registered_children_into_tree(child_sets)?;
                self.env
                    .job_cache
                    .insert_many(children.iter().map(|child| child.jcb.clone()).collect())
                    .await?;
                publications.extend(
                    children
                        .into_iter()
                        .filter(|child| !child.ready_task_indices.is_empty())
                        .map(|child| Publication::Ready {
                            job_id: child.jcb.id(),
                            task_indices: child.ready_task_indices,
                        }),
                );
            }
        }

        round.answer();

        for publication in publications {
            self.publish(publication).await?;
        }
        #[cfg(any(test, debug_assertions))]
        self.assert_invariants().await;
        Ok(())
    }

    /// # Returns
    ///
    /// Whether the committer's tree has no job left.
    pub(super) fn is_quiescent(&self) -> bool {
        self.structure.is_quiescent()
    }

    /// Starts `creation` while it caches `root`, the tree's root, and, with early publication,
    /// publishes the root's ready tasks. The start is polled first, so that a deferred first
    /// attempt's insert is sent before the root is cached, and the publication never waits for it.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * Where the start left the root's creation: committed, or its transaction open.
    /// * The indices of the root's ready tasks if they are not published yet (without early
    ///   publication).
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * The start's errors: [`InternalJobOrchestration::start_root_creation`]'s errors.
    /// * If the start succeeds, the caching's and the publication's errors:
    ///   [`JobCache::insert_many`](crate::state::JobCache::insert_many)'s and
    ///   [`Self::publish_created_root`]'s errors.
    async fn start_and_publish_created_root(
        &self,
        root: &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
        creation: RootCreation<DbConnectorType::PendingRootCreation>,
    ) -> Result<
        (
            StartedRootCreation<DbConnectorType::OpenRootCreation>,
            Option<Vec<TaskIndex>>,
        ),
        CacheError,
    > {
        let RootCreation {
            ready_task_indices,
            pending,
        } = creation;
        let publication = async {
            self.env.job_cache.insert_many(vec![root.clone()]).await?;
            if !self.env.job_creation.early_publication {
                return Ok::<_, CacheError>(Some(ready_task_indices));
            }
            self.publish_created_root(ready_task_indices).await?;
            self.hit_root_hook(HookPoint::CommitterCreateRootAfterEarlyPublication)
                .await;
            Ok(None)
        };
        let start = async {
            self.hit_root_hook(HookPoint::CommitterCreateRootBeforeStart)
                .await;
            self.env.db.start_root_creation(pending).await
        };
        let (started, unpublished_ready_task_indices) =
            tokio::join!(biased; start, publication);
        // yscope-linter: allow(errors-doc-opaque): the start's and the publication's errors, which
        // `# Errors` lists
        Ok((started?, unpublished_ready_task_indices?))
    }

    /// Opens `bound`, the round's bound tree transition. With early publication, if `round`
    /// registers children, also builds the registered children, whose IDs are `child_ids`, caches
    /// them as provisional and publishes their ready tasks, concurrently with the open: the open is
    /// polled first, so that it is on its way to the database while the children are published, and
    /// the publication never waits for the database.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The open transition.
    /// * The published children, or `None` if the round published none.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::open_tree_transition`]'s errors, if the round publishes
    ///   nothing early.
    ///
    /// ## Forwarded from values
    ///
    /// If the round publishes its children early:
    ///
    /// * The open's errors: [`InternalJobOrchestration::open_tree_transition`]'s errors.
    /// * If the open succeeds, the publication's errors: [`Self::build_registered_children`]'s and
    ///   [`Self::publish_registered_children`]'s errors.
    async fn open_and_publish(
        &self,
        round: &mut PlannedRound<'_>,
        bound: DbConnectorType::BoundTreeTransition,
        child_ids: &[JobId],
        transitions: &[Transition],
    ) -> Result<
        (
            DbConnectorType::OpenTreeTransition,
            Option<Vec<RegisteredChildSet<InboundQueueSenderType, TaskInstancePoolConnectorType>>>,
        ),
        CacheError,
    > {
        if !self.env.job_creation.early_publication || !round.has_child_registration() {
            return Ok((self.env.db.open_tree_transition(bound).await?, None));
        }
        let publication = async {
            let mut child_sets = self
                .build_registered_children(round, child_ids, Visibility::Provisional)
                .await?;
            self.publish_registered_children(&mut child_sets).await?;
            self.hit_hook(HookPoint::CommitterRoundAfterEarlyPublication, transitions)
                .await;
            Ok::<_, CacheError>(child_sets)
        };
        let (open, child_sets) =
            tokio::join!(biased; self.env.db.open_tree_transition(bound), publication);
        // yscope-linter: allow(errors-doc-opaque): the open's and the publication's errors, which
        // `# Errors` lists
        Ok((open?, Some(child_sets?)))
    }

    /// Adds the state of the job's aggregators to `update` if `update` moves the job on after its
    /// regular tasks, or after all jobs below it, are done. Makes the job's maps final if the job
    /// succeeds.
    fn add_aggregator_state(&self, update: &mut JobStateUpdate) {
        let is_moving_on = matches!(
            update.to,
            JobState::BlockingOnChildren | JobState::CommitReady | JobState::Succeeded
        );
        let aggregators = self.jcb(update.job_id).aggregators();
        let is_state_changed = match update.from {
            JobState::Running => !aggregators.is_empty(),
            JobState::BlockingOnChildren => aggregators.has_owned(),
            _ => false,
        };
        if is_moving_on && is_state_changed {
            update.aggregator_state = Some(aggregators.to_job_state());
        }
        if update.to == JobState::Succeeded {
            update.final_map_positions = aggregators
                .owned_maps()
                .into_iter()
                .map(|(position, _)| position)
                .collect();
        }
    }

    /// Adds what the job's maps leave behind instead of their pairs to `update`, if `update` is the
    /// one after which nobody adds to them any more.
    ///
    /// # Returns
    ///
    /// Whether some of these maps have stored pairs, which nobody needs after the update, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::compute_map_outcome`]'s errors, as [`CacheError::Internal`].
    async fn compute_map_outcomes(&self, update: &mut JobStateUpdate) -> Result<bool, CacheError> {
        let is_last_contribution =
            matches!(update.from, JobState::Running | JobState::BlockingOnChildren)
                && matches!(update.to, JobState::CommitReady | JobState::Succeeded);
        if !is_last_contribution {
            return Ok(false);
        }
        let jcb = self.jcb(update.job_id);
        let mut has_stored_pairs = false;
        for (position, result) in jcb.aggregators().owned_maps() {
            if result == MapResult::AllPairs {
                continue;
            }
            let outcome = if let Some(outcome) = jcb.map_outcome(position) {
                outcome
            } else {
                // A pause that the service's shutdown ends lets the round go on, as the round would
                // without the hook.
                let _ = self
                    .env
                    .hooks
                    .hit(HookPoint::CommitterBeforeMapOutcome, || {
                        HookContext::job(update.job_id)
                    })
                    .await;
                has_stored_pairs = true;
                self.env
                    .db
                    .compute_map_outcome(update.job_id, position, result)
                    .await?
            };
            update.map_outcomes.push((position, outcome));
        }
        Ok(has_stored_pairs)
    }

    /// Applies `transition`, which the round has written to the database, to its job's control
    /// block and to the structure. A job that `transition` makes terminal leaves the committer and
    /// is enqueued for cache GC, and, unless it succeeded, is announced to the inbound queue.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedJobControlBlock::apply_tree_state`]'s errors.
    /// * [`InboundQueueSender::send_job_terminated`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if:
    ///
    /// * [`Self::jcb`] or [`TreeStructure::apply_state`] panics.
    /// * In a debug build, the job that `transition` makes terminal is provisional.
    async fn apply_to_cache(&mut self, transition: Transition) -> Result<(), CacheError> {
        let Transition { job_id, from, to } = transition;
        self.jcb(job_id).apply_tree_state(from, to).await?;
        if !matches!(to, JobState::Running | JobState::BlockingOnChildren) {
            self.jcb(job_id).forget_map_outcomes();
        }
        self.structure.apply_state(job_id, to);
        if to.is_terminal() {
            let jcb = self.jcbs.remove(&job_id);
            debug_assert_eq!(
                jcb.map(|jcb| jcb.visibility()),
                Some(Visibility::Committed),
                "a terminated job should be committed before it is enqueued for cache GC"
            );
            self.env.job_cache_gc_handle.enqueue_terminated_job(job_id);
            if to != JobState::Succeeded {
                self.env
                    .inbound_queue_sender
                    .send_job_terminated(job_id)
                    .await?;
            }
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The database insertions of the children that the registering events of `round` carry, in the
    /// order of [`PlannedRound::registered_child_sets`] and, within each event, in order. Each
    /// child is inserted under its registering job, one level below it in the committer's tree, and
    /// in the registering job's resource group, and shares its compressed submission with its
    /// event.
    fn child_insertions(&self, round: &PlannedRound<'_>) -> Vec<ChildJobInsertion> {
        let root_id = self.structure.root_id();
        round
            .registered_child_sets()
            .flat_map(|(parent_id, children)| {
                let parent = self.jcb(parent_id);
                let (depth, resource_group_id) = (parent.child_depth(), parent.owner_id());
                let num_siblings = children.len() - 1;
                children.iter().map(move |child| ChildJobInsertion {
                    parent_id,
                    root_id,
                    depth,
                    resource_group_id,
                    is_continuation: child.is_continuation(),
                    state: child.initial_state(num_siblings),
                    compressed_job_submission: Arc::clone(child.submission()),
                })
            })
            .collect()
    }

    /// Builds the children that the registering events of `round` carry, which the round has
    /// allocated the IDs `child_ids` for, in the order of [`Self::child_insertions`]: takes each
    /// registering event's children out of it and builds each child's control block, with
    /// `visibility`, and its node in the tree.
    ///
    /// # Returns
    ///
    /// The built children of each registering event, in the order of
    /// [`PlannedRound::registered_child_sets`], on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::RegistrationMismatch`] if a registering event carries more children than
    ///   `child_ids` has left.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::ready_tasks_to_publish`]'s errors.
    async fn build_registered_children(
        &self,
        round: &mut PlannedRound<'_>,
        child_ids: &[JobId],
        visibility: Visibility,
    ) -> Result<
        Vec<RegisteredChildSet<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
        CacheError,
    > {
        debug_assert_eq!(
            child_ids.len(),
            round.num_registered_children(),
            "the database should have checked the child job ID count when the round bound its \
             transition"
        );
        let mut child_sets = Vec::new();
        let mut remaining_child_ids = child_ids;
        for (parent_id, prepared_children) in round.take_registered_child_sets() {
            let (child_set_ids, rest) = remaining_child_ids
                .split_at_checked(prepared_children.len())
                .ok_or(InternalError::RegistrationMismatch(parent_id))?;
            remaining_child_ids = rest;
            let parent = self.jcb(parent_id);
            let mut children = Vec::with_capacity(child_set_ids.len());
            let mut nodes = Vec::with_capacity(child_set_ids.len());
            let mut continuation_id = None;
            let num_siblings = prepared_children.len().saturating_sub(1);
            for (&child_id, prepared_child) in child_set_ids.iter().zip(prepared_children) {
                if prepared_child.is_continuation() {
                    continuation_id = Some(child_id);
                }
                let state = prepared_child.initial_state(num_siblings);
                let jcb = SharedJobControlBlock::from_prepared_child(
                    child_id,
                    parent,
                    prepared_child,
                    state,
                    visibility,
                )
                .await;
                let ready_task_indices = if state == JobState::Ready {
                    Vec::new()
                } else {
                    Self::ready_tasks_to_publish(&jcb).await?
                };
                nodes.push((child_id, jcb.tree_node().await));
                children.push(RegisteredChild {
                    jcb,
                    ready_task_indices,
                });
            }
            child_sets.push(RegisteredChildSet {
                parent_id,
                children,
                nodes,
                continuation_id,
            });
        }
        Ok(child_sets)
    }

    /// # Returns
    ///
    /// The ready tasks of `jcb`, a running job whose tasks haven't been published, on success.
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
    /// * [`SharedJobControlBlock::get_ready_task_indices`]'s errors.
    async fn ready_tasks_to_publish(
        jcb: &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Result<Vec<TaskIndex>, CacheError> {
        let ready_task_indices = jcb.get_ready_task_indices().await?;
        if ready_task_indices.is_empty() {
            return Err(InternalError::TaskGraphCorrupted(format!(
                "the job {:?} has no ready task to start with",
                jcb.id()
            ))
            .into());
        }
        Ok(ready_task_indices)
    }

    /// Publishes the built children of `child_sets` before the database write that inserts them:
    /// caches every child, then hands each running child's ready tasks over to its lane of the
    /// inbound queue, in order, leaving the child with none.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobCache::insert_many`](crate::state::JobCache::insert_many)'s errors.
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    async fn publish_registered_children(
        &self,
        child_sets: &mut [RegisteredChildSet<
            InboundQueueSenderType,
            TaskInstancePoolConnectorType,
        >],
    ) -> Result<(), CacheError> {
        self.env
            .job_cache
            .insert_many(
                child_sets
                    .iter()
                    .flat_map(|child_set| &child_set.children)
                    .map(|child| child.jcb.clone())
                    .collect(),
            )
            .await?;
        for child_set in child_sets {
            for child in &mut child_set.children {
                if child.ready_task_indices.is_empty() {
                    continue;
                }
                self.env
                    .inbound_queue_sender
                    .send_task_ready(
                        child.jcb.owner_id(),
                        child.jcb.id(),
                        std::mem::take(&mut child.ready_task_indices),
                    )
                    .await?;
            }
            tracing::info!(
                parent_job_id = child_set.parent_id.get(),
                first_child_job_id = child_set.nodes.first().map(|(job_id, _)| job_id.get()),
                num_children = child_set.children.len(),
                "Child jobs published."
            );
        }
        Ok(())
    }

    /// Inserts the built children of `child_sets`, which the round has written to the database,
    /// into the structure, under their parents, tells each parent its continuation, and adds the
    /// children's control blocks to the committer.
    ///
    /// # Returns
    ///
    /// The inserted children, in the order of `child_sets`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TreeStructure::insert_children`]'s errors.
    /// * [`SharedJobControlBlock::set_continuation`]'s errors.
    fn insert_registered_children_into_tree(
        &mut self,
        child_sets: Vec<RegisteredChildSet<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
    ) -> Result<
        Vec<RegisteredChild<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
        CacheError,
    > {
        let mut inserted_children = Vec::new();
        for RegisteredChildSet {
            parent_id,
            children,
            nodes,
            continuation_id,
        } in child_sets
        {
            self.structure
                .insert_children(parent_id, nodes, continuation_id)?;
            if let Some(continuation_id) = continuation_id {
                self.jcb(parent_id).set_continuation(continuation_id)?;
            }
            self.jcbs.extend(
                children
                    .iter()
                    .map(|child| (child.jcb.id(), child.jcb.clone())),
            );
            inserted_children.extend(children);
        }
        Ok(inserted_children)
    }

    /// Sends `publication` to its lane of the inbound queue, for the resource group that owns its
    /// job.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::ready_tasks_to_publish`]'s errors.
    /// * [`InboundQueueSender::send_task_ready`]'s errors.
    /// * [`InboundQueueSender::send_commit_ready`]'s errors.
    /// * [`InboundQueueSender::send_cleanup_ready`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::jcb`] panics.
    async fn publish(&self, publication: Publication) -> Result<(), CacheError> {
        let owner_id = self.jcb(publication.job_id()).owner_id();
        let inbound_queue_sender = &self.env.inbound_queue_sender;
        match publication {
            Publication::Ready {
                job_id,
                task_indices,
            } => {
                inbound_queue_sender
                    .send_task_ready(owner_id, job_id, task_indices)
                    .await?;
            }
            Publication::Continuation(job_id) => {
                let task_indices = Self::ready_tasks_to_publish(self.jcb(job_id)).await?;
                // A pause that the service's shutdown ends lets the round go on, as the round would
                // without the hook.
                let _ = self
                    .env
                    .hooks
                    .hit(HookPoint::CommitterBeforeContinuationPublish, || {
                        HookContext::job(job_id)
                    })
                    .await;
                inbound_queue_sender
                    .send_task_ready(owner_id, job_id, task_indices)
                    .await?;
                tracing::info!(job_id = job_id.get(), "Continuation started.");
            }
            Publication::Commit(job_id) => {
                inbound_queue_sender
                    .send_commit_ready(owner_id, job_id)
                    .await?;
            }
            Publication::Cleanup(job_id) => {
                inbound_queue_sender
                    .send_cleanup_ready(owner_id, job_id)
                    .await?;
            }
        }
        Ok(())
    }

    /// Checks that the tree's structure keeps the tree invariants, and that the committer holds the
    /// control blocks of exactly the structure's jobs, each committed and in the job's state in the
    /// structure.
    ///
    /// # Panics
    ///
    /// Panics if any check fails.
    #[cfg(any(test, debug_assertions))]
    async fn assert_invariants(&self) {
        if let Err(violation) = self.structure.debug_check_invariants() {
            panic!("the tree should keep its invariants after a round: {violation}");
        }
        let mut num_jobs = 0;
        for (job_id, node) in self.structure.nodes() {
            num_jobs += 1;
            let jcb = self.jcb(job_id);
            assert_eq!(
                node.state,
                jcb.state().await,
                "the structure should hold the cached state of the job {job_id:?}"
            );
            assert_eq!(
                jcb.visibility(),
                Visibility::Committed,
                "the job {job_id:?} should be committed after a round"
            );
        }
        assert_eq!(
            num_jobs,
            self.jcbs.len(),
            "the committer should hold the control blocks of exactly its structure's jobs"
        );
    }

    /// # Returns
    ///
    /// The control block of the tree's non-terminal job `job_id`.
    ///
    /// # Panics
    ///
    /// Panics if the committer holds no control block of `job_id`.
    fn jcb(
        &self,
        job_id: JobId,
    ) -> &SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType> {
        self.jcbs
            .get(&job_id)
            .expect("a job of the tree's structure should have its control block in the committer")
    }

    /// Fires the committer's hooks at `point` for the tree's root.
    async fn hit_root_hook(&self, point: HookPoint) {
        let root_id = self.structure.root_id();
        // A pause that the service's shutdown ends lets the creation round go on, as the round
        // would without the hook.
        let _ = self
            .env
            .hooks
            .hit(point, || HookContext::job(root_id))
            .await;
    }

    /// Fires the committer's hooks at `point` for the jobs of `transitions`.
    async fn hit_hook(&self, point: HookPoint, transitions: &[Transition]) {
        // A pause that the service's shutdown ends lets the round go on, as the round would without
        // the hook.
        let _ = self
            .env
            .hooks
            .hit(point, || HookContext {
                job_ids: transitions
                    .iter()
                    .map(|transition| transition.job_id)
                    .collect(),
                ..HookContext::default()
            })
            .await;
    }
}

/// A child job that a round registers, built for the cache.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
struct RegisteredChild<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    jcb: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,

    /// The child's ready tasks that aren't published. Empty for a continuation that waits for its
    /// siblings.
    ready_task_indices: Vec<TaskIndex>,
}

/// The child jobs that a round registers for one parent, built for the cache and the tree.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
struct RegisteredChildSet<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    parent_id: JobId,
    children: Vec<RegisteredChild<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
    nodes: Vec<(JobId, TreeNode)>,

    /// The child that is the parent's continuation, if any.
    continuation_id: Option<JobId>,
}

/// The state change of one job that a round applies after its write.
struct Transition {
    job_id: JobId,
    from: JobState,
    to: JobState,
}

impl From<&JobStateUpdate> for Transition {
    fn from(update: &JobStateUpdate) -> Self {
        Self {
            job_id: update.job_id,
            from: update.from,
            to: update.to,
        }
    }
}

#[cfg(test)]
mod tests {
    use spider_core::types::id::ExecutionManagerId;
    use spider_core::types::id::TaskId;
    use spider_utils::shutdown::ShutdownHandle;
    use tokio::sync::mpsc;
    use tokio_util::task::TaskTracker;

    use super::*;
    use crate::cache::error::InternalError;
    use crate::cache::error::StaleStateError;
    use crate::cache::tree::TreeEventKind;
    use crate::cache::tree::TreeEventOutcome;
    use crate::db::DbError;
    use crate::inbound_queue::CleanupTaskMarker;
    use crate::inbound_queue::CommitTaskMarker;
    use crate::inbound_queue::InboundQueueEntry;
    use crate::inbound_queue::create_inbound_queue;
    use crate::state::JobCache;
    use crate::state::JobCacheGcHandle;
    use crate::state::JobCreationConfig;
    use crate::state::JobIdAllocator;
    use crate::state::JobIdAllocatorConfig;
    use crate::state::test_utils::MOCK_MAX_ROW_PAYLOAD;
    use crate::state::test_utils::MockDbConnector;
    use crate::state::test_utils::MockInboundQueueSender;
    use crate::state::test_utils::create_test_checked_success_report;
    use crate::state::test_utils::create_test_jcb;
    use crate::state::test_utils::create_test_prepared_children;
    use crate::state::tree_committer::spawn_committer;
    use crate::state::tree_committer::test_utils::ROOT_ID;
    use crate::state::tree_committer::test_utils::TIMEOUT;
    use crate::state::tree_committer::test_utils::TestTree;
    use crate::state::tree_committer::test_utils::registration;
    use crate::state::tree_committer::test_utils::regular_tasks_done;
    use crate::state::tree_committer::test_utils::reply;
    use crate::state::tree_committer::test_utils::start;
    use crate::test_hooks::TestHooks;

    #[tokio::test]
    async fn outputs_too_large_for_the_database_fail_the_job() -> anyhow::Result<()> {
        let mut tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        let start = reply(tree.submit(start())).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "a start gave {start:?}"
        );

        let outputs = vec![vec![0; usize::try_from(MOCK_MAX_ROW_PAYLOAD)? + 1]];
        let regular_tasks_done = reply(tree.submit(TreeEventKind::RegularTasksDone {
            outputs,
            children: Vec::new(),
        }))
        .await;
        assert!(
            matches!(
                regular_tasks_done,
                Ok(TreeEventOutcome::Applied(JobState::Failed))
            ),
            "outputs too large for the database gave {regular_tasks_done:?}"
        );
        let expected_message = DbError::OutputsTooLarge {
            job_id: ROOT_ID,
            size: MOCK_MAX_ROW_PAYLOAD + 1,
            limit: MOCK_MAX_ROW_PAYLOAD,
        }
        .to_string();
        assert_eq!(
            tree.db.errors.get(&ROOT_ID).as_deref(),
            Some(&expected_message)
        );
        assert!(
            !tree.db.outputs.contains_key(&ROOT_ID),
            "outputs too large for the database should not be stored"
        );
        assert_eq!(tree.gc_receiver.try_recv(), Ok(ROOT_ID));
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn outputs_too_large_for_the_database_fail_the_job_and_abort_its_tree()
    -> anyhow::Result<()> {
        let mut tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;
        reply(tree.submit(registration(create_test_prepared_children(2).await))).await?;
        let mut child_ids: Vec<JobId> = tree.db.parents.iter().map(|entry| *entry.key()).collect();
        child_ids.sort_unstable_by_key(JobId::get);
        let [failing_child_id, aborted_child_id] =
            <[JobId; 2]>::try_from(child_ids).expect("the root should have two children");
        let failing_child = tree
            .job_cache
            .get(failing_child_id)
            .await
            .expect("a registered child should be cached");
        let execution_context = failing_child
            .create_task_instance(TaskId::Index(0), ExecutionManagerId::random())
            .await?;

        let state = tokio::time::timeout(
            TIMEOUT,
            failing_child.succeed_task_instance(
                execution_context.task_instance_id,
                0,
                create_test_checked_success_report(
                    vec![vec![0; usize::try_from(MOCK_MAX_ROW_PAYLOAD)? + 1]],
                    Vec::new(),
                ),
            ),
        )
        .await
        .expect("the report should be answered within 5 seconds")?;
        assert_eq!(state, JobState::Failed);
        let expected_message = DbError::OutputsTooLarge {
            job_id: failing_child_id,
            size: MOCK_MAX_ROW_PAYLOAD + 1,
            limit: MOCK_MAX_ROW_PAYLOAD,
        }
        .to_string();
        for (job_id, state, error) in [
            (
                ROOT_ID,
                JobState::Failed,
                Some(format!(
                    "descendant job {failing_child_id} failed: {expected_message}"
                )),
            ),
            (failing_child_id, JobState::Failed, Some(expected_message)),
            (aborted_child_id, JobState::Cancelled, None),
        ] {
            assert_eq!(
                tree.db.states.get(&job_id).as_deref(),
                Some(&state),
                "the stored state of {job_id:?}"
            );
            assert_eq!(
                tree.db.errors.get(&job_id).as_deref(),
                error.as_ref(),
                "the stored error of {job_id:?}"
            );
        }
        assert!(
            !tree.db.outputs.contains_key(&failing_child_id),
            "outputs too large for the database should not be stored"
        );
        let mut terminated_job_ids = tree.receive_terminated_job_ids();
        terminated_job_ids.sort_unstable_by_key(JobId::get);
        assert_eq!(
            terminated_job_ids,
            [ROOT_ID, failing_child_id, aborted_child_id]
        );
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_round_replies_with_its_plans_outcome_and_publishes_its_ready_work_to_the_jobs_owner()
    -> anyhow::Result<()> {
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let mut tree = TestTree::spawn(true, true, inbound_queue_sender).await;

        let start = reply(tree.submit(start())).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "a start gave {start:?}"
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?,
            [InboundQueueEntry {
                resource_group_id: tree.owner_id,
                job_id: ROOT_ID,
                task_kind: 0,
            }]
        );

        let regular_tasks_done = reply(tree.submit(regular_tasks_done())).await;
        assert!(
            matches!(
                regular_tasks_done,
                Ok(TreeEventOutcome::Applied(JobState::CommitReady))
            ),
            "the regular tasks being done gave {regular_tasks_done:?}"
        );
        assert_eq!(
            inbound_queue_receiver.recv_commits(1, TIMEOUT).await?,
            [InboundQueueEntry {
                resource_group_id: tree.owner_id,
                job_id: ROOT_ID,
                task_kind: CommitTaskMarker,
            }]
        );

        let cancel = reply(tree.submit(TreeEventKind::CancelRoot)).await;
        assert!(
            matches!(
                cancel,
                Ok(TreeEventOutcome::Applied(JobState::CleanupReady))
            ),
            "a cancel gave {cancel:?}"
        );
        assert_eq!(
            inbound_queue_receiver.recv_cleanups(1, TIMEOUT).await?,
            [InboundQueueEntry {
                resource_group_id: tree.owner_id,
                job_id: ROOT_ID,
                task_kind: CleanupTaskMarker,
            }]
        );

        let second_cancel = reply(tree.submit(TreeEventKind::CancelRoot)).await;
        assert!(
            matches!(
                second_cancel,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobCancellationAlreadyRequested
                ))
            ),
            "a second cancel gave {second_cancel:?}"
        );

        drop(tree.submit(TreeEventKind::CancelRoot));
        let cleanup_done = reply(tree.submit(TreeEventKind::CleanupDone)).await;
        assert!(
            matches!(
                cleanup_done,
                Ok(TreeEventOutcome::Applied(JobState::Cancelled))
            ),
            "the cleanup task being done gave {cleanup_done:?}"
        );
        assert_eq!(tree.gc_receiver.try_recv(), Ok(ROOT_ID));
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_cache_diverging_from_a_committed_write_poisons_the_service() -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        let commit_done = reply(tree.submit(TreeEventKind::CommitDone)).await;
        assert!(
            matches!(commit_done, Ok(TreeEventOutcome::Stale(_))),
            "a commit of a ready job gave {commit_done:?}"
        );

        tree.jcb
            .apply_tree_state(JobState::Ready, JobState::Running)
            .await?;
        let start = reply(tree.submit(start())).await;
        assert!(
            matches!(
                start,
                Err(CacheError::Internal(InternalError::TreePoisoned))
            ),
            "a start whose apply diverges from its write gave {start:?}"
        );
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_cache_diverging_from_the_structure_after_a_round_poisons_the_service()
    -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(TreeEventKind::CommitDone)).await?;

        tree.jcb
            .apply_tree_state(JobState::Ready, JobState::Running)
            .await?;
        let commit_done = reply(tree.submit(TreeEventKind::CommitDone)).await;
        assert!(
            matches!(
                commit_done,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobNoLongerCommitReady
                ))
            ),
            "a commit of a job whose cached state diverges gave {commit_done:?}"
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_publish_failure_after_the_reply_poisons_the_service() {
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn(false, false, inbound_queue_sender).await;
        drop(inbound_queue_receiver);

        let start = reply(tree.submit(start())).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "a start whose publish fails gave {start:?}"
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
    }

    #[tokio::test]
    async fn a_committer_started_with_a_terminal_root_poisons_the_service() -> anyhow::Result<()> {
        let (root, receivers) = create_test_jcb(ROOT_ID).await;
        root.apply_tree_state(JobState::Ready, JobState::Cancelled)
            .await?;
        let shutdown_handle = ShutdownHandle::new();
        let task_tracker = TaskTracker::new();

        spawn_committer(
            &task_tracker,
            Arc::new(CommitterEnv {
                db: MockDbConnector::default(),
                job_cache: JobCache::new(),
                job_cache_gc_handle: JobCacheGcHandle::new(mpsc::unbounded_channel().0),
                job_id_allocator: JobIdAllocator::new(
                    MockDbConnector::default(),
                    JobIdAllocatorConfig::default(),
                    task_tracker.clone(),
                    shutdown_handle.clone(),
                    TestHooks::default(),
                ),
                job_creation: JobCreationConfig::default(),
                inbound_queue_sender: MockInboundQueueSender,
                shutdown_handle: shutdown_handle.clone(),
                hooks: TestHooks::default(),
            }),
            root,
            receivers,
        );
        task_tracker.close();
        tokio::time::timeout(TIMEOUT, task_tracker.wait()).await?;
        assert!(shutdown_handle.is_fatal());
        Ok(())
    }
}
