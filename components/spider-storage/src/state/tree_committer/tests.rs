//! Unit tests for the tree committer's loop.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Duration;

use spider_core::job::JobState;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use tokio::sync::mpsc;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::StaleStateError;
use crate::cache::job::Visibility;
use crate::cache::tree::TreeEvent;
use crate::cache::tree::TreeEventKind;
use crate::cache::tree::TreeEventOutcome;
use crate::db::DbError;
use crate::inbound_queue::CleanupTaskMarker;
use crate::inbound_queue::InboundQueueEntry;
use crate::inbound_queue::InboundQueueSender;
use crate::inbound_queue::InboundQueueSenderHandle;
use crate::inbound_queue::create_inbound_queue;
use crate::job_submission::CompressedJobSubmission;
use crate::job_submission::compress_job_inputs;
use crate::job_submission::compress_task_graph;
use crate::state::JobCache;
use crate::state::JobCreationConfig;
use crate::state::test_utils::MOCK_FIRST_JOB_ID;
use crate::state::test_utils::MockDbCall;
use crate::state::test_utils::MockInboundQueueSender;
use crate::state::test_utils::MockTaskInstancePoolConnector;
use crate::state::test_utils::create_test_checked_success_report;
use crate::state::test_utils::create_test_child_submissions;
use crate::state::test_utils::create_test_prepared_child;
use crate::state::test_utils::create_test_prepared_child_from_submission;
use crate::state::test_utils::create_test_prepared_children;
use crate::state::test_utils::create_test_task_graph_input;
use crate::state::test_utils::create_test_task_graph_with_termination_tasks;
use crate::state::tree_committer::test_utils::ROOT_ID;
use crate::state::tree_committer::test_utils::TIMEOUT;
use crate::state::tree_committer::test_utils::TestTree;
use crate::state::tree_committer::test_utils::failure;
use crate::state::tree_committer::test_utils::payload_rejected;
use crate::state::tree_committer::test_utils::registration;
use crate::state::tree_committer::test_utils::regular_tasks_done;
use crate::state::tree_committer::test_utils::reply;
use crate::state::tree_committer::test_utils::start;
use crate::state::tree_committer::test_utils::termination_task;

/// An inbound queue sender that reports each ready-task send's job and the job's visibility in
/// `job_cache` at the send to `sent_jobs`, then forwards the send to `inner`.
#[derive(Clone)]
struct CacheObservingInboundQueueSender {
    job_cache: Arc<OnceLock<JobCache<Self, MockTaskInstancePoolConnector>>>,
    sent_jobs: mpsc::UnboundedSender<(JobId, Option<Visibility>)>,
    inner: InboundQueueSenderHandle,
}

#[async_trait::async_trait]
impl InboundQueueSender for CacheObservingInboundQueueSender {
    async fn send_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        let visibility = self
            .job_cache
            .get()
            .expect("the test should set the job cache before the first send")
            .get(job_id)
            .await
            .map(|jcb| jcb.visibility());
        self.sent_jobs
            .send((job_id, visibility))
            .expect("the test should receive the sent jobs");
        self.inner
            .send_task_ready(resource_group_id, job_id, task_indices)
            .await
    }

    async fn send_commit_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError> {
        self.inner
            .send_commit_ready(resource_group_id, job_id)
            .await
    }

    async fn send_cleanup_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
    ) -> Result<(), InternalError> {
        self.inner
            .send_cleanup_ready(resource_group_id, job_id)
            .await
    }
}

#[tokio::test]
async fn an_idle_committer_exits_when_the_service_shuts_down() {
    let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
    tokio::task::yield_now().await;

    tree.shutdown_handle.shut_down_gracefully();
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
}

#[tokio::test]
async fn an_error_in_a_round_poisons_the_service_and_wakes_every_waiter_with_tree_poisoned() {
    let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
    tree.db.states.remove(&ROOT_ID);

    let start = tree.submit(start());
    let cancel = tree.submit(TreeEventKind::CancelRoot);
    for reply in [reply(start).await, reply(cancel).await] {
        assert!(
            matches!(
                reply,
                Err(CacheError::Internal(InternalError::TreePoisoned))
            ),
            "an event of a failed committer gave {reply:?}"
        );
    }
    tree.wait_for_exit().await;
    assert!(tree.shutdown_handle.is_fatal());
}

#[tokio::test]
async fn a_fast_forward_event_is_planned_before_an_earlier_regular_event() {
    let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;

    let start = tree.submit(start());
    let cancel = tree.submit(TreeEventKind::CancelRoot);
    let cancel = reply(cancel).await;
    assert!(
        matches!(cancel, Ok(TreeEventOutcome::Applied(JobState::Cancelled))),
        "a cancel gave {cancel:?}"
    );
    let start = reply(start).await;
    assert!(
        matches!(
            start,
            Ok(TreeEventOutcome::Stale(StaleStateError::JobAlreadyStarted))
        ),
        "a start submitted before the cancel gave {start:?}"
    );
}

#[tokio::test]
async fn a_registration_blocks_the_parent_and_publishes_its_childrens_ready_tasks()
-> anyhow::Result<()> {
    const NUM_CHILDREN: usize = 3;
    let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
    let tree = TestTree::spawn(false, false, inbound_queue_sender).await;
    reply(tree.submit(start())).await?;
    inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;

    let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
    let registration = reply(tree.submit(registration(children))).await;
    assert!(
        matches!(
            registration,
            Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
        ),
        "a registration gave {registration:?}"
    );
    assert_eq!(
        tree.db.states.get(&ROOT_ID).map(|state| *state),
        Some(JobState::BlockingOnChildren)
    );
    assert_eq!(
        tree.db.outputs.get(&ROOT_ID).map(|outputs| outputs.clone()),
        Some(vec![vec![1]])
    );
    assert_eq!(tree.jcb.state().await, JobState::BlockingOnChildren);

    let mut child_ids: Vec<JobId> = tree.db.parents.iter().map(|entry| *entry.key()).collect();
    child_ids.sort_unstable_by_key(JobId::get);
    assert_eq!(
        child_ids,
        (MOCK_FIRST_JOB_ID..)
            .take(NUM_CHILDREN)
            .map(JobId::from)
            .collect::<Vec<_>>()
    );
    for child_id in &child_ids {
        tree.assert_running_child(*child_id, ROOT_ID, 1).await;
    }
    assert_eq!(
        inbound_queue_receiver
            .recv_tasks(NUM_CHILDREN, TIMEOUT)
            .await?,
        child_ids
            .iter()
            .map(|child_id| InboundQueueEntry {
                resource_group_id: tree.owner_id,
                job_id: *child_id,
                task_kind: 0,
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
        []
    );

    tree.shutdown_handle.shut_down_gracefully();
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn the_last_reporter_registers_the_children_that_its_jobs_tasks_prepared()
-> anyhow::Result<()> {
    let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
    tree.jcb.start().await?;
    let execution_context = tree
        .jcb
        .create_task_instance(TaskId::Index(0), ExecutionManagerId::random())
        .await?;

    let state = tree
        .jcb
        .succeed_task_instance(
            execution_context.task_instance_id,
            0,
            create_test_checked_success_report(vec![vec![1]], create_test_child_submissions(2)),
        )
        .await?;
    assert_eq!(state, JobState::BlockingOnChildren);
    assert_eq!(tree.db.parents.len(), 2);

    tree.shutdown_handle.shut_down_gracefully();
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn a_registration_blocks_the_parent_until_every_child_succeeds() -> anyhow::Result<()> {
    let root_outputs = vec![vec![1]];
    let mut tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
    tree.jcb.start().await?;
    let execution_context = tree
        .jcb
        .create_task_instance(TaskId::Index(0), ExecutionManagerId::random())
        .await?;
    let state = tree
        .jcb
        .succeed_task_instance(
            execution_context.task_instance_id,
            0,
            create_test_checked_success_report(
                root_outputs.clone(),
                create_test_child_submissions(2),
            ),
        )
        .await?;
    assert_eq!(state, JobState::BlockingOnChildren);
    let mut child_ids: Vec<JobId> = tree.db.parents.iter().map(|entry| *entry.key()).collect();
    child_ids.sort_unstable_by_key(JobId::get);

    for (index, child_id) in child_ids.iter().enumerate() {
        let child = tree
            .job_cache
            .get(*child_id)
            .await
            .expect("a registered child should be cached");
        let execution_context = child
            .create_task_instance(TaskId::Index(0), ExecutionManagerId::random())
            .await?;
        let state = child
            .succeed_task_instance(
                execution_context.task_instance_id,
                0,
                create_test_checked_success_report(vec![vec![2]], Vec::new()),
            )
            .await?;
        assert_eq!(state, JobState::Succeeded);
        let expected_root_state = if index + 1 < child_ids.len() {
            JobState::BlockingOnChildren
        } else {
            JobState::Succeeded
        };
        assert_eq!(tree.jcb.state().await, expected_root_state);
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(expected_root_state)
        );
    }
    assert_eq!(
        tree.receive_terminated_job_ids(),
        child_ids
            .iter()
            .copied()
            .chain([ROOT_ID])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        tree.db.outputs.get(&ROOT_ID).map(|outputs| outputs.clone()),
        Some(root_outputs)
    );
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn a_cancel_deactivates_every_abortable_job_of_the_tree_and_publishes_their_cleanups()
-> anyhow::Result<()> {
    let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
    let mut tree = TestTree::spawn(false, true, inbound_queue_sender).await;
    reply(tree.submit(start())).await?;
    let child_with_cleanup = create_test_prepared_child_from_submission(CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(
            &create_test_task_graph_with_termination_tasks(None, Some(termination_task())),
        ),
        compressed_serialized_job_inputs: compress_job_inputs(&create_test_task_graph_input()),
    })
    .await;
    let children = vec![child_with_cleanup, create_test_prepared_child(0).await];
    reply(tree.submit(registration(children))).await?;
    let [child_with_cleanup_id, child_without_cleanup_id] =
        [MOCK_FIRST_JOB_ID, MOCK_FIRST_JOB_ID + 1].map(JobId::from);

    let cancel = reply(tree.submit(TreeEventKind::CancelRoot)).await;
    assert!(
        matches!(
            cancel,
            Ok(TreeEventOutcome::Applied(JobState::CleanupReady))
        ),
        "a cancel of a tree gave {cancel:?}"
    );
    for (job_id, state) in [
        (ROOT_ID, JobState::CleanupReady),
        (child_with_cleanup_id, JobState::CleanupReady),
        (child_without_cleanup_id, JobState::Cancelled),
    ] {
        let jcb = tree
            .job_cache
            .get(job_id)
            .await
            .expect("every job of the tree should be cached");
        assert_eq!(jcb.state().await, state, "the cached state of {job_id:?}");
        assert_eq!(
            tree.db.states.get(&job_id).map(|state| *state),
            Some(state),
            "the stored state of {job_id:?}"
        );
    }
    assert_eq!(
        inbound_queue_receiver.recv_cleanups(2, TIMEOUT).await?,
        [ROOT_ID, child_with_cleanup_id].map(|job_id| InboundQueueEntry {
            resource_group_id: tree.owner_id,
            job_id,
            task_kind: CleanupTaskMarker,
        })
    );
    assert_eq!(
        inbound_queue_receiver
            .recv_cleanups(1, Duration::ZERO)
            .await?,
        []
    );
    assert_eq!(
        tree.receive_terminated_job_ids(),
        [child_without_cleanup_id]
    );

    for job_id in [child_with_cleanup_id, ROOT_ID] {
        let cleanup_done = reply(tree.control_block.submit(TreeEvent {
            job_id,
            kind: TreeEventKind::CleanupDone,
        }))
        .await;
        assert!(
            matches!(
                cleanup_done,
                Ok(TreeEventOutcome::Applied(JobState::Cancelled))
            ),
            "the cleanup of {job_id:?} gave {cleanup_done:?}"
        );
        assert_eq!(tree.receive_terminated_job_ids(), [job_id]);
    }
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn only_failed_and_cancelled_jobs_are_announced_as_terminated_and_only_once()
-> anyhow::Result<()> {
    for (has_commit, has_cleanup, events) in [
        (
            false,
            false,
            vec![
                (start(), JobState::Running, 0),
                (regular_tasks_done(), JobState::Succeeded, 0),
            ],
        ),
        (
            true,
            true,
            vec![
                (start(), JobState::Running, 0),
                (regular_tasks_done(), JobState::CommitReady, 0),
                (TreeEventKind::CommitDone, JobState::Succeeded, 0),
            ],
        ),
        (
            false,
            true,
            vec![
                (start(), JobState::Running, 0),
                (failure("failed"), JobState::Failed, 1),
            ],
        ),
        (
            false,
            false,
            vec![
                (start(), JobState::Running, 0),
                (TreeEventKind::CancelRoot, JobState::Cancelled, 1),
            ],
        ),
        (
            false,
            true,
            vec![
                (start(), JobState::Running, 0),
                (TreeEventKind::CancelRoot, JobState::CleanupReady, 0),
                (TreeEventKind::CleanupDone, JobState::Cancelled, 1),
            ],
        ),
    ] {
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn(has_commit, has_cleanup, inbound_queue_sender).await;
        for (kind, state, num_terminations) in events {
            let reply = reply(tree.submit(kind)).await;
            assert!(
                matches!(reply, Ok(TreeEventOutcome::Applied(actual)) if actual == state),
                "an event that should lead to {state} gave {reply:?}"
            );
            assert_eq!(
                inbound_queue_receiver
                    .try_drain(0, 0, usize::MAX)?
                    .terminated_job_ids,
                vec![ROOT_ID; num_terminations],
                "the terminations announced on reaching {state}"
            );
        }
        tree.wait_for_exit().await;
        assert_eq!(
            inbound_queue_receiver
                .try_drain(0, 0, usize::MAX)?
                .terminated_job_ids,
            []
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_rejected_payload_poisons_the_tree_with_or_without_a_registration() -> anyhow::Result<()>
{
    for children in [Vec::new(), create_test_prepared_children(1).await] {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;
        tree.db.inject_write_error(payload_rejected());

        let event_reply = reply(tree.submit(registration(children))).await;
        assert!(
            matches!(
                event_reply,
                Err(CacheError::Internal(InternalError::TreePoisoned))
            ),
            "a rejected payload of a round gave {event_reply:?}"
        );
        assert!(
            tree.db.parents.is_empty(),
            "a rejected payload should insert no child"
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
    }
    Ok(())
}

#[tokio::test]
async fn a_transient_error_of_a_registration_poisons_the_tree() -> anyhow::Result<()> {
    let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
    reply(tree.submit(start())).await?;
    tree.db
        .inject_write_error(DbError::Sql(sqlx::Error::PoolTimedOut));

    let children = create_test_prepared_children(1).await;
    let registration = reply(tree.submit(registration(children))).await;
    assert!(
        matches!(
            registration,
            Err(CacheError::Internal(InternalError::TreePoisoned))
        ),
        "a transient error of a registration gave {registration:?}"
    );
    assert!(
        tree.db.parents.is_empty(),
        "a failed write should insert no child"
    );
    tree.wait_for_exit().await;
    assert!(tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn a_failed_child_id_allocation_poisons_the_tree_before_any_write() -> anyhow::Result<()> {
    for error in [
        DbError::Sql(sqlx::Error::PoolTimedOut),
        DbError::Fenced {
            current: 1,
            newer: 2,
        },
    ] {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;
        let error_message = error.to_string();
        tree.db.inject_reservation_error(error);

        let children = create_test_prepared_children(2).await;
        let registration = reply(tree.submit(registration(children))).await;
        assert!(
            matches!(
                registration,
                Err(CacheError::Internal(InternalError::TreePoisoned))
            ),
            "a registration whose ID allocation fails with {error_message} gave {registration:?}"
        );
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running),
            "a round whose ID allocation fails with {error_message} should write nothing"
        );
        assert!(
            tree.db.parents.is_empty(),
            "a round whose ID allocation fails with {error_message} should insert no child"
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
    }
    Ok(())
}

#[tokio::test]
async fn a_failed_open_of_the_rounds_transaction_poisons_the_tree_after_any_early_publication()
-> anyhow::Result<()> {
    const NUM_CHILDREN: usize = 2;
    for early_publication in [false, true] {
        for error in [
            DbError::Sql(sqlx::Error::PoolTimedOut),
            DbError::Fenced {
                current: 1,
                newer: 2,
            },
        ] {
            let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
            let tree = TestTree::spawn_with_job_creation(
                false,
                false,
                inbound_queue_sender,
                JobCreationConfig { early_publication },
            )
            .await;
            reply(tree.submit(start())).await?;
            inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
            let error_message = error.to_string();
            tree.db.inject_open_error(error);
            let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
                .take(NUM_CHILDREN)
                .map(JobId::from)
                .collect();

            let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
            let registration = reply(tree.submit(registration(children))).await;
            assert!(
                matches!(
                    registration,
                    Err(CacheError::Internal(InternalError::TreePoisoned))
                ),
                "a registration whose transaction fails to open with {error_message} gave \
                 {registration:?}"
            );
            assert!(
                tree.db.next_job_id.load(Ordering::Relaxed) > MOCK_FIRST_JOB_ID,
                "a round should allocate its child job IDs before it opens its transaction"
            );
            tree.wait_for_exit().await;
            assert!(tree.shutdown_handle.is_fatal());
            assert_eq!(
                tree.db.states.get(&ROOT_ID).map(|state| *state),
                Some(JobState::Running),
                "a round whose transaction fails to open with {error_message} should write nothing"
            );
            assert!(
                tree.db.parents.is_empty(),
                "a round whose transaction fails to open with {error_message} should insert no \
                 child"
            );
            let (expected_cached_children, expected_published_children) = if early_publication {
                (
                    child_ids
                        .iter()
                        .map(|child_id| (*child_id, Visibility::Provisional))
                        .collect(),
                    tree.first_task_entries(&child_ids),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            assert_eq!(
                tree.cached_jobs().await,
                std::iter::once((ROOT_ID, Visibility::Committed))
                    .chain(expected_cached_children)
                    .collect::<Vec<_>>(),
                "a round whose transaction fails to open with {error_message} should cache its \
                 children exactly with early publication"
            );
            assert_eq!(
                inbound_queue_receiver
                    .recv_tasks(NUM_CHILDREN + 1, Duration::ZERO)
                    .await?,
                expected_published_children,
                "a round whose transaction fails to open with {error_message} should publish its \
                 children exactly with early publication"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_round_with_early_publication_publishes_its_children_while_its_transaction_opens()
-> anyhow::Result<()> {
    const NUM_CHILDREN: usize = 2;
    let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
    let tree = TestTree::spawn_with_job_creation(
        false,
        false,
        inbound_queue_sender,
        JobCreationConfig {
            early_publication: true,
        },
    )
    .await;
    reply(tree.submit(start())).await?;
    inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
    let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
        .take(NUM_CHILDREN)
        .map(JobId::from)
        .collect();

    let mut open_pause = tree.db.pause_next(MockDbCall::OpenTreeTransition);
    let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
    let registration = tree.submit(registration(children));
    tokio::pin!(registration);
    open_pause.reached().await;
    assert_eq!(
        inbound_queue_receiver
            .recv_tasks(NUM_CHILDREN, TIMEOUT)
            .await?,
        tree.first_task_entries(&child_ids),
        "the children should be published while their round's transaction opens"
    );
    assert!(
        tree.db.parents.is_empty(),
        "a child should have no row while its round's transaction opens"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), &mut registration)
            .await
            .is_err(),
        "a registration should not be answered before its round's transaction opens"
    );
    open_pause.release();

    let registration = reply(registration).await;
    assert!(
        matches!(
            registration,
            Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
        ),
        "a registration published while its transaction opened gave {registration:?}"
    );
    assert_eq!(tree.db.parents.len(), NUM_CHILDREN);
    tree.shutdown_handle.shut_down_gracefully();
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[tokio::test]
async fn a_round_with_early_publication_caches_each_child_before_sending_its_ready_tasks()
-> anyhow::Result<()> {
    const NUM_CHILDREN: usize = 3;
    let (inner, inbound_queue_receiver) = create_inbound_queue();
    let (sent_jobs_sender, mut sent_jobs_receiver) = mpsc::unbounded_channel();
    let inbound_queue_sender = CacheObservingInboundQueueSender {
        job_cache: Arc::new(OnceLock::new()),
        sent_jobs: sent_jobs_sender,
        inner,
    };
    let tree = TestTree::spawn_with_job_creation(
        false,
        false,
        inbound_queue_sender.clone(),
        JobCreationConfig {
            early_publication: true,
        },
    )
    .await;
    assert!(
        inbound_queue_sender
            .job_cache
            .set(tree.job_cache.clone())
            .is_ok(),
        "the test should set the job cache once"
    );
    reply(tree.submit(start())).await?;
    inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
    let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
        .take(NUM_CHILDREN)
        .map(JobId::from)
        .collect();

    let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
    let registration = reply(tree.submit(registration(children))).await;
    assert!(
        matches!(
            registration,
            Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
        ),
        "a registration with early publication gave {registration:?}"
    );
    assert_eq!(
        inbound_queue_receiver
            .recv_tasks(NUM_CHILDREN, TIMEOUT)
            .await?,
        tree.first_task_entries(&child_ids)
    );
    let mut sent_jobs = Vec::new();
    while let Ok(sent_job) = sent_jobs_receiver.try_recv() {
        sent_jobs.push(sent_job);
    }
    assert_eq!(
        sent_jobs,
        std::iter::once((ROOT_ID, Some(Visibility::Committed)))
            .chain(
                child_ids
                    .iter()
                    .map(|child_id| (*child_id, Some(Visibility::Provisional)))
            )
            .collect::<Vec<_>>(),
        "each child should be cached as provisional before its ready tasks are sent"
    );

    tree.shutdown_handle.shut_down_gracefully();
    tree.wait_for_exit().await;
    assert!(!tree.shutdown_handle.is_fatal());
    Ok(())
}

#[cfg(feature = "test-hooks")]
mod hooked {
    use super::*;
    use crate::state::JobLookup;
    use crate::state::test_utils::MOCK_MAX_ROW_PAYLOAD;
    use crate::state::test_utils::create_test_incompressible_prepared_child;
    use crate::state::tree_committer::test_utils::join_reply;
    use crate::test_hooks::HookAction;
    use crate::test_hooks::HookCount;
    use crate::test_hooks::HookFilter;
    use crate::test_hooks::HookPoint;

    /// An inbound queue sender that panics on every send.
    #[derive(Clone)]
    struct PanickingInboundQueueSender;

    #[async_trait::async_trait]
    impl InboundQueueSender for PanickingInboundQueueSender {
        async fn send_task_ready(
            &self,
            _resource_group_id: ResourceGroupId,
            _job_id: JobId,
            _task_indices: Vec<TaskIndex>,
        ) -> Result<(), InternalError> {
            panic!("the test's inbound queue sender should panic on a send");
        }

        async fn send_commit_ready(
            &self,
            _resource_group_id: ResourceGroupId,
            _job_id: JobId,
        ) -> Result<(), InternalError> {
            panic!("the test's inbound queue sender should panic on a send");
        }

        async fn send_cleanup_ready(
            &self,
            _resource_group_id: ResourceGroupId,
            _job_id: JobId,
        ) -> Result<(), InternalError> {
            panic!("the test's inbound queue sender should panic on a send");
        }
    }

    #[tokio::test]
    async fn committer_exits_once_its_tree_is_quiescent_and_answers_waiting_events_untracked()
    -> anyhow::Result<()> {
        let mut tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        let start = reply(tree.submit(start())).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "a start gave {start:?}"
        );

        let pause = tree.arm_pause(HookPoint::CommitterRoundAfterDbWrite);
        let regular_tasks_done = tree.submit(regular_tasks_done());
        pause.reached(1, TIMEOUT).await?;
        let commit_done = tree.submit(TreeEventKind::CommitDone);
        let cancel = tree.submit(TreeEventKind::CancelRoot);
        pause.release();

        let regular_tasks_done = reply(regular_tasks_done).await;
        assert!(
            matches!(
                regular_tasks_done,
                Ok(TreeEventOutcome::Applied(JobState::Succeeded))
            ),
            "the regular tasks being done gave {regular_tasks_done:?}"
        );
        for reply in [reply(commit_done).await, reply(cancel).await] {
            assert!(
                matches!(reply, Ok(TreeEventOutcome::Untracked)),
                "an event waiting when the tree became quiescent gave {reply:?}"
            );
        }
        assert_eq!(tree.gc_receiver.try_recv(), Ok(ROOT_ID));
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_cancelled());
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_round_of_stale_events_writes_nothing_to_the_database() -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        let write_pause = tree.hooks.arm(
            HookPoint::CommitterRoundAfterDbWrite,
            HookFilter::default(),
            HookAction::Pause,
            HookCount::Once,
        );

        let commit_done = reply(tree.submit(TreeEventKind::CommitDone)).await;
        assert!(
            matches!(
                commit_done,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobNoLongerCommitReady
                ))
            ),
            "a commit of a ready job gave {commit_done:?}"
        );
        assert_eq!(write_pause.hits(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_finishes_the_round_in_flight_and_answers_waiting_events_with_stopping()
    -> anyhow::Result<()> {
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn(false, false, inbound_queue_sender).await;
        let pause = tree.arm_pause(HookPoint::CommitterRoundAfterDbWrite);
        let start = tree.submit(start());
        tokio::pin!(start);
        pause.reached(1, TIMEOUT).await?;

        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        assert_eq!(tree.jcb.state().await, JobState::Ready);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut start)
                .await
                .is_err(),
            "a start should not be answered before its apply"
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
            []
        );

        let cancel = tree.submit(TreeEventKind::CancelRoot);
        tree.shutdown_handle.shut_down_gracefully();

        let start = reply(start).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "the start in flight gave {start:?}"
        );
        let cancel = reply(cancel).await;
        assert!(
            matches!(cancel, Err(CacheError::ServiceStopping)),
            "a cancel waiting during a shutdown gave {cancel:?}"
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?,
            [InboundQueueEntry {
                resource_group_id: tree.owner_id,
                job_id: ROOT_ID,
                task_kind: 0,
            }]
        );
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        assert_eq!(tree.jcb.state().await, JobState::Running);
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_panic_in_a_round_poisons_the_service_even_during_a_graceful_shutdown()
    -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, false, PanickingInboundQueueSender).await;
        let pause = tree.arm_pause(HookPoint::CommitterRoundAfterDbWrite);
        let start = tree.submit(start());
        pause.reached(1, TIMEOUT).await?;
        let cancel = tree.submit(TreeEventKind::CancelRoot);
        tree.shutdown_handle.shut_down_gracefully();

        let start = reply(start).await;
        assert!(
            matches!(start, Ok(TreeEventOutcome::Applied(JobState::Running))),
            "a start whose publish panics gave {start:?}"
        );
        let cancel = reply(cancel).await;
        assert!(
            matches!(
                cancel,
                Err(CacheError::Internal(InternalError::TreePoisoned))
            ),
            "a cancel waiting when the committer panicked gave {cancel:?}"
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn two_failures_of_one_job_in_one_round_fail_it_once() -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;

        let reply_join_handles = tree
            .submit_in_one_round(vec![failure("first"), failure("second")])
            .await;
        let [first_join_handle, second_join_handle] =
            <[_; 2]>::try_from(reply_join_handles).expect("two events were submitted");
        let first = join_reply(first_join_handle).await;
        assert!(
            matches!(first, Ok(TreeEventOutcome::Applied(JobState::Failed))),
            "the first failure gave {first:?}"
        );
        let second = join_reply(second_join_handle).await;
        assert!(
            matches!(
                second,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobAlreadyTerminated(JobState::Failed)
                ))
            ),
            "the second failure of the round gave {second:?}"
        );
        assert_eq!(
            tree.db.errors.get(&ROOT_ID).as_deref(),
            Some(&"first".to_owned())
        );
        assert_eq!(tree.jcb.state().await, JobState::Failed);
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_cancel_is_planned_before_a_failure_that_arrived_first() -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, true, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;

        let reply_join_handles = tree
            .submit_in_one_round(vec![failure("boom"), TreeEventKind::CancelRoot])
            .await;
        let [failure_join_handle, cancel_join_handle] =
            <[_; 2]>::try_from(reply_join_handles).expect("two events were submitted");
        let failure = join_reply(failure_join_handle).await;
        assert!(
            matches!(
                failure,
                Ok(TreeEventOutcome::Stale(StaleStateError::JobNoLongerRunning))
            ),
            "a failure that arrived before the round's cancel gave {failure:?}"
        );
        let cancel = join_reply(cancel_join_handle).await;
        assert!(
            matches!(
                cancel,
                Ok(TreeEventOutcome::Applied(JobState::CleanupReady))
            ),
            "a cancel gave {cancel:?}"
        );
        assert!(
            !tree.db.errors.contains_key(&ROOT_ID),
            "a stale failure should store no error"
        );
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::CleanupReady)
        );
        assert_eq!(tree.jcb.state().await, JobState::CleanupReady);
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn an_event_that_would_change_a_job_twice_in_one_round_poisons_the_service()
    -> anyhow::Result<()> {
        let tree = TestTree::spawn(false, true, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;

        let reply_join_handles = tree
            .submit_in_one_round(vec![TreeEventKind::CleanupDone, TreeEventKind::CancelRoot])
            .await;
        for reply_join_handle in reply_join_handles {
            let reply = join_reply(reply_join_handle).await;
            assert!(
                matches!(
                    reply,
                    Err(CacheError::Internal(InternalError::TreePoisoned))
                ),
                "an event of a round that would change its job twice gave {reply:?}"
            );
        }
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_round_with_early_publication_caches_and_publishes_its_children_before_its_write()
    -> anyhow::Result<()> {
        const NUM_CHILDREN: usize = 3;
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn_with_job_creation(
            false,
            false,
            inbound_queue_sender,
            JobCreationConfig {
                early_publication: true,
            },
        )
        .await;
        reply(tree.submit(start())).await?;
        inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
        let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
            .take(NUM_CHILDREN)
            .map(JobId::from)
            .collect();
        let first_child_id = JobId::from(MOCK_FIRST_JOB_ID);

        let publication_pause = tree.arm_pause(HookPoint::CommitterRoundAfterEarlyPublication);
        let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
        let registration = tree.submit(registration(children));
        tokio::pin!(registration);
        publication_pause.reached(1, TIMEOUT).await?;

        assert_eq!(
            inbound_queue_receiver
                .recv_tasks(NUM_CHILDREN, TIMEOUT)
                .await?,
            tree.first_task_entries(&child_ids)
        );
        for child_id in &child_ids {
            assert!(
                matches!(
                    tree.job_cache.get_visible(*child_id).await,
                    JobLookup::Provisional
                ),
                "a child published before its write should be cached as provisional"
            );
        }
        assert!(
            tree.db.parents.is_empty(),
            "a child should have no row before its round's write"
        );
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        assert_eq!(tree.jcb.state().await, JobState::Running);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut registration)
                .await
                .is_err(),
            "a registration should not be answered before its write"
        );
        let child_completion = tree.control_block.submit(TreeEvent {
            job_id: first_child_id,
            kind: regular_tasks_done(),
        });
        publication_pause.release();

        let registration = reply(registration).await;
        assert!(
            matches!(
                registration,
                Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
            ),
            "a registration with early publication gave {registration:?}"
        );
        let child_completion = reply(child_completion).await;
        assert!(
            matches!(
                child_completion,
                Ok(TreeEventOutcome::Applied(JobState::Succeeded))
            ),
            "a child's completion submitted during its creating round gave {child_completion:?}"
        );
        assert_eq!(
            tree.cached_jobs().await,
            std::iter::once(ROOT_ID)
                .chain(child_ids.iter().copied())
                .map(|job_id| (job_id, Visibility::Committed))
                .collect::<Vec<_>>()
        );
        for child_id in &child_ids {
            assert_eq!(
                tree.db.parents.get(child_id).map(|parent_id| *parent_id),
                Some(ROOT_ID),
                "the child {child_id:?} should have a row under the root"
            );
        }
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
            [],
            "each child's ready tasks should be published once"
        );

        tree.shutdown_handle.shut_down_gracefully();
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_rounds_write_waits_for_its_open_and_its_early_publication() -> anyhow::Result<()> {
        for early_publication in [false, true] {
            let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
            let tree = TestTree::spawn_with_job_creation(
                false,
                false,
                inbound_queue_sender,
                JobCreationConfig { early_publication },
            )
            .await;
            reply(tree.submit(start())).await?;
            inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;

            let mut open_pause = tree.db.pause_next(MockDbCall::OpenTreeTransition);
            let publication_pause = tree.arm_pause(HookPoint::CommitterRoundAfterEarlyPublication);
            let write_pause = tree.arm_pause(HookPoint::CommitterRoundBeforeDbWrite);
            let registration = tree.submit(registration(create_test_prepared_children(2).await));
            tokio::pin!(registration);
            open_pause.reached().await;
            if early_publication {
                publication_pause.reached(1, TIMEOUT).await?;
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(50), write_pause.reached(1, TIMEOUT))
                    .await
                    .is_err(),
                "with early publication {early_publication}, the write should wait for its open"
            );
            assert_eq!(
                write_pause.hits(),
                0,
                "with early publication {early_publication}, the write should wait for its open"
            );
            open_pause.release();
            if early_publication {
                assert!(
                    tokio::time::timeout(
                        Duration::from_millis(50),
                        write_pause.reached(1, TIMEOUT)
                    )
                    .await
                    .is_err(),
                    "the write should wait for its early publication"
                );
                publication_pause.release();
            }
            write_pause.reached(1, TIMEOUT).await?;
            assert!(
                tree.db.parents.is_empty(),
                "nothing should be written before the write's hook"
            );
            write_pause.release();

            let registration = reply(registration).await;
            assert!(
                matches!(
                    registration,
                    Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
                ),
                "with early publication {early_publication}, a registration gave {registration:?}"
            );
            assert_eq!(
                publication_pause.hits(),
                usize::from(early_publication),
                "the publication hook should fire exactly with early publication"
            );
            tree.shutdown_handle.shut_down_gracefully();
            tree.wait_for_exit().await;
            assert!(!tree.shutdown_handle.is_fatal());
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_round_without_early_publication_caches_and_publishes_its_children_after_its_write()
    -> anyhow::Result<()> {
        const NUM_CHILDREN: usize = 2;
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn(false, false, inbound_queue_sender).await;
        reply(tree.submit(start())).await?;
        inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
        let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
            .take(NUM_CHILDREN)
            .map(JobId::from)
            .collect();

        let publication_hook = tree.hooks.arm(
            HookPoint::CommitterRoundAfterEarlyPublication,
            HookFilter::default(),
            HookAction::Pause,
            HookCount::Once,
        );
        let write_pause = tree.arm_pause(HookPoint::CommitterRoundAfterDbWrite);
        let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
        let registration = tree.submit(registration(children));
        write_pause.reached(1, TIMEOUT).await?;

        assert_eq!(
            tree.db.parents.len(),
            NUM_CHILDREN,
            "the round should have written its children"
        );
        assert_eq!(
            tree.cached_jobs().await,
            [(ROOT_ID, Visibility::Committed)],
            "a child should not be cached before its round's write returns"
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
            [],
            "a child's ready tasks should not be published before its round's write returns"
        );
        write_pause.release();

        let registration = reply(registration).await;
        assert!(
            matches!(
                registration,
                Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
            ),
            "a registration without early publication gave {registration:?}"
        );
        assert_eq!(
            tree.cached_jobs().await,
            std::iter::once(ROOT_ID)
                .chain(child_ids.iter().copied())
                .map(|job_id| (job_id, Visibility::Committed))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            inbound_queue_receiver
                .recv_tasks(NUM_CHILDREN, TIMEOUT)
                .await?,
            tree.first_task_entries(&child_ids)
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
            [],
            "each child's ready tasks should be published once"
        );
        assert_eq!(publication_hook.hits(), 0);

        tree.shutdown_handle.shut_down_gracefully();
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_write_error_after_early_publication_poisons_the_tree_and_retracts_nothing()
    -> anyhow::Result<()> {
        const NUM_CHILDREN: usize = 2;
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let tree = TestTree::spawn_with_job_creation(
            false,
            false,
            inbound_queue_sender,
            JobCreationConfig {
                early_publication: true,
            },
        )
        .await;
        reply(tree.submit(start())).await?;
        inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
        let child_ids: Vec<JobId> = (MOCK_FIRST_JOB_ID..)
            .take(NUM_CHILDREN)
            .map(JobId::from)
            .collect();
        tree.db
            .inject_write_error(DbError::Sql(sqlx::Error::PoolTimedOut));

        let publication_pause = tree.arm_pause(HookPoint::CommitterRoundAfterEarlyPublication);
        let children = create_test_prepared_children(u8::try_from(NUM_CHILDREN)?).await;
        let registration = tree.submit(registration(children));
        publication_pause.reached(1, TIMEOUT).await?;
        let cancel = tree.submit(TreeEventKind::CancelRoot);
        publication_pause.release();

        for event_reply in [reply(registration).await, reply(cancel).await] {
            assert!(
                matches!(
                    event_reply,
                    Err(CacheError::Internal(InternalError::TreePoisoned))
                ),
                "an event of a round whose write fails after early publication gave \
                 {event_reply:?}"
            );
        }
        tree.wait_for_exit().await;
        assert!(tree.shutdown_handle.is_fatal());
        assert!(
            tree.db.parents.is_empty(),
            "a failed write should insert no child"
        );
        assert_eq!(
            tree.db.states.get(&ROOT_ID).map(|state| *state),
            Some(JobState::Running)
        );
        assert_eq!(
            tree.cached_jobs().await,
            std::iter::once((ROOT_ID, Visibility::Committed))
                .chain(
                    child_ids
                        .iter()
                        .map(|child_id| (*child_id, Visibility::Provisional))
                )
                .collect::<Vec<_>>()
        );
        assert_eq!(
            inbound_queue_receiver
                .recv_tasks(NUM_CHILDREN + 1, Duration::ZERO)
                .await?,
            tree.first_task_entries(&child_ids)
        );
        Ok(())
    }

    #[tokio::test]
    async fn two_parents_register_their_children_in_one_round() -> anyhow::Result<()> {
        for early_publication in [false, true] {
            let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
            let tree = TestTree::spawn_with_job_creation(
                false,
                false,
                inbound_queue_sender,
                JobCreationConfig { early_publication },
            )
            .await;
            let parent_ids = tree
                .start_and_register_children(create_test_prepared_children(2).await)
                .await;
            let [first_parent_id, second_parent_id] =
                <[JobId; 2]>::try_from(parent_ids).expect("the root should have two children");
            inbound_queue_receiver.recv_tasks(3, TIMEOUT).await?;

            let write_hook = tree.hooks.arm(
                HookPoint::CommitterRoundAfterDbWrite,
                HookFilter::job(first_parent_id),
                HookAction::Pause,
                HookCount::Once,
            );
            write_hook.release();
            let reply_join_handles = tree
                .submit_events_in_one_round(vec![
                    TreeEvent {
                        job_id: first_parent_id,
                        kind: registration(create_test_prepared_children(1).await),
                    },
                    TreeEvent {
                        job_id: second_parent_id,
                        kind: registration(create_test_prepared_children(2).await),
                    },
                ])
                .await;
            for reply_join_handle in reply_join_handles {
                let registration = join_reply(reply_join_handle).await;
                assert!(
                    matches!(
                        registration,
                        Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
                    ),
                    "a registration of a round with two registrations gave {registration:?}"
                );
            }
            assert_eq!(
                write_hook.last_context().map(|context| context.job_ids),
                Some(vec![first_parent_id, second_parent_id])
            );
            for parent_id in [first_parent_id, second_parent_id] {
                assert_eq!(
                    tree.db.states.get(&parent_id).map(|state| *state),
                    Some(JobState::BlockingOnChildren)
                );
                let parent = tree
                    .job_cache
                    .get(parent_id)
                    .await
                    .expect("a registering parent should be cached");
                assert_eq!(parent.state().await, JobState::BlockingOnChildren);
            }

            let grandchild_ids: Vec<JobId> = (second_parent_id.get() + 1..)
                .take(3)
                .map(JobId::from)
                .collect();
            assert_eq!(tree.db.parents.len(), 5);
            for (grandchild_id, parent_id) in
                grandchild_ids
                    .iter()
                    .zip([first_parent_id, second_parent_id, second_parent_id])
            {
                tree.assert_running_child(*grandchild_id, parent_id, 2)
                    .await;
            }
            assert_eq!(
                inbound_queue_receiver.recv_tasks(3, TIMEOUT).await?,
                grandchild_ids
                    .iter()
                    .map(|grandchild_id| InboundQueueEntry {
                        resource_group_id: tree.owner_id,
                        job_id: *grandchild_id,
                        task_kind: 0,
                    })
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
                []
            );

            tree.shutdown_handle.shut_down_gracefully();
            tree.wait_for_exit().await;
            assert!(!tree.shutdown_handle.is_fatal());
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_completion_rolled_back_with_a_rejected_registration_is_planned_again()
    -> anyhow::Result<()> {
        let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
        let mut tree = TestTree::spawn(false, false, inbound_queue_sender).await;
        let child_ids = tree
            .start_and_register_children(create_test_prepared_children(2).await)
            .await;
        let [registering_child_id, completing_child_id] =
            <[JobId; 2]>::try_from(child_ids).expect("the root should have two children");
        inbound_queue_receiver.recv_tasks(3, TIMEOUT).await?;

        let oversized_child = create_test_incompressible_prepared_child(MOCK_MAX_ROW_PAYLOAD).await;
        let expected_message = DbError::ChildTooLarge {
            parent_id: registering_child_id,
            size: oversized_child.submission().size(),
            limit: MOCK_MAX_ROW_PAYLOAD,
        }
        .to_string();
        let reply_join_handles = tree
            .submit_events_in_one_round(vec![
                TreeEvent {
                    job_id: registering_child_id,
                    kind: registration(vec![oversized_child]),
                },
                TreeEvent {
                    job_id: completing_child_id,
                    kind: regular_tasks_done(),
                },
            ])
            .await;
        let [registration_join_handle, completion_join_handle] =
            <[_; 2]>::try_from(reply_join_handles).expect("two events were submitted");
        let registration = join_reply(registration_join_handle).await;
        assert!(
            matches!(
                registration,
                Ok(TreeEventOutcome::Applied(JobState::Failed))
            ),
            "a registration of a child too large gave {registration:?}"
        );
        let completion = join_reply(completion_join_handle).await;
        assert!(
            matches!(
                completion,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobAlreadyTerminated(JobState::Cancelled)
                ))
            ),
            "a completion of the rolled-back round gave {completion:?}"
        );
        for (job_id, state, error) in [
            (
                ROOT_ID,
                JobState::Failed,
                Some(format!(
                    "descendant job {registering_child_id} failed: {expected_message}"
                )),
            ),
            (
                registering_child_id,
                JobState::Failed,
                Some(expected_message.clone()),
            ),
            (completing_child_id, JobState::Cancelled, None),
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
            !tree.db.outputs.contains_key(&completing_child_id),
            "the outputs of the rolled-back completion should not be stored"
        );
        assert_eq!(tree.db.parents.len(), 2, "no grandchild should be inserted");
        let mut terminated_job_ids = tree.receive_terminated_job_ids();
        terminated_job_ids.sort_unstable_by_key(JobId::get);
        assert_eq!(
            terminated_job_ids,
            [ROOT_ID, registering_child_id, completing_child_id]
        );
        assert_eq!(
            inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
            []
        );
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }

    #[tokio::test]
    async fn a_registration_of_a_child_too_large_fails_the_parent_in_the_next_round()
    -> anyhow::Result<()> {
        for early_publication in [false, true] {
            let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
            let mut tree = TestTree::spawn_with_job_creation(
                false,
                false,
                inbound_queue_sender,
                JobCreationConfig { early_publication },
            )
            .await;
            reply(tree.submit(start())).await?;
            inbound_queue_receiver.recv_tasks(1, TIMEOUT).await?;
            let publication_hook = tree.hooks.arm(
                HookPoint::CommitterRoundAfterEarlyPublication,
                HookFilter::default(),
                HookAction::Pause,
                HookCount::Once,
            );

            let oversized_child =
                create_test_incompressible_prepared_child(MOCK_MAX_ROW_PAYLOAD).await;
            let expected_message = DbError::ChildTooLarge {
                parent_id: ROOT_ID,
                size: oversized_child.submission().size(),
                limit: MOCK_MAX_ROW_PAYLOAD,
            }
            .to_string();
            let children = vec![create_test_prepared_child(0).await, oversized_child];
            let reply_join_handles = tree
                .submit_in_one_round(vec![registration(children), start()])
                .await;
            let [registration_join_handle, start_join_handle] =
                <[_; 2]>::try_from(reply_join_handles).expect("two events were submitted");
            let registration = join_reply(registration_join_handle).await;
            assert!(
                matches!(
                    registration,
                    Ok(TreeEventOutcome::Applied(JobState::Failed))
                ),
                "a registration of a child too large gave {registration:?}"
            );
            let start = join_reply(start_join_handle).await;
            assert!(
                matches!(
                    start,
                    Ok(TreeEventOutcome::Stale(StaleStateError::JobAlreadyStarted))
                ),
                "a stale start of the round with a child too large gave {start:?}"
            );
            assert_eq!(
                tree.db.errors.get(&ROOT_ID).as_deref(),
                Some(&expected_message)
            );
            assert!(
                tree.db.parents.is_empty(),
                "a registration of a child too large should insert no child"
            );
            assert_eq!(
                tree.db.next_job_id.load(Ordering::Relaxed),
                MOCK_FIRST_JOB_ID,
                "a registration of a child too large should allocate no child job ID"
            );
            assert_eq!(
                tree.cached_jobs().await,
                [(ROOT_ID, Visibility::Committed)],
                "a registration of a child too large should cache no child"
            );
            assert_eq!(
                inbound_queue_receiver.recv_tasks(1, Duration::ZERO).await?,
                [],
                "a registration of a child too large should publish no child"
            );
            assert_eq!(publication_hook.hits(), 0);
            assert_eq!(tree.jcb.state().await, JobState::Failed);
            assert_eq!(tree.gc_receiver.try_recv(), Ok(ROOT_ID));
            tree.wait_for_exit().await;
            assert!(!tree.shutdown_handle.is_fatal());
        }
        Ok(())
    }

    #[tokio::test]
    async fn rejected_outputs_put_the_whole_round_back_and_fail_their_job_in_the_next_round()
    -> anyhow::Result<()> {
        let mut tree = TestTree::spawn(true, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;

        let outputs = vec![vec![0; usize::try_from(MOCK_MAX_ROW_PAYLOAD)? + 1]];
        let reply_join_handles = tree
            .submit_in_one_round(vec![
                TreeEventKind::RegularTasksDone {
                    outputs,
                    children: Vec::new(),
                },
                regular_tasks_done(),
            ])
            .await;
        let [oversized_join_handle, stale_join_handle] =
            <[_; 2]>::try_from(reply_join_handles).expect("two events were submitted");
        let oversized = join_reply(oversized_join_handle).await;
        assert!(
            matches!(oversized, Ok(TreeEventOutcome::Applied(JobState::Failed))),
            "outputs too large for the database gave {oversized:?}"
        );
        let stale = join_reply(stale_join_handle).await;
        assert!(
            matches!(
                stale,
                Ok(TreeEventOutcome::Stale(
                    StaleStateError::JobAlreadyTerminated(JobState::Failed)
                ))
            ),
            "a stale completion of the round that the database rejected gave {stale:?}"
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
    async fn a_round_applies_its_changes_to_the_cache_deepest_first_and_the_root_last()
    -> anyhow::Result<()> {
        let [leaf_child_id, blocking_child_id, grandchild_id] = [
            MOCK_FIRST_JOB_ID,
            MOCK_FIRST_JOB_ID + 1,
            MOCK_FIRST_JOB_ID + 2,
        ]
        .map(JobId::from);
        let mut tree = TestTree::spawn(false, false, MockInboundQueueSender).await;
        reply(tree.submit(start())).await?;
        reply(tree.submit(registration(create_test_prepared_children(2).await))).await?;
        let registration_reply = reply(tree.control_block.submit(TreeEvent {
            job_id: blocking_child_id,
            kind: registration(create_test_prepared_children(1).await),
        }))
        .await;
        assert!(
            matches!(
                registration_reply,
                Ok(TreeEventOutcome::Applied(JobState::BlockingOnChildren))
            ),
            "a child's registration gave {registration_reply:?}"
        );

        let reply_join_handles = tree
            .submit_events_in_one_round(
                [leaf_child_id, grandchild_id]
                    .into_iter()
                    .map(|job_id| TreeEvent {
                        job_id,
                        kind: regular_tasks_done(),
                    })
                    .collect(),
            )
            .await;
        for reply_join_handle in reply_join_handles {
            let success_reply = join_reply(reply_join_handle).await;
            assert!(
                matches!(
                    success_reply,
                    Ok(TreeEventOutcome::Applied(JobState::Succeeded))
                ),
                "a success of the round gave {success_reply:?}"
            );
        }
        assert_eq!(
            tree.receive_terminated_job_ids(),
            [grandchild_id, leaf_child_id, blocking_child_id, ROOT_ID]
        );
        assert_eq!(tree.jcb.state().await, JobState::Succeeded);
        tree.wait_for_exit().await;
        assert!(!tree.shutdown_handle.is_fatal());
        Ok(())
    }
}
