//! Unit tests for the inbound polls of the storage service state.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use rand::Rng;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_utils::config::Host;
use spider_utils::shutdown::ShutdownHandle;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::inbound_queue::InboundBatch;
use crate::inbound_queue::InboundQueueEntry;
use crate::inbound_queue::InboundQueueSender;
use crate::inbound_queue::InboundQueueSenderHandle;
use crate::inbound_queue::create_inbound_queue;
use crate::job_submission::compress_job_inputs;
use crate::job_submission::compress_task_graph;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocatorConfig;
use crate::state::StorageServerError;
use crate::state::service::ServiceState;
use crate::state::service::ServiceStateParams;
use crate::state::test_utils::MockDbConnector;
use crate::state::test_utils::MockTaskInstancePoolConnector;
use crate::state::test_utils::create_test_task_graph_input_with_num_inputs;
use crate::state::test_utils::create_test_task_graph_with_independent_tasks;
use crate::test_hooks::TestHooks;

type TestService =
    ServiceState<InboundQueueSenderHandle, MockDbConnector, MockTaskInstancePoolConnector>;

type PollResult = Result<Arc<InboundBatch>, StorageServerError>;

const SESSION_ID: SessionId = 7;

const SCHEDULER_ID: SchedulerId = SchedulerId::from(5);

const RESOURCE_GROUP_ID: ResourceGroupId = ResourceGroupId::from(11);

const JOB_ID: JobId = JobId::from(13);

const NO_WAIT: Duration = Duration::ZERO;

/// Longer than [`TIMEOUT`], so that a poll that sits out its wait fails its test.
const LONG_WAIT: Duration = Duration::from_secs(60);

const TIMEOUT: Duration = Duration::from_secs(5);

#[tokio::test]
async fn a_parked_poll_returns_on_the_first_entry_of_each_lane() -> anyhow::Result<()> {
    let (service, sender) = create_service();

    let poll = park_poll(&service, SCHEDULER_ID, 0).await;
    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![3])
        .await?;
    assert_eq!(
        *join(poll).await?,
        InboundBatch {
            seq: 1,
            terminated_job_ids: vec![],
            control_tasks: Vec::new(),
            tasks: vec![entry(TaskId::Index(3))],
        }
    );

    let poll = park_poll(&service, SCHEDULER_ID, 1).await;
    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    assert_eq!(
        *join(poll).await?,
        InboundBatch {
            seq: 2,
            terminated_job_ids: vec![],
            control_tasks: Vec::new(),
            tasks: vec![entry(TaskId::Commit)],
        }
    );

    let poll = park_poll(&service, SCHEDULER_ID, 2).await;
    sender.send_cleanup_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    assert_eq!(
        *join(poll).await?,
        InboundBatch {
            seq: 3,
            terminated_job_ids: vec![],
            control_tasks: Vec::new(),
            tasks: vec![entry(TaskId::Cleanup)],
        }
    );

    let poll = park_poll(&service, SCHEDULER_ID, 3).await;
    sender.send_job_terminated(JOB_ID).await?;
    assert_eq!(
        *join(poll).await?,
        InboundBatch {
            seq: 4,
            terminated_job_ids: vec![JOB_ID],
            control_tasks: Vec::new(),
            tasks: vec![],
        }
    );
    Ok(())
}

#[tokio::test]
async fn a_poll_is_empty_after_its_wait_even_if_entries_it_has_no_room_for_keep_arriving()
-> anyhow::Result<()> {
    const WAIT: Duration = Duration::from_millis(50);

    let (service, sender) = create_service();
    for is_sending in [false, true] {
        let producer = tokio::spawn({
            let sender = sender.clone();
            async move {
                if !is_sending {
                    return;
                }
                loop {
                    sender
                        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![0])
                        .await
                        .expect("the inbound queue should be open");
                    tokio::task::yield_now().await;
                }
            }
        });
        let start = Instant::now();
        let batch = tokio::time::timeout(
            TIMEOUT,
            service.poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 0, WAIT),
        )
        .await??;
        let elapsed = start.elapsed();
        producer.abort();
        assert_eq!(*batch, InboundBatch::default());
        assert!(elapsed >= WAIT, "the poll returned after {elapsed:?}");
    }
    Ok(())
}

#[tokio::test]
async fn a_poll_with_an_unknown_session_returns_at_once_and_takes_nothing() -> anyhow::Result<()> {
    let (service, sender) = create_service();
    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;

    let batch = tokio::time::timeout(
        TIMEOUT,
        service.poll_inbound(SCHEDULER_ID, SESSION_ID - 1, 0, 8, LONG_WAIT),
    )
    .await??;
    assert_eq!(*batch, InboundBatch::default());

    let batch = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(batch.tasks, [entry(TaskId::Commit)]);
    Ok(())
}

#[tokio::test]
async fn a_shutdown_ends_a_parked_poll_with_an_empty_batch() -> anyhow::Result<()> {
    let (service, _sender) = create_service();
    let poll = park_poll(&service, SCHEDULER_ID, 0).await;
    service.inner.shutdown_handle.shut_down_gracefully();
    assert_eq!(*join(poll).await?, InboundBatch::default());
    Ok(())
}

#[tokio::test]
async fn a_poll_dropped_while_waiting_loses_no_entry() -> anyhow::Result<()> {
    let (service, sender) = create_service();
    let poll = park_poll(&service, SCHEDULER_ID, 0).await;
    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![0, 1])
        .await?;
    poll.abort();
    assert!(
        poll.await.is_err_and(|error| error.is_cancelled()),
        "the poll should be dropped before it runs again"
    );

    let batch = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(
        batch.tasks,
        [entry(TaskId::Index(0)), entry(TaskId::Index(1))]
    );
    Ok(())
}

#[tokio::test]
async fn an_unacknowledged_batch_is_returned_unchanged_until_it_is_acknowledged()
-> anyhow::Result<()> {
    let (service, sender) = create_service();
    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![0, 1])
        .await?;
    let lost = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(lost.seq, 1);
    assert_eq!(
        lost.tasks,
        [entry(TaskId::Index(0)), entry(TaskId::Index(1))]
    );

    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![2])
        .await?;
    sender.send_job_terminated(JOB_ID).await?;
    for max_ready in [8, 0] {
        let resent = service
            .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, max_ready, NO_WAIT)
            .await?;
        assert_eq!(resent, lost);
    }

    let next = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 1, 8, NO_WAIT)
        .await?;
    assert_eq!(
        *next,
        InboundBatch {
            seq: 2,
            terminated_job_ids: vec![JOB_ID],
            control_tasks: Vec::new(),
            tasks: vec![entry(TaskId::Index(2))],
        }
    );
    let empty = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 2, 8, NO_WAIT)
        .await?;
    assert_eq!(*empty, InboundBatch::default());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_task_is_received_once_when_polls_and_responses_are_dropped_at_random()
-> anyhow::Result<()> {
    const NUM_TASKS: usize = 20_000;
    const NUM_TASKS_PER_SEND: usize = 5;

    let (service, sender) = create_service();
    let producer = tokio::spawn(async move {
        for first in (0..NUM_TASKS).step_by(NUM_TASKS_PER_SEND) {
            sender
                .send_task_ready(
                    RESOURCE_GROUP_ID,
                    JOB_ID,
                    (first..first + NUM_TASKS_PER_SEND).collect(),
                )
                .await
                .expect("the inbound queue should be open");
            tokio::task::yield_now().await;
        }
    });

    let mut received = Vec::with_capacity(NUM_TASKS);
    let mut acked_seq = 0;
    let mut num_dropped_responses = 0;
    let mut num_dropped_polls = 0;
    tokio::time::timeout(Duration::from_secs(30), async {
        while received.len() < NUM_TASKS {
            let max_ready = rand::rng().random_range(1..64);
            let poll = tokio::spawn({
                let service = service.clone();
                async move {
                    service
                        .poll_inbound(SCHEDULER_ID, SESSION_ID, acked_seq, max_ready, LONG_WAIT)
                        .await
                }
            });
            let abort_handle = poll.abort_handle();
            if rand::rng().random_bool(0.3) {
                for _ in 0..rand::rng().random_range(0..4) {
                    tokio::task::yield_now().await;
                }
                abort_handle.abort();
            }
            let Ok(result) = poll.await else {
                num_dropped_polls += 1;
                continue;
            };
            let batch = result?;
            if rand::rng().random_bool(0.3) {
                num_dropped_responses += 1;
                continue;
            }
            assert_eq!(batch.seq, acked_seq + 1);
            acked_seq = batch.seq;
            received.extend(task_indices(&batch));
        }
        anyhow::Ok(())
    })
    .await??;
    producer.await?;
    assert_eq!(received, (0..NUM_TASKS).collect::<Vec<_>>());
    assert!(num_dropped_responses > 0);
    assert!(num_dropped_polls > 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entry_that_arrives_while_a_poll_begins_to_wait_wakes_it() -> anyhow::Result<()> {
    const NUM_ROUNDS: usize = 20_000;

    let (service, sender) = create_service();
    let (request_sender, mut request_receiver) = tokio::sync::mpsc::unbounded_channel();
    let producer = tokio::spawn(async move {
        while let Some(task_index) = request_receiver.recv().await {
            sender
                .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![task_index])
                .await
                .expect("the inbound queue should be open");
        }
    });
    for task_index in 0..NUM_ROUNDS {
        request_sender.send(task_index)?;
        let batch = tokio::time::timeout(
            TIMEOUT,
            service.poll_inbound(SCHEDULER_ID, SESSION_ID, task_index as u64, 8, LONG_WAIT),
        )
        .await??;
        assert_eq!(batch.tasks, [entry(TaskId::Index(task_index))]);
    }
    drop(request_sender);
    producer.await?;
    Ok(())
}

#[tokio::test]
async fn a_newer_poll_of_the_same_scheduler_supersedes_a_parked_one() -> anyhow::Result<()> {
    let (service, sender) = create_service();
    let first = park_poll(&service, SCHEDULER_ID, 0).await;
    let second = park_poll(&service, SCHEDULER_ID, 0).await;
    let result = join(first).await;
    assert!(
        matches!(result, Err(StorageServerError::InboundPollSuperseded)),
        "the superseded poll gave {result:?}"
    );

    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    assert_eq!(join(second).await?.tasks, [entry(TaskId::Commit)]);
    Ok(())
}

#[tokio::test]
async fn a_newer_scheduler_replaces_an_older_one() -> anyhow::Result<()> {
    let newer_scheduler_id = SchedulerId::from(SCHEDULER_ID.get() + 1);
    let (service, sender) = create_service();
    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    let batch = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(batch.seq, 1);

    let parked = park_poll(&service, SCHEDULER_ID, 1).await;
    let newer = park_poll(&service, newer_scheduler_id, 0).await;
    for result in [
        join(parked).await,
        service
            .poll_inbound(SCHEDULER_ID, SESSION_ID, 1, 8, NO_WAIT)
            .await,
    ] {
        assert!(
            matches!(
                result,
                Err(StorageServerError::SchedulerReplaced {
                    scheduler_id: SCHEDULER_ID,
                    current,
                }) if current == newer_scheduler_id
            ),
            "a poll of the replaced scheduler gave {result:?}"
        );
    }

    sender.send_cleanup_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    let batch = join(newer).await?;
    assert_eq!(batch.seq, 1);
    assert_eq!(batch.tasks, [entry(TaskId::Cleanup)]);
    Ok(())
}

#[tokio::test]
async fn a_newer_scheduler_that_never_registered_here_receives_every_ready_task()
-> anyhow::Result<()> {
    const NUM_TASKS: usize = 100;

    let newer_scheduler_id = SchedulerId::from(SCHEDULER_ID.get() + 1);
    let (service, _sender) = create_service();
    let job_id = service
        .register_job(
            RESOURCE_GROUP_ID,
            compress_task_graph(&create_test_task_graph_with_independent_tasks(NUM_TASKS)),
            compress_job_inputs(&create_test_task_graph_input_with_num_inputs(NUM_TASKS)),
        )
        .await?;
    service.start_job(job_id).await?;
    for scheduler_id in [SCHEDULER_ID, newer_scheduler_id] {
        let batch = tokio::time::timeout(
            TIMEOUT,
            service.poll_inbound(scheduler_id, SESSION_ID, 0, NUM_TASKS, LONG_WAIT),
        )
        .await??;
        assert_eq!(batch.seq, 1);
        assert_eq!(task_indices(&batch), (0..NUM_TASKS).collect::<Vec<_>>());
    }
    // Neither the first scheduler nor a repeated poll makes the service send the tasks again.
    let batch = service
        .poll_inbound(
            newer_scheduler_id,
            SESSION_ID,
            1,
            NUM_TASKS,
            Duration::from_millis(50),
        )
        .await?;
    assert_eq!(*batch, InboundBatch::default());
    Ok(())
}

#[tokio::test]
async fn a_registration_during_a_parked_poll_hands_every_ready_task_to_the_new_scheduler()
-> anyhow::Result<()> {
    const NUM_TASKS: usize = 100;

    // The mock database allocates scheduler IDs from 1.
    let unregistered_scheduler_id = SchedulerId::from(0);
    for is_registered in [true, false] {
        let (service, _sender) = create_service();
        let old_scheduler_id = if is_registered {
            register_scheduler(&service).await?
        } else {
            unregistered_scheduler_id
        };
        let job_id = service
            .register_job(
                RESOURCE_GROUP_ID,
                compress_task_graph(&create_test_task_graph_with_independent_tasks(NUM_TASKS)),
                compress_job_inputs(&create_test_task_graph_input_with_num_inputs(NUM_TASKS)),
            )
            .await?;
        service.start_job(job_id).await?;

        let batch = service
            .poll_inbound(old_scheduler_id, SESSION_ID, 0, NUM_TASKS / 2, NO_WAIT)
            .await?;
        assert_eq!(batch.tasks.len(), NUM_TASKS / 2);
        let batch = service
            .poll_inbound(old_scheduler_id, SESSION_ID, 1, NUM_TASKS, NO_WAIT)
            .await?;
        assert_eq!(batch.tasks.len(), NUM_TASKS / 2);
        let parked = park_poll(&service, old_scheduler_id, 2).await;

        let new_scheduler_id = register_scheduler(&service).await?;
        let result = join(parked).await;
        assert!(
            matches!(result, Err(StorageServerError::SchedulerReplaced { .. })),
            "the parked poll of the old scheduler gave {result:?}"
        );

        let mut received = HashSet::new();
        let mut acked_seq = 0;
        while received.len() < NUM_TASKS {
            let batch = tokio::time::timeout(
                TIMEOUT,
                service.poll_inbound(
                    new_scheduler_id,
                    SESSION_ID,
                    acked_seq,
                    NUM_TASKS,
                    LONG_WAIT,
                ),
            )
            .await??;
            acked_seq = batch.seq;
            received.extend(task_indices(&batch));
        }
        assert_eq!(received, (0..NUM_TASKS).collect::<HashSet<_>>());
    }
    Ok(())
}

#[tokio::test]
async fn a_registration_ends_the_parked_poll_or_drops_the_unacknowledged_batch()
-> anyhow::Result<()> {
    let (service, sender) = create_service();
    let first_scheduler_id = register_scheduler(&service).await?;
    let parked = park_poll(&service, first_scheduler_id, 0).await;
    let second_scheduler_id = register_scheduler(&service).await?;
    let result = join(parked).await;
    assert!(
        matches!(result, Err(StorageServerError::SchedulerReplaced { .. })),
        "the parked poll of the old scheduler gave {result:?}"
    );

    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    let unacked = service
        .poll_inbound(second_scheduler_id, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(unacked.seq, 1);
    let third_scheduler_id = register_scheduler(&service).await?;
    let batch = service
        .poll_inbound(third_scheduler_id, SESSION_ID, 0, 8, NO_WAIT)
        .await?;
    assert_eq!(*batch, InboundBatch::default());
    Ok(())
}

#[tokio::test]
async fn a_poll_without_room_still_receives_terminations_and_finalizations() -> anyhow::Result<()> {
    let (service, sender) = create_service();
    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, vec![0])
        .await?;
    let poll = tokio::spawn({
        let service = service.clone();
        async move {
            service
                .poll_inbound(SCHEDULER_ID, SESSION_ID, 0, 0, LONG_WAIT)
                .await
        }
    });
    sleep_until_parked().await;
    assert!(!poll.is_finished());
    sender.send_job_terminated(JOB_ID).await?;
    let batch = join(poll).await?;
    assert_eq!(batch.terminated_job_ids, [JOB_ID]);
    assert_eq!(batch.tasks, []);

    sender.send_commit_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    sender.send_cleanup_ready(RESOURCE_GROUP_ID, JOB_ID).await?;
    let batch = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 1, 0, NO_WAIT)
        .await?;
    assert_eq!(batch.tasks, [entry(TaskId::Cleanup), entry(TaskId::Commit)]);
    let batch = service
        .poll_inbound(SCHEDULER_ID, SESSION_ID, 2, 1, NO_WAIT)
        .await?;
    assert_eq!(batch.tasks, [entry(TaskId::Index(0))]);
    Ok(())
}

#[tokio::test]
async fn a_backlog_of_20000_tasks_arrives_as_three_batches() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 20_000;

    let (service, sender) = create_service();
    sender
        .send_task_ready(RESOURCE_GROUP_ID, JOB_ID, (0..NUM_TASKS).collect())
        .await?;
    let mut received = Vec::new();
    for (acked_seq, num_tasks) in [(0, 8192), (1, 8192), (2, 3616), (3, 0)] {
        let batch = service
            .poll_inbound(SCHEDULER_ID, SESSION_ID, acked_seq, NUM_TASKS, NO_WAIT)
            .await?;
        assert_eq!(batch.tasks.len(), num_tasks);
        received.extend(task_indices(&batch));
    }
    assert_eq!(received, (0..NUM_TASKS).collect::<Vec<_>>());
    Ok(())
}

fn create_service() -> (TestService, InboundQueueSenderHandle) {
    let (inbound_queue_sender, inbound_queue_receiver) = create_inbound_queue();
    let service = TestService::new(ServiceStateParams {
        db: MockDbConnector::default(),
        session_id: SESSION_ID,
        job_cache: JobCache::new(),
        inbound_queue_sender: inbound_queue_sender.clone(),
        inbound_queue_receiver,
        task_instance_pool_connector: MockTaskInstancePoolConnector,
        job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
        job_id_allocator_config: JobIdAllocatorConfig::default(),
        job_creation_config: JobCreationConfig::default(),
        shutdown_handle: ShutdownHandle::new(),
        hooks: TestHooks::default(),
        map_store: None,
    });
    (service, inbound_queue_sender)
}

/// Spawns a poll with room for every task and waits until it is parked.
///
/// # Returns
///
/// The task of the poll.
///
/// # Panics
///
/// Panics if the poll returns without waiting.
async fn park_poll(
    service: &TestService,
    scheduler_id: SchedulerId,
    acked_seq: u64,
) -> JoinHandle<PollResult> {
    let service = service.clone();
    let poll = tokio::spawn(async move {
        service
            .poll_inbound(scheduler_id, SESSION_ID, acked_seq, usize::MAX, LONG_WAIT)
            .await
    });
    sleep_until_parked().await;
    assert!(!poll.is_finished(), "the poll should wait for an entry");
    poll
}

async fn sleep_until_parked() {
    tokio::time::sleep(Duration::from_millis(20)).await;
}

/// # Returns
///
/// The result of the poll that `poll` runs.
///
/// # Errors
///
/// ## Forwarded from values
///
/// * The poll's errors.
///
/// # Panics
///
/// Panics if the poll does not return within [`TIMEOUT`] or panics.
async fn join(poll: JoinHandle<PollResult>) -> PollResult {
    tokio::time::timeout(TIMEOUT, poll)
        .await
        .expect("the poll should return long before its wait elapses")
        .expect("the poll should not panic")
}

async fn register_scheduler(service: &TestService) -> anyhow::Result<SchedulerId> {
    let host =
        Host::new("scheduler.example.com".to_owned()).expect("scheduler host should not be empty");
    Ok(service.register_scheduler(host, 8080).await?)
}

const fn entry(task_id: TaskId) -> InboundQueueEntry<TaskId> {
    InboundQueueEntry {
        resource_group_id: RESOURCE_GROUP_ID,
        job_id: JOB_ID,
        task_kind: task_id,
    }
}

fn task_indices(batch: &InboundBatch) -> Vec<TaskIndex> {
    batch
        .tasks
        .iter()
        .map(|entry| match entry.task_kind {
            TaskId::Index(task_index) => task_index,
            task_id => panic!("the batch should only hold regular tasks, got {task_id:?}"),
        })
        .collect()
}
