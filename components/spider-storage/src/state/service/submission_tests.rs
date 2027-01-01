//! Unit tests of the job submissions of the storage service state: the creation round of a
//! submitted job, and the handling of submission tokens and failures before the hand-off.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use rand::Rng;
use spider_core::job::JobState;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_utils::shutdown::ShutdownHandle;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::StaleStateError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::job::Visibility;
use crate::cache::tree::TreeControlBlock;
use crate::db::DbError;
use crate::db::ResourceGroupManagement;
use crate::inbound_queue::InboundQueueSender;
use crate::inbound_queue::InboundQueueSenderHandle;
use crate::inbound_queue::create_inbound_queue;
use crate::job_submission::compress_job_inputs;
use crate::job_submission::compress_task_graph;
use crate::job_submission::create_validated_submission;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocatorConfig;
use crate::state::JobLookup;
use crate::state::StorageServerError;
use crate::state::SubmittedJob;
use crate::state::service::ServiceState;
use crate::state::service::ServiceStateParams;
use crate::state::service::test_utils::TEST_SESSION_ID;
use crate::state::service::test_utils::create_test_job_submission;
use crate::state::test_utils::MOCK_FIRST_JOB_ID;
use crate::state::test_utils::MOCK_MAX_ROW_PAYLOAD;
use crate::state::test_utils::MockDbCall;
use crate::state::test_utils::MockDbConnector;
use crate::state::test_utils::MockSubmission;
use crate::state::test_utils::MockTaskInstancePoolConnector;
use crate::state::test_utils::create_test_task_graph;
use crate::state::test_utils::create_test_task_graph_input;
use crate::test_hooks::TestHooks;

/// How long a test waits for a submission or a poll that must not wait on anything the test holds.
const TIMEOUT: Duration = Duration::from_secs(5);

/// How long a poll of the task lane waits for entries that the test expects not to arrive.
const EMPTY_POLL_WAIT: Duration = Duration::from_millis(100);

/// An inbound queue sender that holds each ready-task send until `gate` grants it a permit, then
/// forwards the send to `inner`.
#[derive(Clone)]
struct GatedInboundQueueSender {
    gate: Arc<Semaphore>,
    inner: InboundQueueSenderHandle,
}

#[async_trait::async_trait]
impl InboundQueueSender for GatedInboundQueueSender {
    async fn send_task_ready(
        &self,
        resource_group_id: ResourceGroupId,
        job_id: JobId,
        task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        self.gate
            .acquire()
            .await
            .expect("the test should never close the gate")
            .forget();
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

/// A service state over a mock database that holds one resource group, with a real inbound queue.
///
/// # Type Parameters
///
/// * `SenderType` - The type of the sender through which the service sends to the inbound queue.
struct TestSubmitter<SenderType: InboundQueueSender + 'static = InboundQueueSenderHandle> {
    service: ServiceState<SenderType, MockDbConnector, MockTaskInstancePoolConnector>,
    db: MockDbConnector,
    resource_group_id: ResourceGroupId,
}

impl TestSubmitter {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A submitter whose service has `early_publication` as its job creation configuration.
    async fn new(early_publication: bool) -> Self {
        Self::with_sender(early_publication, std::convert::identity).await
    }
}

impl<SenderType: InboundQueueSender + 'static> TestSubmitter<SenderType> {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A submitter whose service has `early_publication` as its job creation configuration and
    /// sends to its inbound queue through the sender that `wrap_sender` makes of the queue's own.
    async fn with_sender(
        early_publication: bool,
        wrap_sender: impl FnOnce(InboundQueueSenderHandle) -> SenderType,
    ) -> Self {
        let db = MockDbConnector::default();
        let resource_group_id = add_resource_group(&db).await;
        let (sender, receiver) = create_inbound_queue();
        let service = ServiceState::new(ServiceStateParams {
            db: db.clone(),
            session_id: TEST_SESSION_ID,
            job_cache: JobCache::new(),
            inbound_queue_sender: wrap_sender(sender),
            inbound_queue_receiver: receiver,
            task_instance_pool_connector: MockTaskInstancePoolConnector,
            job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
            job_id_allocator_config: JobIdAllocatorConfig::default(),
            job_creation_config: JobCreationConfig { early_publication },
            shutdown_handle: ShutdownHandle::new(),
            hooks: TestHooks::default(),
            map_store: None,
        });
        Self {
            service,
            db,
            resource_group_id,
        }
    }

    /// Submits a one-task job in `resource_group_id` with `token`, as a first attempt if
    /// `first_attempt`, in a spawned task.
    ///
    /// # Returns
    ///
    /// The handle of the submission's task, which yields the submission's result.
    fn submit_in(
        &self,
        resource_group_id: ResourceGroupId,
        token: SubmissionToken,
        first_attempt: bool,
    ) -> JoinHandle<Result<SubmittedJob, StorageServerError>> {
        let (compressed_graph, compressed_inputs) = create_test_job_submission();
        let service = self.service.clone();
        tokio::spawn(async move {
            service
                .submit_job(
                    resource_group_id,
                    compressed_graph,
                    compressed_inputs,
                    token,
                    first_attempt,
                )
                .await
        })
    }

    /// Submits a one-task job in the submitter's resource group with `token`, not as a first
    /// attempt, in a spawned task.
    ///
    /// # Returns
    ///
    /// The handle of the submission's task, which yields the submission's result.
    fn submit(
        &self,
        token: SubmissionToken,
    ) -> JoinHandle<Result<SubmittedJob, StorageServerError>> {
        self.submit_in(self.resource_group_id, token, false)
    }

    /// Submits a one-task job in the submitter's resource group with `token`, as a first attempt,
    /// in a spawned task.
    ///
    /// # Returns
    ///
    /// The handle of the submission's task, which yields the submission's result.
    fn submit_first_attempt(
        &self,
        token: SubmissionToken,
    ) -> JoinHandle<Result<SubmittedJob, StorageServerError>> {
        self.submit_in(self.resource_group_id, token, true)
    }

    /// # Returns
    ///
    /// The job IDs of the entries that one poll of the task lane returns within
    /// [`EMPTY_POLL_WAIT`].
    ///
    /// # Panics
    ///
    /// Panics if the poll fails.
    async fn poll_task_lane(&self) -> Vec<JobId> {
        self.service
            .poll_ready_tasks(10, EMPTY_POLL_WAIT)
            .await
            .expect("the task lane poll should succeed")
            .into_iter()
            .map(|entry| entry.job_id)
            .collect()
    }

    /// Asserts that nothing of a job is cached, published or written.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    async fn assert_nothing_created(&self, what: &str) {
        assert_eq!(
            self.service
                .cached_jobs()
                .await
                .iter()
                .map(SharedJobControlBlock::id)
                .collect::<Vec<_>>(),
            Vec::new(),
            "{what}: nothing should be cached"
        );
        assert_eq!(
            self.db
                .states
                .iter()
                .map(|entry| *entry.key())
                .collect::<Vec<_>>(),
            Vec::new(),
            "{what}: no row should be written"
        );
        assert_eq!(
            self.db
                .submissions
                .iter()
                .map(|entry| *entry.key())
                .collect::<Vec<_>>(),
            Vec::new(),
            "{what}: no token should be written"
        );
        assert_eq!(
            self.poll_task_lane().await,
            Vec::new(),
            "{what}: nothing should be published"
        );
    }
}

/// A failure that a submission meets before its job is handed to its committer.
enum Failure {
    UnknownResourceGroup,
    TooLarge,
    Reservation(DbError),
    Open(DbError),
}

impl Failure {
    /// Injects the failure's database error, if it has one, into `db`.
    ///
    /// # Returns
    ///
    /// A check of whether a submission's result is the failure's error.
    fn inject(self, db: &MockDbConnector) -> fn(&Result<SubmittedJob, StorageServerError>) -> bool {
        match self {
            Self::UnknownResourceGroup => |result| {
                matches!(
                    result,
                    Err(StorageServerError::Db(DbError::ResourceGroupNotFound(_)))
                )
            },
            Self::TooLarge => |result| matches!(result, Err(StorageServerError::BadRequest(_))),
            Self::Reservation(error) => {
                db.inject_reservation_error(error);
                |result| {
                    matches!(
                        result,
                        Err(StorageServerError::Db(DbError::JobIdReservationFailed(_)))
                    )
                }
            }
            Self::Open(error) => {
                let is_fenced = matches!(error, DbError::Fenced { .. });
                db.inject_root_creation_open_error(error);
                if is_fenced {
                    |result| matches!(result, Err(StorageServerError::Db(DbError::Fenced { .. })))
                } else {
                    |result| matches!(result, Err(StorageServerError::Db(DbError::Sql(_))))
                }
            }
        }
    }
}

/// Adds a resource group to `db`.
///
/// # Returns
///
/// The ID of the added resource group.
///
/// # Panics
///
/// Panics if the resource group fails to be added.
async fn add_resource_group(db: &MockDbConnector) -> ResourceGroupId {
    db.add(ExternalResourceGroupCredentials::new(
        format!("submission-test-{}", rand::random::<u64>()),
        b"test-password".to_vec(),
    ))
    .await
    .expect("the resource group should be added")
}

/// Waits for the spawned submission of `handle`.
///
/// # Returns
///
/// The submission's result.
///
/// # Panics
///
/// Panics if the submission isn't answered within [`TIMEOUT`], or if it panics.
async fn answer(
    handle: JoinHandle<Result<SubmittedJob, StorageServerError>>,
) -> Result<SubmittedJob, StorageServerError> {
    tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("the submission should be answered in time")
        .expect("the submission should not panic")
}

#[tokio::test]
async fn a_submission_is_provisional_until_its_commit_and_published_early_only_if_enabled()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        let submitter = TestSubmitter::new(early_publication).await;
        let token = SubmissionToken::generate();
        let mut pause = submitter.db.pause_next(MockDbCall::FinishRootCreation);

        let submission = submitter.submit(token);
        pause.reached().await;
        let cached_jobs = submitter.service.cached_jobs().await;
        let [jcb] = cached_jobs.as_slice() else {
            panic!(
                "early publication {early_publication}: one job should be cached, got {}",
                cached_jobs.len()
            );
        };
        let job_id = jcb.id();
        assert_eq!(jcb.visibility(), Visibility::Provisional);
        assert_eq!(jcb.state().await, JobState::Running);
        assert!(matches!(
            submitter.service.inner.job_cache.get_visible(job_id).await,
            JobLookup::Provisional
        ));
        assert_eq!(submitter.db.states.get(&job_id).map(|state| *state), None);
        let published_before_insert = if early_publication {
            vec![job_id]
        } else {
            Vec::new()
        };
        assert_eq!(
            submitter.poll_task_lane().await,
            published_before_insert,
            "early publication {early_publication}: the tasks published before the insert"
        );
        assert!(!submission.is_finished());

        pause.release();
        assert_eq!(
            answer(submission).await?,
            SubmittedJob {
                job_id,
                state: JobState::Running
            }
        );
        assert_eq!(jcb.visibility(), Visibility::Committed);
        assert_eq!(
            submitter.db.states.get(&job_id).map(|state| *state),
            Some(JobState::Running)
        );
        assert_eq!(
            submitter
                .db
                .submissions
                .get(&token)
                .map(|submission| *submission),
            Some(MockSubmission {
                job_id,
                resource_group_id: submitter.resource_group_id
            })
        );
        let published_after_insert = if early_publication {
            Vec::new()
        } else {
            vec![job_id]
        };
        assert_eq!(
            submitter.poll_task_lane().await,
            published_after_insert,
            "early publication {early_publication}: the tasks published after the insert"
        );
        let start = submitter.service.start_job(job_id).await;
        assert!(
            matches!(
                start,
                Err(StorageServerError::Cache(CacheError::StaleState(
                    StaleStateError::JobAlreadyStarted
                )))
            ),
            "a start of a submitted job gave {start:?}"
        );
        assert!(!submitter.service.inner.shutdown_handle.is_cancelled());
    }
    Ok(())
}

#[tokio::test]
async fn a_failed_creation_round_shuts_the_service_down_and_never_shows_its_job()
-> anyhow::Result<()> {
    for early_publication in [false, true] {
        let submitter = TestSubmitter::new(early_publication).await;
        submitter
            .db
            .inject_root_creation_finish_error(DbError::Sql(sqlx::Error::PoolTimedOut));

        let result = answer(submitter.submit(SubmissionToken::generate())).await;
        assert!(
            matches!(
                result,
                Err(StorageServerError::Cache(CacheError::Internal(
                    InternalError::TreePoisoned
                )))
            ),
            "early publication {early_publication}: a submission whose creation round fails gave \
             {result:?}"
        );
        assert!(submitter.service.inner.shutdown_handle.is_fatal());
        let cached_jobs = submitter.service.cached_jobs().await;
        let [jcb] = cached_jobs.as_slice() else {
            panic!(
                "early publication {early_publication}: the provisional job should stay cached, \
                 got {} jobs",
                cached_jobs.len()
            );
        };
        assert_eq!(jcb.visibility(), Visibility::Provisional);
        assert_eq!(
            submitter
                .db
                .states
                .iter()
                .map(|entry| *entry.key())
                .collect::<Vec<_>>(),
            Vec::new(),
            "early publication {early_publication}: no row should be written"
        );
        let published = if early_publication {
            vec![jcb.id()]
        } else {
            Vec::new()
        };
        assert_eq!(
            submitter.poll_task_lane().await,
            published,
            "early publication {early_publication}: the published tasks"
        );
    }
    Ok(())
}

#[tokio::test]
async fn only_a_first_attempt_with_early_publication_publishes_its_job_before_its_creation_returns()
-> anyhow::Result<()> {
    for (early_publication, first_attempt) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let what = format!("early publication {early_publication}, first attempt {first_attempt}");
        let submitter = TestSubmitter::new(early_publication).await;
        let token = SubmissionToken::generate();
        let mut pause = submitter
            .db
            .pause_next(if early_publication && first_attempt {
                MockDbCall::InsertFirstAttempt
            } else {
                MockDbCall::OpenRootCreation
            });

        let submission = submitter.submit_in(submitter.resource_group_id, token, first_attempt);
        pause.reached().await;
        let cached_jobs = submitter.service.cached_jobs().await;
        let published_while_open = if early_publication && first_attempt {
            let [jcb] = cached_jobs.as_slice() else {
                panic!(
                    "{what}: one job should be cached, got {}",
                    cached_jobs.len()
                );
            };
            assert_eq!(jcb.visibility(), Visibility::Provisional, "{what}");
            vec![jcb.id()]
        } else {
            assert!(cached_jobs.is_empty(), "{what}: nothing should be cached");
            Vec::new()
        };
        assert_eq!(
            submitter.poll_task_lane().await,
            published_while_open,
            "{what}: the tasks published while the creation's first call is paused"
        );
        assert!(submitter.db.states.is_empty(), "{what}");
        assert!(!submission.is_finished(), "{what}");

        pause.release();
        let created = answer(submission).await?;
        assert_eq!(created.state, JobState::Running, "{what}");
        assert_eq!(
            submitter
                .db
                .submissions
                .get(&token)
                .map(|submission| submission.job_id),
            Some(created.job_id),
            "{what}"
        );
        assert!(!submitter.service.inner.shutdown_handle.is_cancelled());
    }
    Ok(())
}

#[tokio::test]
async fn a_failed_insert_of_a_first_attempt_after_its_publication_is_fatal() -> anyhow::Result<()> {
    for error in [
        DbError::Sql(sqlx::Error::PoolTimedOut),
        DbError::Fenced {
            current: TEST_SESSION_ID,
            newer: TEST_SESSION_ID + 1,
        },
        DbError::CorruptedDbState("the storage fence row is gone".to_owned()),
    ] {
        let what = format!("{error:?}");
        let submitter = TestSubmitter::new(true).await;
        submitter.db.inject_first_attempt_insert_error(error);
        let token = SubmissionToken::generate();

        let result = answer(submitter.submit_first_attempt(token)).await;
        assert!(
            matches!(
                result,
                Err(StorageServerError::Cache(CacheError::Internal(
                    InternalError::TreePoisoned
                )))
            ),
            "{what}: a first attempt whose insert fails gave {result:?}"
        );
        assert!(submitter.service.inner.shutdown_handle.is_fatal(), "{what}");
        let cached_jobs = submitter.service.cached_jobs().await;
        let [jcb] = cached_jobs.as_slice() else {
            panic!(
                "{what}: the published job should stay cached, got {} jobs",
                cached_jobs.len()
            );
        };
        assert_eq!(jcb.visibility(), Visibility::Provisional, "{what}");
        assert_eq!(submitter.poll_task_lane().await, vec![jcb.id()], "{what}");
        assert!(submitter.db.states.is_empty(), "{what}");
        assert!(submitter.db.submissions.is_empty(), "{what}");
    }
    Ok(())
}

#[tokio::test]
async fn a_repeat_queued_behind_a_failed_first_attempt_is_stopped_before_it_reads_its_token()
-> anyhow::Result<()> {
    let submitter = TestSubmitter::new(true).await;
    let token = SubmissionToken::generate();
    let mut insert_pause = submitter.db.pause_next(MockDbCall::InsertFirstAttempt);
    submitter
        .db
        .inject_first_attempt_insert_error(DbError::Sql(sqlx::Error::PoolTimedOut));
    let first_attempt = submitter.submit_first_attempt(token);
    insert_pause.reached().await;
    let mut open_pause = submitter.db.pause_next(MockDbCall::OpenRootCreation);

    let repeat = submitter.submit(token);
    tokio::time::sleep(EMPTY_POLL_WAIT).await;
    assert!(
        !repeat.is_finished(),
        "the repeat should wait for the first attempt's claim"
    );
    insert_pause.release();

    let failed = answer(first_attempt).await;
    assert!(
        matches!(
            failed,
            Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::TreePoisoned
            )))
        ),
        "the failed first attempt gave {failed:?}"
    );
    let repeated = answer(repeat).await;
    assert!(
        matches!(repeated, Err(StorageServerError::Stopping(_))),
        "the repeat queued behind the failed first attempt gave {repeated:?}"
    );
    assert!(
        !open_pause.is_reached(),
        "the repeat should not read its token after the failed first attempt"
    );
    assert!(submitter.service.inner.shutdown_handle.is_fatal());
    assert!(submitter.db.submissions.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_submission_without_early_publication_is_answered_before_its_tasks_are_published()
-> anyhow::Result<()> {
    let gate = Arc::new(Semaphore::new(0));
    let submitter = TestSubmitter::with_sender(false, |inner| GatedInboundQueueSender {
        gate: Arc::clone(&gate),
        inner,
    })
    .await;

    let created = answer(submitter.submit(SubmissionToken::generate())).await?;
    assert_eq!(created.state, JobState::Running);
    assert_eq!(
        submitter.poll_task_lane().await,
        Vec::new(),
        "the job's tasks should not be published before the gate opens"
    );
    gate.add_permits(1);
    assert_eq!(submitter.poll_task_lane().await, vec![created.job_id]);
    assert!(!submitter.service.inner.shutdown_handle.is_cancelled());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_submissions_of_one_token_create_one_job_and_share_it_within_its_resource_group()
-> anyhow::Result<()> {
    let submitter = TestSubmitter::new(false).await;
    let other_resource_group_id = add_resource_group(&submitter.db).await;
    let token = SubmissionToken::generate();
    let mut pause = submitter.db.pause_next(MockDbCall::FinishRootCreation);

    let first = submitter.submit(token);
    pause.reached().await;
    let same_group = submitter.submit(token);
    let other_group = submitter.submit_in(other_resource_group_id, token, false);
    tokio::time::sleep(EMPTY_POLL_WAIT).await;
    assert!(!same_group.is_finished() && !other_group.is_finished());

    pause.release();
    let created = answer(first).await?;
    assert_eq!(created.state, JobState::Running);
    assert_eq!(answer(same_group).await?, created);
    let other_group_result = answer(other_group).await;
    assert!(
        matches!(other_group_result, Err(StorageServerError::BadRequest(_))),
        "a submission of the token in another resource group gave {other_group_result:?}"
    );
    assert_eq!(submitter.db.states.len(), 1);
    assert_eq!(submitter.db.submissions.len(), 1);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_submission_waiting_for_a_creation_that_fails_is_answered_as_stopping()
-> anyhow::Result<()> {
    let submitter = TestSubmitter::new(true).await;
    let token = SubmissionToken::generate();
    let mut pause = submitter.db.pause_next(MockDbCall::FinishRootCreation);
    submitter
        .db
        .inject_root_creation_finish_error(DbError::Sql(sqlx::Error::PoolTimedOut));

    let first = submitter.submit(token);
    pause.reached().await;
    let waiting = submitter.submit(token);
    tokio::time::sleep(EMPTY_POLL_WAIT).await;
    assert!(!waiting.is_finished());
    submitter
        .db
        .inject_root_creation_open_error(DbError::Sql(sqlx::Error::PoolTimedOut));

    pause.release();
    let first_result = answer(first).await;
    assert!(
        matches!(
            first_result,
            Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::TreePoisoned
            )))
        ),
        "the failing creation gave {first_result:?}"
    );
    let waiting_result = answer(waiting).await;
    assert!(
        matches!(waiting_result, Err(StorageServerError::Stopping(_))),
        "the waiting submission gave {waiting_result:?}"
    );
    assert_eq!(submitter.service.cached_jobs().await.len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_repeated_submission_token_is_answered_with_its_jobs_current_state() -> anyhow::Result<()>
{
    let submitter = TestSubmitter::new(false).await;
    let other_resource_group_id = add_resource_group(&submitter.db).await;
    let token = SubmissionToken::generate();
    let created = answer(submitter.submit(token)).await?;
    let job_id = created.job_id;
    assert_eq!(
        submitter.service.cancel_job(job_id).await?,
        JobState::Cancelled
    );
    let cancelled = SubmittedJob {
        job_id,
        state: JobState::Cancelled,
    };

    assert_eq!(answer(submitter.submit(token)).await?, cancelled);
    assert!(
        submitter
            .service
            .inner
            .job_cache
            .remove(job_id)
            .await
            .is_some()
    );
    assert_eq!(
        answer(submitter.submit(token)).await?,
        cancelled,
        "a repeat whose job left the cache should read the job's row"
    );
    let other_group_result =
        answer(submitter.submit_in(other_resource_group_id, token, false)).await;
    assert!(
        matches!(other_group_result, Err(StorageServerError::BadRequest(_))),
        "a repeat in another resource group gave {other_group_result:?}"
    );
    assert_eq!(submitter.db.states.len(), 1);
    assert_eq!(submitter.db.submissions.len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_submission_token_whose_job_is_still_provisional_is_answered_as_stopping()
-> anyhow::Result<()> {
    let submitter = TestSubmitter::new(true).await;
    let token = SubmissionToken::generate();
    let job_id = JobId::from(1);
    let (jcb, _) = SharedJobControlBlock::create_started(
        job_id,
        submitter.resource_group_id,
        create_validated_submission(create_test_task_graph(), create_test_task_graph_input()),
        create_inbound_queue().0,
        MockTaskInstancePoolConnector,
        TestHooks::default(),
        TreeControlBlock::new(ShutdownHandle::new()).0,
    )
    .await?;
    submitter.service.inner.job_cache.insert(jcb).await?;
    submitter.db.states.insert(job_id, JobState::Running);
    submitter.db.submissions.insert(
        token,
        MockSubmission {
            job_id,
            resource_group_id: submitter.resource_group_id,
        },
    );

    let result = answer(submitter.submit(token)).await;
    assert!(
        matches!(result, Err(StorageServerError::Stopping(_))),
        "a submission whose token's job is provisional gave {result:?}"
    );
    assert_eq!(submitter.db.states.len(), 1);
    assert_eq!(submitter.service.cached_jobs().await.len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_submission_that_fails_before_its_hand_off_creates_nothing_and_releases_its_token()
-> anyhow::Result<()> {
    let large_submission = || {
        let mut input = vec![
            0u8;
            usize::try_from(MOCK_MAX_ROW_PAYLOAD)
                .expect("the mock's row payload limit should fit in `usize`")
                + 1
        ];
        rand::rng().fill(input.as_mut_slice());
        let mut builder = TaskGraphInputBuilder::new();
        builder
            .append_task_input(&input)
            .expect("task input appending should succeed");
        (
            compress_task_graph(&create_test_task_graph()),
            compress_job_inputs(&builder.build()),
        )
    };
    for (description, fail) in [
        ("an unknown resource group", Failure::UnknownResourceGroup),
        ("a submission too large for one row", Failure::TooLarge),
        (
            "a failed job ID reservation",
            Failure::Reservation(DbError::Sql(sqlx::Error::PoolTimedOut)),
        ),
        (
            "a failed creation transaction open",
            Failure::Open(DbError::Sql(sqlx::Error::PoolTimedOut)),
        ),
        (
            "a fenced creation transaction open",
            Failure::Open(DbError::Fenced {
                current: 1,
                newer: 2,
            }),
        ),
    ] {
        let submitter = TestSubmitter::new(true).await;
        let token = SubmissionToken::generate();
        let (compressed_graph, compressed_inputs) = if matches!(fail, Failure::TooLarge) {
            large_submission()
        } else {
            create_test_job_submission()
        };
        let resource_group_id = if matches!(fail, Failure::UnknownResourceGroup) {
            ResourceGroupId::from(u64::MAX)
        } else {
            submitter.resource_group_id
        };
        let expected_error = fail.inject(&submitter.db);

        let result = tokio::time::timeout(
            TIMEOUT,
            submitter.service.submit_job(
                resource_group_id,
                compressed_graph,
                compressed_inputs,
                token,
                false,
            ),
        )
        .await?;
        assert!(
            expected_error(&result),
            "{description}: the submission gave {result:?}"
        );
        submitter.assert_nothing_created(description).await;
        if resource_group_id != submitter.resource_group_id {
            assert_eq!(
                submitter.db.next_job_id.load(Ordering::Relaxed),
                MOCK_FIRST_JOB_ID,
                "{description}: no job ID should be reserved"
            );
        }
        let retried = answer(submitter.submit(token)).await;
        assert!(
            matches!(
                retried,
                Ok(SubmittedJob {
                    state: JobState::Running,
                    ..
                })
            ),
            "{description}: a retry of the token gave {retried:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_submission_is_accepted_exactly_while_its_merged_payload_fits_one_row()
-> anyhow::Result<()> {
    let mut input = vec![
        0u8;
        usize::try_from(MOCK_MAX_ROW_PAYLOAD)
            .expect("the mock's row payload limit should fit in `usize`")
    ];
    rand::rng().fill(input.as_mut_slice());
    let submission_of = |input_len: usize| -> anyhow::Result<(u64, Vec<u8>, Vec<u8>)> {
        let mut builder = TaskGraphInputBuilder::new();
        builder.append_task_input(&input[..input_len])?;
        let submission = create_validated_submission(create_test_task_graph(), builder.build());
        let compressed = submission.compressed();
        Ok((
            compressed.merged_len(),
            compressed.compressed_serialized_task_graph().to_vec(),
            compressed.compressed_serialized_job_inputs().to_vec(),
        ))
    };
    let (mut fitting_len, mut over_len) = (0, input.len());
    while over_len - fitting_len > 1 {
        let middle = fitting_len.midpoint(over_len);
        if submission_of(middle)?.0 > MOCK_MAX_ROW_PAYLOAD {
            over_len = middle;
        } else {
            fitting_len = middle;
        }
    }

    for ((merged_len, compressed_graph, compressed_inputs), is_accepted) in [
        (submission_of(fitting_len)?, true),
        (submission_of(over_len)?, false),
    ] {
        let what = format!("a merged payload of {merged_len} bytes");
        assert_eq!(
            merged_len <= MOCK_MAX_ROW_PAYLOAD,
            is_accepted,
            "{what}: the payload should fit the limit exactly if it is accepted"
        );
        let parts_len = u64::try_from(compressed_graph.len() + compressed_inputs.len())?;
        assert!(
            parts_len <= MOCK_MAX_ROW_PAYLOAD,
            "{what}: the parts alone should fit the limit, but they have {parts_len} bytes"
        );
        let submitter = TestSubmitter::new(true).await;

        let result = tokio::time::timeout(
            TIMEOUT,
            submitter.service.submit_job(
                submitter.resource_group_id,
                compressed_graph,
                compressed_inputs,
                SubmissionToken::generate(),
                true,
            ),
        )
        .await?;

        if is_accepted {
            assert!(
                matches!(
                    result,
                    Ok(SubmittedJob {
                        state: JobState::Running,
                        ..
                    })
                ),
                "{what}: the submission gave {result:?}"
            );
            continue;
        }
        assert!(
            matches!(result, Err(StorageServerError::BadRequest(_))),
            "{what}: the submission gave {result:?}"
        );
        submitter.assert_nothing_created(&what).await;
        assert_eq!(
            submitter.db.next_job_id.load(Ordering::Relaxed),
            MOCK_FIRST_JOB_ID,
            "{what}: no job ID should be reserved"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_submission_stopped_before_its_hand_off_creates_nothing() -> anyhow::Result<()> {
    let submitter = TestSubmitter::new(true).await;
    let mut pause = submitter.db.pause_next(MockDbCall::OpenRootCreation);

    let submission = submitter.submit(SubmissionToken::generate());
    pause.reached().await;
    submitter
        .service
        .inner
        .shutdown_handle
        .shut_down_gracefully();
    pause.release();
    let result = answer(submission).await;
    assert!(
        matches!(result, Err(StorageServerError::Stopping(_))),
        "a submission stopped before its hand-off gave {result:?}"
    );
    submitter
        .assert_nothing_created("a submission stopped before its hand-off")
        .await;
    Ok(())
}

#[tokio::test]
async fn a_graceful_shutdown_during_a_creation_round_lets_the_round_commit_and_answer()
-> anyhow::Result<()> {
    let submitter = TestSubmitter::new(false).await;
    let mut pause = submitter.db.pause_next(MockDbCall::FinishRootCreation);

    let submission = submitter.submit(SubmissionToken::generate());
    pause.reached().await;
    submitter
        .service
        .inner
        .shutdown_handle
        .shut_down_gracefully();
    pause.release();
    let created = answer(submission).await?;
    assert_eq!(created.state, JobState::Running);
    assert_eq!(
        submitter.db.states.get(&created.job_id).map(|state| *state),
        Some(JobState::Running)
    );
    assert!(!submitter.service.inner.shutdown_handle.is_fatal());
    Ok(())
}
