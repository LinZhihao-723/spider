//! Unit tests of how the client job requests of the storage service state treat provisional jobs.

use std::time::Duration;

use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::io::TaskOutput;
use spider_utils::config::Host;
use spider_utils::shutdown::ShutdownHandle;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::StaleStateError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::job::Visibility;
use crate::cache::tree::TreeControlBlock;
use crate::db::DbError;
use crate::inbound_queue::InboundQueueSenderHandle;
use crate::inbound_queue::create_inbound_queue;
use crate::job_submission::create_validated_submission;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocatorConfig;
use crate::state::JobLookup;
use crate::state::StorageServerError;
use crate::state::service::ServiceState;
use crate::state::service::ServiceStateParams;
use crate::state::service::test_utils::TEST_SESSION_ID;
use crate::state::service::test_utils::TestServiceState;
use crate::state::service::test_utils::create_test_job_submission;
use crate::state::service::test_utils::create_test_service_with_db;
use crate::state::service::test_utils::insert_tree;
use crate::state::test_utils::MockDbCall;
use crate::state::test_utils::MockDbConnector;
use crate::state::test_utils::MockTaskInstancePoolConnector;
use crate::state::test_utils::create_test_jcb;
use crate::state::test_utils::create_test_task_graph;
use crate::state::test_utils::create_test_task_graph_input;
use crate::test_hooks::TestHooks;

/// How long a test waits for a request that must not wait on anything the test holds.
const TIMEOUT: Duration = Duration::from_secs(5);

/// The error message of the rows that [`write_row`] writes.
const ROW_ERROR: &str = "the row's error";

/// A client job request of the storage service.
#[derive(Clone, Copy, Debug)]
enum ClientRpc {
    StartJob,
    CancelJob,
    GetJobState,
    GetJobOutputs,
    GetJobError,
}

impl ClientRpc {
    const ALL: [Self; 5] = [
        Self::StartJob,
        Self::CancelJob,
        Self::GetJobState,
        Self::GetJobOutputs,
        Self::GetJobError,
    ];

    /// # Returns
    ///
    /// The call of [`MockDbConnector`] that the request's database fallback reads the job with
    /// first.
    const fn first_read(self) -> MockDbCall {
        match self {
            Self::StartJob | Self::CancelJob | Self::GetJobOutputs => MockDbCall::GetStateAndParent,
            Self::GetJobState => MockDbCall::GetState,
            Self::GetJobError => MockDbCall::GetError,
        }
    }

    /// Sends the request about `job_id` to `service`.
    ///
    /// # Returns
    ///
    /// The request's answer on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ServiceState::start_job`]'s errors.
    /// * [`ServiceState::cancel_job`]'s errors.
    /// * [`ServiceState::get_job_state`]'s errors.
    /// * [`ServiceState::get_job_outputs`]'s errors.
    /// * [`ServiceState::get_job_error`]'s errors.
    ///
    /// ## Forwarded from values
    ///
    /// * The request's errors, which are those of the request's call above.
    ///
    /// # Panics
    ///
    /// Panics if the request is not answered within [`TIMEOUT`].
    async fn call(
        self,
        service: TestServiceState,
        job_id: JobId,
    ) -> Result<RpcAnswer, StorageServerError> {
        let answer = async {
            match self {
                Self::StartJob => service.start_job(job_id).await.map(|()| RpcAnswer::Started),
                Self::CancelJob => service.cancel_job(job_id).await.map(RpcAnswer::State),
                Self::GetJobState => service.get_job_state(job_id).await.map(RpcAnswer::State),
                Self::GetJobOutputs => service
                    .get_job_outputs(job_id)
                    .await
                    .map(RpcAnswer::Outputs),
                Self::GetJobError => service.get_job_error(job_id).await.map(RpcAnswer::Error),
            }
        };
        // yscope-linter: allow(errors-doc-opaque): the request's own result, documented under
        // `Forwarded from values`
        tokio::time::timeout(TIMEOUT, answer)
            .await
            .expect("the request should be answered in time")
    }
}

/// The answer of a successful [`ClientRpc`].
#[derive(Debug, PartialEq, Eq)]
enum RpcAnswer {
    Started,
    State(JobState),
    Outputs(Vec<TaskOutput>),
    Error(String),
}

/// A way the storage service state resends the ready tasks of every cached job.
#[derive(Clone, Copy, Debug)]
enum Resend {
    /// [`ServiceState::resend_ready_tasks`].
    Direct,

    /// The resend of [`ServiceState::register_scheduler`] when it replaces a registered scheduler.
    SchedulerReregistration,
}

impl Resend {
    const ALL: [Self; 2] = [Self::Direct, Self::SchedulerReregistration];

    /// Triggers the resend in `service`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ServiceState::resend_ready_tasks`]'s errors.
    /// * [`ServiceState::register_scheduler`]'s errors.
    async fn run(
        self,
        service: &ServiceState<
            InboundQueueSenderHandle,
            MockDbConnector,
            MockTaskInstancePoolConnector,
        >,
    ) -> Result<(), StorageServerError> {
        match self {
            Self::Direct => service.resend_ready_tasks().await,
            Self::SchedulerReregistration => {
                for port in [8080, 8081] {
                    service
                        .register_scheduler(
                            Host::new("scheduler.example.com".to_owned())
                                .expect("the scheduler host should not be empty"),
                            port,
                        )
                        .await?;
                }
                Ok(())
            }
        }
    }
}

/// Writes the row of the root job `job_id` into `db`, in `state`, with outputs and an error
/// message.
fn write_row(db: &MockDbConnector, job_id: JobId, state: JobState) {
    db.states.insert(job_id, state);
    db.outputs.insert(job_id, row_outputs());
    db.errors.insert(job_id, ROW_ERROR.to_owned());
}

/// # Returns
///
/// The outputs of the rows that [`write_row`] writes.
fn row_outputs() -> Vec<TaskOutput> {
    vec![vec![7u8; 4]]
}

/// Sends `rpc` about `job_id` to `service`, pauses its first read of the job in the database, and
/// runs `during_read` while the read is paused.
///
/// # Returns
///
/// The request's answer on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`ClientRpc::call`]'s errors.
///
/// # Panics
///
/// Panics if:
///
/// * The read is not reached, or the request is not answered, within [`TIMEOUT`].
/// * The request panics.
async fn call_with_paused_read(
    rpc: ClientRpc,
    service: &TestServiceState,
    db: &MockDbConnector,
    job_id: JobId,
    during_read: impl Future<Output = ()>,
) -> Result<RpcAnswer, StorageServerError> {
    let mut pause = db.pause_next(rpc.first_read());
    let call = tokio::spawn(rpc.call(service.clone(), job_id));
    pause.reached().await;
    during_read.await;
    pause.release();
    tokio::time::timeout(TIMEOUT, call)
        .await
        .expect("the request should be answered in time")
        .expect("the request should not panic")
}

/// Asserts that `result`, the result of `rpc` about `job_id`, is the answer for an absent job, and
/// that `service` is not shutting down.
fn assert_answered_as_absent(
    rpc: ClientRpc,
    service: &TestServiceState,
    job_id: JobId,
    result: &Result<RpcAnswer, StorageServerError>,
) {
    assert!(
        matches!(result, Err(StorageServerError::JobNotFound(id)) if *id == job_id),
        "{rpc:?} of a provisional job gave {result:?}"
    );
    assert!(
        !service.inner.shutdown_handle.is_cancelled(),
        "{rpc:?} of a provisional job should not stop the service"
    );
}

#[tokio::test]
async fn client_job_rpcs_answer_a_provisional_job_as_absent_without_reading_the_database()
-> anyhow::Result<()> {
    let db = MockDbConnector::default();
    let service = create_test_service_with_db(db.clone());
    let job_id = JobId::from(1);
    write_row(&db, job_id, JobState::Ready);
    let (jcb, _receivers) = create_test_jcb(job_id).await;
    service.inner.job_cache.insert(jcb).await?;

    for rpc in ClientRpc::ALL {
        let result = rpc.call(service.clone(), job_id).await;
        assert_answered_as_absent(rpc, &service, job_id, &result);
    }
    assert_eq!(
        db.num_job_reads.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    Ok(())
}

#[tokio::test]
async fn client_job_rpcs_answer_a_job_cached_as_provisional_during_their_read_as_absent()
-> anyhow::Result<()> {
    for rpc in ClientRpc::ALL {
        let db = MockDbConnector::default();
        let service = create_test_service_with_db(db.clone());
        let job_id = JobId::from(1);

        let result = call_with_paused_read(rpc, &service, &db, job_id, async {
            let (jcb, _receivers) = create_test_jcb(job_id).await;
            service
                .inner
                .job_cache
                .insert(jcb)
                .await
                .expect("the job should be cached");
            write_row(&db, job_id, JobState::Ready);
        })
        .await;

        assert_answered_as_absent(rpc, &service, job_id, &result);
    }
    Ok(())
}

#[tokio::test]
async fn client_job_rpcs_answer_a_job_committed_during_their_read_from_the_cache()
-> anyhow::Result<()> {
    for rpc in ClientRpc::ALL {
        let db = MockDbConnector::default();
        let service = create_test_service_with_db(db.clone());
        let job_id = JobId::from(1);
        // A state read from the row would differ from the cached `Ready`; the other requests'
        // committers write the row, which must then hold the cached state.
        let row_state = match rpc {
            ClientRpc::GetJobState => JobState::Running,
            _ => JobState::Ready,
        };

        let result = call_with_paused_read(rpc, &service, &db, job_id, async {
            let (jcb, receivers) = create_test_jcb(job_id).await;
            insert_tree(&service, jcb, receivers)
                .await
                .expect("the job should be cached");
            write_row(&db, job_id, row_state);
        })
        .await;

        match rpc {
            ClientRpc::StartJob => assert_eq!(result?, RpcAnswer::Started),
            ClientRpc::CancelJob => assert_eq!(result?, RpcAnswer::State(JobState::Cancelled)),
            ClientRpc::GetJobState => assert_eq!(result?, RpcAnswer::State(JobState::Ready)),
            ClientRpc::GetJobOutputs => assert!(
                matches!(
                    result,
                    Err(StorageServerError::Cache(CacheError::StaleState(
                        StaleStateError::JobNotSucceeded(JobState::Ready)
                    )))
                ),
                "{rpc:?} of a cached ready job gave {result:?}"
            ),
            ClientRpc::GetJobError => {
                assert_eq!(result?, RpcAnswer::Error(ROW_ERROR.to_owned()));
            }
        }
        assert!(!service.inner.shutdown_handle.is_cancelled(), "{rpc:?}");
    }
    Ok(())
}

#[tokio::test]
async fn start_and_cancel_of_an_uncached_root_fail_fatally_only_if_both_reads_find_it_active()
-> anyhow::Result<()> {
    for rpc in [ClientRpc::StartJob, ClientRpc::CancelJob] {
        for second_state in [JobState::Cancelled, JobState::Running] {
            let db = MockDbConnector::default();
            let service = create_test_service_with_db(db.clone());
            let job_id = JobId::from(1);
            write_row(&db, job_id, JobState::Running);

            let mut first_read = db.pause_next(MockDbCall::GetStateAndParent);
            let call = tokio::spawn(rpc.call(service.clone(), job_id));
            first_read.reached().await;
            let mut second_read = db.pause_next(MockDbCall::GetStateAndParent);
            first_read.release();
            second_read.reached().await;
            db.states.insert(job_id, second_state);
            second_read.release();
            let result = tokio::time::timeout(TIMEOUT, call).await??;

            assert_eq!(
                db.num_job_reads.load(std::sync::atomic::Ordering::Relaxed),
                2,
                "{rpc:?} should read a non-terminal uncached root twice"
            );
            match (rpc, second_state) {
                (_, JobState::Running) => assert!(
                    matches!(
                        &result,
                        Err(error @ StorageServerError::Cache(CacheError::Internal(
                            InternalError::JobNotFound(id)
                        ))) if *id == job_id && error.is_fatal()
                    ),
                    "{rpc:?} of an uncached running root gave {result:?}"
                ),
                (ClientRpc::StartJob, _) => assert!(
                    matches!(
                        &result,
                        Err(error @ StorageServerError::Cache(CacheError::StaleState(
                            StaleStateError::JobAlreadyTerminated(JobState::Cancelled)
                        ))) if !error.is_fatal()
                    ),
                    "{rpc:?} of a root cancelled before its second read gave {result:?}"
                ),
                _ => assert_eq!(result?, RpcAnswer::State(JobState::Cancelled)),
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn register_job_caches_its_job_as_provisional_during_its_insert() -> anyhow::Result<()> {
    let db = MockDbConnector::default();
    let service = create_test_service_with_db(db.clone());
    let mut insert = db.pause_next(MockDbCall::Register);
    let registration = tokio::spawn({
        let service = service.clone();
        let (compressed_serialized_task_graph, compressed_serialized_task_graph_input) =
            create_test_job_submission();
        async move {
            service
                .register_job(
                    ResourceGroupId::random(),
                    compressed_serialized_task_graph,
                    compressed_serialized_task_graph_input,
                )
                .await
        }
    });
    insert.reached().await;

    let cached_jobs = service.cached_jobs().await;
    let [jcb] = cached_jobs.as_slice() else {
        panic!("exactly the registered job should be cached");
    };
    let job_id = jcb.id();
    assert_eq!(jcb.visibility(), Visibility::Provisional);
    for rpc in ClientRpc::ALL {
        let result = rpc.call(service.clone(), job_id).await;
        assert_answered_as_absent(rpc, &service, job_id, &result);
    }

    insert.release();
    let registered_job_id = tokio::time::timeout(TIMEOUT, registration).await???;
    assert_eq!(registered_job_id, job_id);
    assert!(matches!(
        service.inner.job_cache.get_visible(job_id).await,
        JobLookup::Visible(_)
    ));
    assert_eq!(service.get_job_state(job_id).await?, JobState::Ready);
    Ok(())
}

#[tokio::test]
async fn register_job_whose_insert_fails_uncaches_its_job_and_is_fatal_only_if_fenced()
-> anyhow::Result<()> {
    let resource_group_id = ResourceGroupId::random();
    for (error, is_fatal) in [
        (DbError::ResourceGroupNotFound(resource_group_id), false),
        (DbError::Sql(sqlx::Error::PoolTimedOut), false),
        (
            DbError::Fenced {
                current: TEST_SESSION_ID,
                newer: TEST_SESSION_ID + 1,
            },
            true,
        ),
    ] {
        let error_message = error.to_string();
        let db = MockDbConnector::default();
        db.inject_register_error(error);
        let service = create_test_service_with_db(db.clone());
        let (compressed_serialized_task_graph, compressed_serialized_task_graph_input) =
            create_test_job_submission();

        let result = service
            .register_job(
                resource_group_id,
                compressed_serialized_task_graph,
                compressed_serialized_task_graph_input,
            )
            .await;

        assert!(
            matches!(
                &result,
                Err(StorageServerError::Db(db_error)) if db_error.to_string() == error_message
            ),
            "a registration whose insert fails with {error_message} gave {result:?}"
        );
        assert_eq!(
            result.as_ref().map_err(StorageServerError::is_fatal).err(),
            Some(is_fatal),
            "the fatality of a registration whose insert fails with {error_message}"
        );
        assert!(
            service.cached_jobs().await.is_empty(),
            "a registration whose insert fails with {error_message} should leave no job cached"
        );
        assert!(db.states.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn ready_task_resends_resend_a_provisional_job_only_with_early_publication()
-> anyhow::Result<()> {
    for (resend, early_publication) in Resend::ALL
        .into_iter()
        .flat_map(|resend| [(resend, false), (resend, true)])
    {
        let (service, sender) =
            create_test_service_with_job_creation(JobCreationConfig { early_publication });
        let job_id = JobId::from(1);
        let (jcb, _) = SharedJobControlBlock::create(
            job_id,
            ResourceGroupId::random(),
            create_validated_submission(create_test_task_graph(), create_test_task_graph_input()),
            sender,
            MockTaskInstancePoolConnector,
            TestHooks::default(),
            TreeControlBlock::new(ShutdownHandle::new()).0,
        )
        .await?;
        jcb.apply_tree_state(JobState::Ready, JobState::Running)
            .await?;
        service.inner.job_cache.insert(jcb).await?;

        resend.run(&service).await?;

        let resent_job_ids: Vec<JobId> = service
            .poll_ready_tasks(10, Duration::from_millis(100))
            .await?
            .into_iter()
            .map(|entry| entry.job_id)
            .collect();
        let expected = if early_publication {
            vec![job_id]
        } else {
            Vec::new()
        };
        assert_eq!(
            resent_job_ids, expected,
            "{resend:?} with early publication {early_publication}"
        );
    }
    Ok(())
}

/// Creates a [`ServiceState`] backed by [`crate::inbound_queue::InboundQueueReceiverHandle`], with
/// `job_creation` as its job creation configuration.
///
/// # Returns
///
/// A tuple containing:
///
/// * The service state.
/// * The inbound queue sender handle.
fn create_test_service_with_job_creation(
    job_creation: JobCreationConfig,
) -> (
    ServiceState<InboundQueueSenderHandle, MockDbConnector, MockTaskInstancePoolConnector>,
    InboundQueueSenderHandle,
) {
    let (sender, receiver) = create_inbound_queue();
    let service = ServiceState::new(ServiceStateParams {
        db: MockDbConnector::default(),
        session_id: TEST_SESSION_ID,
        job_cache: JobCache::new(),
        inbound_queue_sender: sender.clone(),
        inbound_queue_receiver: receiver,
        task_instance_pool_connector: MockTaskInstancePoolConnector,
        job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
        job_id_allocator_config: JobIdAllocatorConfig::default(),
        job_creation_config: job_creation,
        shutdown_handle: ShutdownHandle::new(),
        hooks: TestHooks::default(),
        map_store: None,
    });
    (service, sender)
}
