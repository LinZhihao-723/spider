use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use spider_core::types::id::JobId;
use tokio::sync::RwLock;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::job::SharedJobControlBlock;
use crate::cache::job::Visibility;
use crate::inbound_queue::InboundQueueSender;
use crate::state::StorageServerError;
use crate::task_instance_pool::TaskInstancePoolConnector;

/// An in-memory cache for job control blocks.
///
/// This type provides concurrent access to job control blocks via a [`tokio::sync::RwLock`] over a
/// [`HashMap`]. It is generic over the same type parameters as [`SharedJobControlBlock`].
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
#[derive(Clone)]
pub struct JobCache<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    jobs: SharedJobMap<InboundQueueSenderType, TaskInstancePoolConnectorType>,
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> JobCache<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    /// Creates a new empty job cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            jobs: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Inserts a job control block into the cache.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::Cache`] if a job control block with the same ID already exists, with
    ///   [`InternalError::JobAlreadyExists`] as its cause.
    pub async fn insert(
        &self,
        jcb: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    ) -> Result<(), StorageServerError> {
        let job_id = jcb.id();
        match self.jobs.write().await.entry(job_id) {
            Entry::Vacant(e) => {
                e.insert(jcb);
                Ok(())
            }
            Entry::Occupied(_) => Err(StorageServerError::Cache(CacheError::Internal(
                InternalError::JobAlreadyExists(job_id),
            ))),
        }
    }

    /// Inserts job control blocks into the cache under one write lock.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::JobAlreadyExists`] if a job control block with the ID of one of `jcbs`
    ///   already exists, or two of `jcbs` share an ID. The job control blocks before it stay
    ///   inserted.
    pub async fn insert_many(
        &self,
        jcbs: Vec<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>>,
    ) -> Result<(), InternalError> {
        let mut job_map = self.jobs.write().await;
        for jcb in jcbs {
            match job_map.entry(jcb.id()) {
                Entry::Vacant(entry) => {
                    entry.insert(jcb);
                }
                Entry::Occupied(entry) => {
                    return Err(InternalError::JobAlreadyExists(*entry.key()));
                }
            }
        }
        drop(job_map);
        Ok(())
    }

    /// Gets a job control block from the cache.
    ///
    /// # Returns
    ///
    /// The job control block of the given ID if it exists, [`None`] otherwise.
    pub async fn get(
        &self,
        job_id: JobId,
    ) -> Option<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>> {
        self.jobs.read().await.get(&job_id).cloned()
    }

    /// Looks a job up for a client job request, which must treat a provisional job as absent.
    ///
    /// # Returns
    ///
    /// * [`JobLookup::Visible`] with the job's control block if it is cached and committed.
    /// * [`JobLookup::Provisional`] if it is cached and provisional.
    /// * [`JobLookup::Absent`] if it is not cached.
    pub async fn get_visible(
        &self,
        job_id: JobId,
    ) -> JobLookup<InboundQueueSenderType, TaskInstancePoolConnectorType> {
        match self.get(job_id).await {
            Some(jcb) if jcb.visibility() == Visibility::Committed => JobLookup::Visible(jcb),
            Some(_) => JobLookup::Provisional,
            None => JobLookup::Absent,
        }
    }

    /// # Returns
    ///
    /// The job control blocks that the cache holds at one instant, in no particular order.
    pub async fn snapshot(
        &self,
    ) -> Vec<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>> {
        self.jobs.read().await.values().cloned().collect()
    }

    /// Removes a job control block from the cache.
    ///
    /// # Returns
    ///
    /// The removed job control block if it existed, [`None`] otherwise.
    pub async fn remove(
        &self,
        job_id: JobId,
    ) -> Option<SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>> {
        self.jobs.write().await.remove(&job_id)
    }

    /// Removes multiple job control blocks from the cache.
    ///
    /// # Returns
    ///
    /// The number of job control blocks that existed and were removed.
    pub async fn remove_batch(&self, job_ids: &[JobId]) -> usize {
        let mut jobs = self.jobs.write().await;
        job_ids
            .iter()
            .filter(|job_id| jobs.remove(job_id).is_some())
            .count()
    }

    /// Resends all ready tasks of every job of a [snapshot](Self::snapshot) of the cache to the
    /// inbound queue, skipping the jobs that are provisional at the time of their resend unless
    /// `includes_provisional_jobs`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SharedJobControlBlock::resend_ready_tasks`]'s errors.
    pub async fn resend_ready_tasks(
        &self,
        includes_provisional_jobs: bool,
    ) -> Result<(), StorageServerError> {
        for jcb in self.snapshot().await {
            if includes_provisional_jobs || jcb.visibility() == Visibility::Committed {
                jcb.resend_ready_tasks().await?;
            }
        }
        Ok(())
    }
}

impl<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> Default for JobCache<InboundQueueSenderType, TaskInstancePoolConnectorType>
{
    fn default() -> Self {
        Self::new()
    }
}

/// The outcome of looking a job up in a [`JobCache`] for a client job request.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
pub enum JobLookup<
    InboundQueueSenderType: InboundQueueSender,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    /// The job is cached and committed.
    Visible(SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>),

    /// The job is cached and provisional, so a client job request treats it as absent.
    Provisional,

    /// The job is not cached.
    Absent,
}

type JobMap<InboundQueueSenderType, TaskInstancePoolConnectorType> =
    HashMap<JobId, SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>>;

type SharedJobMap<InboundQueueSenderType, TaskInstancePoolConnectorType> =
    Arc<RwLock<JobMap<InboundQueueSenderType, TaskInstancePoolConnectorType>>>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use spider_core::job::JobState;
    use spider_core::task::DataTypeDescriptor;
    use spider_core::task::ExecutionPolicy;
    use spider_core::task::TaskDescriptor;
    use spider_core::task::TaskGraph as SubmittedTaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::task::ValueTypeDescriptor;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_utils::shutdown::ShutdownHandle;
    use tokio::sync::Semaphore;
    use tokio::sync::mpsc;

    use super::*;
    use crate::cache::error::InternalError;
    use crate::cache::job::SharedJobControlBlock;
    use crate::cache::tree::TreeControlBlock;
    use crate::inbound_queue::InboundQueueSender;
    use crate::job_submission::create_validated_submission;
    use crate::state::test_utils::MockInboundQueueSender;
    use crate::state::test_utils::MockTaskInstancePoolConnector;
    use crate::state::test_utils::create_test_task_graph;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::test_hooks::TestHooks;

    type TestJcb = SharedJobControlBlock<MockInboundQueueSender, MockTaskInstancePoolConnector>;

    /// An inbound queue sender that reports the job of each ready-task send to `sent_job_ids`, then
    /// waits for a permit of `gate` before it returns. Its commit-ready and cleanup-ready sends are
    /// unexpected.
    #[derive(Clone)]
    struct GatedInboundQueueSender {
        sent_job_ids: mpsc::UnboundedSender<JobId>,
        gate: Arc<Semaphore>,
    }

    #[async_trait::async_trait]
    impl InboundQueueSender for GatedInboundQueueSender {
        async fn send_task_ready(
            &self,
            _rg_id: ResourceGroupId,
            job_id: JobId,
            _task_indices: Vec<usize>,
        ) -> Result<(), InternalError> {
            self.sent_job_ids
                .send(job_id)
                .expect("the test should receive the sent job IDs");
            self.gate
                .acquire()
                .await
                .expect("the gate should not be closed")
                .forget();
            Ok(())
        }

        async fn send_commit_ready(
            &self,
            _rg_id: ResourceGroupId,
            _job_id: JobId,
        ) -> Result<(), InternalError> {
            unreachable!("the test's jobs have no commit task")
        }

        async fn send_cleanup_ready(
            &self,
            _rg_id: ResourceGroupId,
            _job_id: JobId,
        ) -> Result<(), InternalError> {
            unreachable!("the test's jobs have no cleanup task")
        }
    }

    type GatedJcb = SharedJobControlBlock<GatedInboundQueueSender, MockTaskInstancePoolConnector>;

    /// # Returns
    ///
    /// The control block of a [`JobState::Running`] job of `job_id` with one ready task, which
    /// publishes through `sender`, committed if `is_committed`.
    ///
    /// # Panics
    ///
    /// Panics if the job's creation or start fails.
    async fn create_running_jcb(
        job_id: JobId,
        sender: GatedInboundQueueSender,
        is_committed: bool,
    ) -> GatedJcb {
        let (jcb, _) = SharedJobControlBlock::create(
            job_id,
            ResourceGroupId::random(),
            create_validated_submission(create_test_task_graph(), create_test_task_graph_input()),
            sender,
            MockTaskInstancePoolConnector,
            TestHooks::default(),
            TreeControlBlock::new(ShutdownHandle::new()).0,
        )
        .await
        .expect("JCB creation should succeed");
        jcb.apply_tree_state(JobState::Ready, JobState::Running)
            .await
            .expect("the job should start");
        if is_committed {
            jcb.mark_committed();
        }
        jcb
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * A gated sender whose gate has `num_permits` permits.
    /// * The receiver of its sent job IDs.
    fn create_gated_sender(
        num_permits: usize,
    ) -> (GatedInboundQueueSender, mpsc::UnboundedReceiver<JobId>) {
        let (sent_job_ids, receiver) = mpsc::unbounded_channel();
        let sender = GatedInboundQueueSender {
            sent_job_ids,
            gate: Arc::new(Semaphore::new(num_permits)),
        };
        (sender, receiver)
    }

    /// # Returns
    ///
    /// The job IDs that `receiver` holds, sorted.
    fn drain_sorted(receiver: &mut mpsc::UnboundedReceiver<JobId>) -> Vec<JobId> {
        let mut job_ids = Vec::new();
        while let Ok(job_id) = receiver.try_recv() {
            job_ids.push(job_id);
        }
        job_ids.sort_unstable_by_key(spider_core::types::id::Id::get);
        job_ids
    }

    async fn create_test_jcb(job_id: JobId) -> TestJcb {
        let bytes_type = DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());
        let mut submitted =
            SubmittedTaskGraph::new(None, None).expect("task graph creation should succeed");
        submitted
            .insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: "test_pkg".to_owned(),
                    task_func: "test_fn".to_owned(),
                },
                execution_policy: Some(ExecutionPolicy::default()),
                inputs: vec![bytes_type.clone()],
                outputs: vec![bytes_type],
                input_sources: None,
                wait_for: Vec::new(),
            })
            .expect("task insertion should succeed");

        let mut task_graph_input_builder = TaskGraphInputBuilder::new();
        task_graph_input_builder
            .append_task_input(&[0u8; 4])
            .expect("task input appending should succeed");
        let job_submission =
            create_validated_submission(submitted, task_graph_input_builder.build());
        SharedJobControlBlock::create(
            job_id,
            ResourceGroupId::random(),
            job_submission,
            MockInboundQueueSender,
            MockTaskInstancePoolConnector,
            TestHooks::default(),
            TreeControlBlock::new(ShutdownHandle::new()).0,
        )
        .await
        .expect("JCB creation should succeed")
        .0
    }

    #[tokio::test]
    async fn job_cache_insert_and_get() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let job_id = JobId::random();

        let jcb = create_test_jcb(job_id).await;
        cache.insert(jcb).await?;

        let result = cache.get(job_id).await;
        assert!(result.is_some(), "inserted JCB should be retrievable");
        Ok(())
    }

    #[tokio::test]
    async fn job_cache_remove_returns_inserted_jcb() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let job_id = JobId::random();

        let jcb = create_test_jcb(job_id).await;
        cache.insert(jcb).await?;

        let removed = cache.remove(job_id).await;
        assert!(removed.is_some(), "remove should return the JCB");

        let result = cache.get(job_id).await;
        assert!(result.is_none(), "JCB should no longer exist after removal");
        Ok(())
    }

    #[tokio::test]
    async fn job_cache_remove_batch_removes_existing_jobs_once() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let first_job_id = JobId::random();
        let second_job_id = JobId::random();
        let missing_job_id = JobId::random();

        cache.insert(create_test_jcb(first_job_id).await).await?;
        cache.insert(create_test_jcb(second_job_id).await).await?;

        let num_removed_jobs = cache
            .remove_batch(&[first_job_id, missing_job_id, second_job_id, second_job_id])
            .await;

        assert_eq!(
            num_removed_jobs, 2,
            "remove_batch should count only existing jobs"
        );
        assert!(
            cache.get(first_job_id).await.is_none(),
            "first job should be removed"
        );
        assert!(
            cache.get(second_job_id).await.is_none(),
            "second job should be removed"
        );
        Ok(())
    }

    #[tokio::test]
    async fn job_cache_get_returns_none_for_nonexistent_job() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let job_id = JobId::random();

        let result = cache.get(job_id).await;
        assert!(
            result.is_none(),
            "get should return None for nonexistent job"
        );
        Ok(())
    }

    #[tokio::test]
    async fn job_cache_insert_duplicate_returns_error() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let job_id = JobId::random();

        let jcb1 = create_test_jcb(job_id).await;
        cache.insert(jcb1).await?;

        let jcb2 = create_test_jcb(job_id).await;
        let result = cache.insert(jcb2).await;
        assert!(
            matches!(
                result,
                Err(StorageServerError::Cache(CacheError::Internal(
                    InternalError::JobAlreadyExists(_)
                )))
            ),
            "insert should return JobAlreadyExists error for duplicate key"
        );
        if let Err(StorageServerError::Cache(CacheError::Internal(
            InternalError::JobAlreadyExists(id),
        ))) = result
        {
            assert_eq!(id, job_id, "error should contain the duplicate job ID");
        }
        Ok(())
    }

    #[tokio::test]
    async fn insert_many_inserts_jcbs_until_an_id_that_is_cached_or_repeated() -> anyhow::Result<()>
    {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let existing_job_id = JobId::random();
        cache.insert(create_test_jcb(existing_job_id).await).await?;

        let duplicated_job_id = JobId::random();
        for job_ids in [
            [JobId::random(), existing_job_id],
            [duplicated_job_id, duplicated_job_id],
        ] {
            let mut jcbs = Vec::new();
            for job_id in job_ids {
                jcbs.push(create_test_jcb(job_id).await);
            }
            let result = cache.insert_many(jcbs).await;
            assert!(
                matches!(
                    result,
                    Err(InternalError::JobAlreadyExists(job_id)) if job_id == job_ids[1]
                ),
                "an insert of {job_ids:?} gave {result:?}"
            );
            assert!(cache.get(job_ids[0]).await.is_some());
        }

        let new_job_ids = [JobId::random(), JobId::random()];
        let mut jcbs = Vec::new();
        for job_id in new_job_ids {
            jcbs.push(create_test_jcb(job_id).await);
        }
        cache.insert_many(jcbs).await?;
        for job_id in new_job_ids {
            assert!(cache.get(job_id).await.is_some());
        }
        Ok(())
    }

    #[tokio::test]
    async fn job_cache_concurrent_insert_get() {
        use tokio_util::task::TaskTracker;

        let cache: Arc<JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector>> =
            Arc::new(JobCache::new());

        let tracker = TaskTracker::new();
        let num_tasks = 10;

        for i in 0..num_tasks {
            let cache = Arc::clone(&cache);
            tracker.spawn(async move {
                let job_id = JobId::random();
                let jcb = create_test_jcb(job_id).await;
                cache
                    .insert(jcb)
                    .await
                    .expect("insert should succeed for new job");

                let result = cache.get(job_id).await;
                assert!(result.is_some(), "task {i} should find inserted JCB");

                let removed = cache.remove(job_id).await;
                assert!(removed.is_some(), "task {i} should remove inserted JCB");

                let result = cache.get(job_id).await;
                assert!(result.is_none(), "task {i} should not find removed JCB");
            });
        }

        tracker.close();
        tracker.wait().await;
    }

    #[tokio::test]
    async fn get_visible_answers_a_cached_job_by_its_visibility() -> anyhow::Result<()> {
        let cache: JobCache<MockInboundQueueSender, MockTaskInstancePoolConnector> =
            JobCache::new();
        let job_id = JobId::random();
        assert!(matches!(cache.get_visible(job_id).await, JobLookup::Absent));

        let jcb = create_test_jcb(job_id).await;
        cache.insert(jcb.clone()).await?;
        assert!(matches!(
            cache.get_visible(job_id).await,
            JobLookup::Provisional
        ));

        jcb.mark_committed();
        assert!(matches!(
            cache.get_visible(job_id).await,
            JobLookup::Visible(visible) if visible.id() == job_id
        ));
        Ok(())
    }

    #[tokio::test]
    async fn resend_ready_tasks_resends_a_provisional_job_only_if_provisional_jobs_are_included()
    -> anyhow::Result<()> {
        let (sender, mut sent_job_ids) = create_gated_sender(Semaphore::MAX_PERMITS);
        let committed_job_id = JobId::from(1);
        let provisional_job_id = JobId::from(2);
        let cache = JobCache::new();
        cache
            .insert(create_running_jcb(committed_job_id, sender.clone(), true).await)
            .await?;
        cache
            .insert(create_running_jcb(provisional_job_id, sender, false).await)
            .await?;

        cache.resend_ready_tasks(false).await?;
        assert_eq!(drain_sorted(&mut sent_job_ids), vec![committed_job_id]);

        cache.resend_ready_tasks(true).await?;
        assert_eq!(
            drain_sorted(&mut sent_job_ids),
            vec![committed_job_id, provisional_job_id]
        );
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn resend_ready_tasks_lets_the_cache_change_while_it_sends() -> anyhow::Result<()> {
        const TIMEOUT: Duration = Duration::from_secs(5);

        let (sender, mut sent_job_ids) = create_gated_sender(0);
        let resent_job_id = JobId::from(1);
        let cache = JobCache::new();
        cache
            .insert(create_running_jcb(resent_job_id, sender.clone(), true).await)
            .await?;
        let gate = Arc::clone(&sender.gate);

        let resend = tokio::spawn({
            let cache = cache.clone();
            async move { cache.resend_ready_tasks(true).await }
        });
        let first_sent_job_id = tokio::time::timeout(TIMEOUT, sent_job_ids.recv()).await?;
        assert_eq!(first_sent_job_id, Some(resent_job_id));

        let inserted_job_id = JobId::from(2);
        tokio::time::timeout(
            TIMEOUT,
            cache.insert(create_running_jcb(inserted_job_id, sender, true).await),
        )
        .await
        .expect("an insert should not wait for a resend's sends")?;
        tokio::time::timeout(TIMEOUT, cache.remove(resent_job_id))
            .await
            .expect("a removal should not wait for a resend's sends");

        gate.add_permits(1);
        tokio::time::timeout(TIMEOUT, resend).await???;
        assert_eq!(
            drain_sorted(&mut sent_job_ids),
            Vec::<JobId>::new(),
            "a job inserted after the resend's snapshot should not be resent"
        );
        Ok(())
    }
}
