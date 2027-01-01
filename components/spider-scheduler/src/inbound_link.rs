//! The link through which a scheduler core receives what storage has to schedule.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use serde::Deserialize;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use tokio::select;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_stream::StreamExt;

use crate::error::SchedulerError;
use crate::error::StorageClientError;
use crate::storage_client::SchedulerStorageClient;
use crate::types::InboundBatch;
use crate::types::InboundControl;
use crate::types::InboundEntry;
use crate::types::InboundUpdate;

/// How the scheduler reads what is ready from the storage service.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InboundTransport {
    /// [`Self::LongPoll`] if the storage service supports it, and [`Self::Legacy`] otherwise.
    #[default]
    Auto,

    /// One poll over everything that is ready, which returns as soon as there is an entry.
    LongPoll,

    /// One poll per kind of task, each of which waits for its whole timeout.
    Legacy,

    /// One stream over everything that is ready.
    Stream,
}

/// Reads from the storage service and forwards what it receives to the scheduler core.
///
/// # Type Parameters
///
/// * `StorageClientType` - The storage client used to poll the inbound queue.
pub(crate) struct InboundLink<StorageClientType: SchedulerStorageClient> {
    pub(crate) storage_client: StorageClientType,
    pub(crate) transport: InboundTransport,
    pub(crate) poll_timeout: Duration,
    pub(crate) ready_task_capacity: usize,

    /// The number of tasks buffered by the core.
    pub(crate) num_buffered: Arc<AtomicUsize>,

    pub(crate) num_polls: Arc<AtomicU64>,
    pub(crate) sender: mpsc::Sender<Result<InboundUpdate, SchedulerError>>,
}

impl<StorageClientType: SchedulerStorageClient> InboundLink<StorageClientType> {
    /// Forwards updates until the core is gone, or until an error, which is forwarded as well.
    pub(crate) async fn run(self) {
        if let Err(error) = self.forward_updates().await {
            // The core has already exited if it does not take the error.
            let _ = self.sender.send(Err(error)).await;
        }
    }

    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::forward_long_polls`]'s errors.
    /// * [`Self::forward_legacy_polls`]'s errors.
    /// * [`Self::forward_streams`]'s errors.
    async fn forward_updates(&self) -> Result<(), SchedulerError> {
        match self.transport {
            InboundTransport::Auto => match self.forward_long_polls().await {
                Err(SchedulerError::Storage(StorageClientError::Unsupported)) => {
                    tracing::info!(
                        "The storage service does not support long polls. Polling each kind of \
                         ready task instead."
                    );
                    self.forward_legacy_polls().await
                }
                result => result,
            },
            InboundTransport::LongPoll => self.forward_long_polls().await,
            InboundTransport::Legacy => self.forward_legacy_polls().await,
            InboundTransport::Stream => self.forward_streams().await,
        }
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`SchedulerError::Storage`] if a poll fails for any other reason than its transport.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Backoff::wait`]'s errors.
    async fn forward_long_polls(&self) -> Result<(), SchedulerError> {
        let mut session_id = SessionId::default();
        let mut acked_seq = 0;
        let mut backoff = Backoff::default();
        loop {
            let max_ready = self.num_free_slots();
            let wait = if max_ready == 0 {
                FULL_BUFFER_POLL_TIMEOUT
            } else {
                self.poll_timeout
            };
            let started_at = Instant::now();
            self.num_polls.fetch_add(1, Ordering::Relaxed);
            let result = self
                .storage_client
                .poll_inbound(session_id, acked_seq, max_ready, wait)
                .await
                .and_then(|batch| reject_older_session(batch, session_id));
            let batch = match result {
                Ok(batch) => batch,
                Err(StorageClientError::Transport(message)) => {
                    backoff.wait(started_at, message).await?;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            backoff = Backoff::default();

            let is_new_session = batch.session_id != session_id;
            if is_new_session {
                session_id = batch.session_id;
                acked_seq = 0;
            }
            if batch.seq > 0 {
                acked_seq = batch.seq;
            } else if !is_new_session {
                wait_out_empty_poll(started_at, wait).await;
                continue;
            }
            if self.sender.send(Ok(batch.into())).await.is_err() {
                return Ok(());
            }
        }
    }

    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SchedulerStorageClient::poll_ready`]'s errors.
    /// * [`SchedulerStorageClient::poll_commit_ready`]'s errors.
    /// * [`SchedulerStorageClient::poll_cleanup_ready`]'s errors.
    async fn forward_legacy_polls(&self) -> Result<(), SchedulerError> {
        let mut session_id = SessionId::default();
        loop {
            let max_ready = self.num_free_slots().min(MAX_LEGACY_ENTRIES);
            let started_at = Instant::now();
            self.num_polls
                .fetch_add(if max_ready == 0 { 2 } else { 3 }, Ordering::Relaxed);
            let (ready, commit_ready, cleanup_ready) = tokio::try_join!(
                async {
                    if max_ready == 0 {
                        return Ok((SessionId::default(), Vec::new()));
                    }
                    self.storage_client
                        .poll_ready(max_ready, LEGACY_POLL_TIMEOUT)
                        .await
                },
                self.storage_client
                    .poll_commit_ready(MAX_LEGACY_ENTRIES, LEGACY_POLL_TIMEOUT),
                self.storage_client
                    .poll_cleanup_ready(MAX_LEGACY_ENTRIES, LEGACY_POLL_TIMEOUT),
            )?;

            let mut entries_by_session: BTreeMap<SessionId, Vec<InboundEntry>> = BTreeMap::new();
            for (polled_session_id, entries) in [commit_ready, cleanup_ready, ready] {
                entries_by_session
                    .entry(polled_session_id)
                    .or_default()
                    .extend(entries);
            }
            let mut has_update = false;
            for (polled_session_id, entries) in entries_by_session {
                if polled_session_id < session_id
                    || (polled_session_id == session_id && entries.is_empty())
                {
                    continue;
                }
                session_id = polled_session_id;
                has_update = true;
                let batch = InboundBatch {
                    session_id,
                    entries,
                    ..InboundBatch::default()
                };
                if self.sender.send(Ok(batch.into())).await.is_err() {
                    return Ok(());
                }
            }
            if !has_update {
                wait_out_empty_poll(started_at, LEGACY_POLL_TIMEOUT).await;
            }
        }
    }

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`SchedulerError::Storage`] if a stream fails for any other reason than its transport.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Backoff::wait`]'s errors.
    async fn forward_streams(&self) -> Result<(), SchedulerError> {
        let mut progress = StreamProgress::default();
        let mut backoff = Backoff::default();
        loop {
            let started_at = Instant::now();
            let num_batches_before = progress.num_batches;
            let error = match self.forward_stream(&mut progress).await {
                Ok(()) => return Ok(()),
                Err(StorageClientError::Transport(message)) => message,
                Err(error) => return Err(error.into()),
            };
            if progress.num_batches != num_batches_before {
                backoff = Backoff::default();
            } else if progress.is_open {
                backoff.failing_since = None;
            }
            backoff.wait(started_at, error).await?;
        }
    }

    /// Forwards the batches of one stream until the core is gone.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageClientError::Transport`] if the stream does not open in time, or if it ends.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SchedulerStorageClient::stream_inbound`]'s errors.
    /// * [`reject_older_session`]'s errors.
    ///
    /// ## Forwarded from values
    ///
    /// * The errors of the stream.
    async fn forward_stream(
        &self,
        progress: &mut StreamProgress,
    ) -> Result<(), StorageClientError> {
        progress.is_open = false;
        let (control_sender, control_receiver) =
            watch::channel(progress.to_control(self.num_free_slots()));
        self.num_polls.fetch_add(1, Ordering::Relaxed);
        let mut batches = tokio::time::timeout(
            STREAM_OPEN_TIMEOUT,
            self.storage_client.stream_inbound(control_receiver),
        )
        .await
        .map_err(|_| {
            StorageClientError::Transport("the stream did not open in time".to_owned())
        })??;
        progress.is_open = true;

        loop {
            let credit = control_sender
                .borrow()
                .ready_limit
                .saturating_sub(progress.num_ready);
            let has_low_credit = credit < LOW_STREAM_CREDIT;
            select! {
                batch = batches.next() => {
                    let batch = batch.ok_or_else(|| {
                        StorageClientError::Transport("the stream ended".to_owned())
                    })??;
                    let batch = reject_older_session(batch, progress.session_id)?;
                    if progress.advance(&batch) && self.sender.send(Ok(batch.into())).await.is_err()
                    {
                        return Ok(());
                    }
                }
                () = tokio::time::sleep(FULL_BUFFER_POLL_TIMEOUT), if has_low_credit => {}
            }
            let control = progress.to_control(self.num_free_slots());
            if control_sender.send_if_modified(|current| -> bool {
                let is_modified = *current != control;
                *current = control;
                is_modified
            }) {
                self.num_polls.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn num_free_slots(&self) -> usize {
        self.ready_task_capacity
            .saturating_sub(self.num_buffered.load(Ordering::Relaxed))
    }
}

/// The poll timeout while the core has no room for regular tasks, after which the room is checked
/// again.
const FULL_BUFFER_POLL_TIMEOUT: Duration = Duration::from_millis(10);

const LEGACY_POLL_TIMEOUT: Duration = Duration::from_millis(10);

/// The number of entries requested by one poll of one kind of task.
const MAX_LEGACY_ENTRIES: usize = 65_536;

const MIN_RETRY_DELAY: Duration = Duration::from_millis(10);

const MAX_RETRY_DELAY: Duration = Duration::from_secs(1);

/// The time without any response after which a transport error is no longer retried.
const RETRY_TIMEOUT: Duration = Duration::from_secs(30);

const STREAM_OPEN_TIMEOUT: Duration = Duration::from_secs(5);

/// The number of regular tasks the storage service may still send below which the room for more is
/// checked regularly.
const LOW_STREAM_CREDIT: u64 = 32_768;

/// The shortest time between two polls that return nothing.
const MIN_EMPTY_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// The delay before the next attempt to reach the storage service.
struct Backoff {
    delay: Duration,
    failing_since: Option<Instant>,
}

impl Backoff {
    /// Waits after a transport error of an attempt that began at `started_at`. The delay only grows
    /// while attempts fail faster than it.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageClientError::Transport`] if attempts have failed for [`RETRY_TIMEOUT`].
    async fn wait(
        &mut self,
        started_at: Instant,
        message: String,
    ) -> Result<(), StorageClientError> {
        if self.delay <= started_at.elapsed() {
            self.delay = MIN_RETRY_DELAY;
        }
        let failing_since = *self.failing_since.get_or_insert_with(Instant::now);
        if RETRY_TIMEOUT <= failing_since.elapsed() {
            return Err(StorageClientError::Transport(message));
        }
        tracing::warn!(
            error = % message,
            retry_delay_ms = self.delay.as_millis(),
            "Failed to receive from the storage service. Retrying."
        );
        tokio::time::sleep(self.delay).await;
        self.delay = (self.delay * 2).min(MAX_RETRY_DELAY);
        Ok(())
    }
}

impl Default for Backoff {
    fn default() -> Self {
        Self {
            delay: MIN_RETRY_DELAY,
            failing_since: None,
        }
    }
}

/// What has been received over all streams of a session.
#[derive(Default)]
struct StreamProgress {
    session_id: SessionId,
    acked_seq: u64,
    num_ready: u64,
    num_batches: u64,
    is_open: bool,
}

impl StreamProgress {
    /// # Returns
    ///
    /// Whether `batch` carries anything that has not been received before.
    fn advance(&mut self, batch: &InboundBatch) -> bool {
        self.num_batches += 1;
        let is_new_session = batch.session_id != self.session_id;
        if is_new_session {
            self.session_id = batch.session_id;
            self.acked_seq = 0;
            self.num_ready = 0;
        }
        if batch.seq <= self.acked_seq {
            return is_new_session;
        }
        self.acked_seq = batch.seq;
        let num_ready = batch
            .entries
            .iter()
            .filter(|entry| matches!(entry.task_id, TaskId::Index(_)))
            .count();
        self.num_ready += to_u64(num_ready);
        true
    }

    fn to_control(&self, num_free_slots: usize) -> InboundControl {
        InboundControl {
            session_id: self.session_id,
            acked_seq: self.acked_seq,
            ready_limit: self.num_ready.saturating_add(to_u64(num_free_slots)),
        }
    }
}

fn to_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// # Returns
///
/// `batch` on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`StorageClientError::Transport`] if the batch belongs to a session older than `session_id`,
///   which means that it was not sent by the current storage service.
fn reject_older_session(
    batch: InboundBatch,
    session_id: SessionId,
) -> Result<InboundBatch, StorageClientError> {
    if batch.session_id < session_id {
        return Err(StorageClientError::Transport(format!(
            "response of session {} received in session {session_id}",
            batch.session_id
        )));
    }
    Ok(batch)
}

/// Sleeps after a poll that returned nothing before its timeout, such as one answered by a storage
/// service that is shutting down.
async fn wait_out_empty_poll(started_at: Instant, poll_timeout: Duration) {
    tokio::time::sleep_until(started_at + poll_timeout.min(MIN_EMPTY_POLL_INTERVAL)).await;
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use spider_core::job::JobState;
    use spider_core::task::TaskClass;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SchedulerId;
    use spider_utils::config::Host;
    use tokio::time::timeout;

    use super::*;
    use crate::types::InboundBatchStream;

    const RG_ID: ResourceGroupId = ResourceGroupId::from(1);
    const TIMEOUT: Duration = Duration::from_secs(5);
    const POLL_TIMEOUT: Duration = Duration::from_secs(1);
    const READY_TASK_CAPACITY: usize = 100;

    type LegacyBatches = Mutex<VecDeque<(SessionId, Vec<InboundEntry>)>>;

    type Received = Result<InboundUpdate, SchedulerError>;

    type StreamScript = Vec<Result<InboundBatch, StorageClientError>>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct LongPoll {
        session_id: SessionId,
        acked_seq: u64,
        max_ready: usize,
        wait: Duration,
    }

    /// A storage client that serves scripted responses, then never responds again.
    #[derive(Clone, Default)]
    struct ScriptedStorageClient {
        long_polls: Arc<Mutex<Vec<LongPoll>>>,
        long_poll_results: Arc<Mutex<VecDeque<Result<InboundBatch, StorageClientError>>>>,
        long_poll_duration: Duration,
        ready_results: Arc<LegacyBatches>,
        commit_ready_results: Arc<LegacyBatches>,
        stream_scripts: Arc<Mutex<VecDeque<StreamScript>>>,
        stream_controls: Arc<Mutex<Vec<watch::Receiver<InboundControl>>>>,
    }

    impl ScriptedStorageClient {
        fn with_long_poll_results(results: Vec<Result<InboundBatch, StorageClientError>>) -> Self {
            Self {
                long_poll_results: Arc::new(Mutex::new(results.into())),
                ..Self::default()
            }
        }

        fn long_polls(&self) -> Vec<LongPoll> {
            self.long_polls
                .lock()
                .expect("lock should not be poisoned")
                .clone()
        }
    }

    fn pop<ResultType>(results: &Mutex<VecDeque<ResultType>>) -> Option<ResultType> {
        results
            .lock()
            .expect("lock should not be poisoned")
            .pop_front()
    }

    #[async_trait]
    impl SchedulerStorageClient for ScriptedStorageClient {
        async fn register(
            &self,
            _host: Host,
            _port: u16,
        ) -> Result<SchedulerId, StorageClientError> {
            Ok(SchedulerId::from(0))
        }

        async fn poll_ready(
            &self,
            _max_items: usize,
            _wait: Duration,
        ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
            Ok(pop(&self.ready_results).unwrap_or_default())
        }

        async fn poll_commit_ready(
            &self,
            _max_items: usize,
            _wait: Duration,
        ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
            Ok(pop(&self.commit_ready_results).unwrap_or_default())
        }

        async fn poll_cleanup_ready(
            &self,
            _max_items: usize,
            _wait: Duration,
        ) -> Result<(SessionId, Vec<InboundEntry>), StorageClientError> {
            Ok((0, Vec::new()))
        }

        async fn poll_inbound(
            &self,
            session_id: SessionId,
            acked_seq: u64,
            max_ready: usize,
            wait: Duration,
        ) -> Result<InboundBatch, StorageClientError> {
            self.long_polls
                .lock()
                .expect("lock should not be poisoned")
                .push(LongPoll {
                    session_id,
                    acked_seq,
                    max_ready,
                    wait,
                });
            tokio::time::sleep(self.long_poll_duration).await;
            match pop(&self.long_poll_results) {
                Some(result) => result,
                None => std::future::pending().await,
            }
        }

        async fn stream_inbound(
            &self,
            controls: watch::Receiver<InboundControl>,
        ) -> Result<InboundBatchStream, StorageClientError> {
            self.stream_controls
                .lock()
                .expect("lock should not be poisoned")
                .push(controls);
            let script = pop(&self.stream_scripts);
            let is_last = script.is_none();
            let batches = tokio_stream::iter(script.unwrap_or_default());
            if is_last {
                return Ok(Box::pin(batches.chain(tokio_stream::pending())));
            }
            Ok(Box::pin(batches))
        }

        async fn job_state(&self, _job_id: JobId) -> Result<JobState, StorageClientError> {
            Ok(JobState::Running)
        }
    }

    fn start(
        storage_client: ScriptedStorageClient,
        transport: InboundTransport,
        num_buffered: usize,
    ) -> mpsc::Receiver<Received> {
        let (sender, receiver) = mpsc::channel(2);
        tokio::spawn(
            InboundLink {
                storage_client,
                transport,
                poll_timeout: POLL_TIMEOUT,
                ready_task_capacity: READY_TASK_CAPACITY,
                num_buffered: Arc::new(AtomicUsize::new(num_buffered)),
                num_polls: Arc::default(),
                sender,
            }
            .run(),
        );
        receiver
    }

    async fn receive(receiver: &mut mpsc::Receiver<Received>) -> anyhow::Result<Received> {
        timeout(TIMEOUT, receiver.recv())
            .await?
            .ok_or_else(|| anyhow::anyhow!("the link is gone"))
    }

    fn entry(job_id: u64, task_id: TaskId) -> InboundEntry {
        InboundEntry {
            resource_group_id: RG_ID,
            job_id: JobId::from(job_id),
            task_id,
            class: TaskClass::Regular,
        }
    }

    fn batch(session_id: SessionId, seq: u64) -> InboundBatch {
        InboundBatch {
            session_id,
            seq,
            terminated_job_ids: vec![JobId::from(seq)],
            entries: Vec::new(),
        }
    }

    fn empty_batch(session_id: SessionId) -> InboundBatch {
        InboundBatch {
            session_id,
            ..InboundBatch::default()
        }
    }

    const fn long_poll(session_id: SessionId, acked_seq: u64) -> LongPoll {
        LongPoll {
            session_id,
            acked_seq,
            max_ready: READY_TASK_CAPACITY,
            wait: POLL_TIMEOUT,
        }
    }

    async fn wait_for_long_polls(
        storage_client: &ScriptedStorageClient,
        expected: &[LongPoll],
    ) -> anyhow::Result<()> {
        timeout(TIMEOUT, async {
            while storage_client.long_polls().len() < expected.len() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await?;
        assert_eq!(storage_client.long_polls(), expected);
        Ok(())
    }

    #[tokio::test]
    async fn received_batches_are_acked_per_session() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::with_long_poll_results(vec![
            Ok(empty_batch(5)),
            Ok(batch(5, 1)),
            Ok(empty_batch(5)),
            Ok(batch(5, 2)),
            Ok(empty_batch(6)),
            Ok(batch(6, 1)),
        ]);
        let mut receiver = start(storage_client.clone(), InboundTransport::Auto, 0);
        for expected in [
            empty_batch(5),
            batch(5, 1),
            batch(5, 2),
            empty_batch(6),
            batch(6, 1),
        ] {
            assert_eq!(receive(&mut receiver).await??, expected.into());
        }
        wait_for_long_polls(
            &storage_client,
            &[
                long_poll(0, 0),
                long_poll(5, 0),
                long_poll(5, 1),
                long_poll(5, 1),
                long_poll(5, 2),
                long_poll(6, 0),
                long_poll(6, 1),
            ],
        )
        .await
    }

    #[tokio::test]
    async fn transport_errors_and_older_sessions_are_retried_with_the_same_ack()
    -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::with_long_poll_results(vec![
            Ok(batch(5, 1)),
            Err(StorageClientError::Transport("lost".to_owned())),
            Ok(batch(4, 9)),
            Ok(batch(5, 2)),
        ]);
        let mut receiver = start(storage_client.clone(), InboundTransport::Auto, 0);
        assert_eq!(receive(&mut receiver).await??, batch(5, 1).into());
        assert_eq!(receive(&mut receiver).await??, batch(5, 2).into());
        wait_for_long_polls(
            &storage_client,
            &[
                long_poll(0, 0),
                long_poll(5, 1),
                long_poll(5, 1),
                long_poll(5, 1),
                long_poll(5, 2),
            ],
        )
        .await
    }

    #[tokio::test]
    async fn retry_delay_does_not_grow_if_parked_polls_are_interrupted() -> anyhow::Result<()> {
        const NUM_INTERRUPTIONS: usize = 9;
        const POLL_DURATION: Duration = Duration::from_millis(40);

        let lost = || Err(StorageClientError::Transport("lost".to_owned()));
        let storage_client = ScriptedStorageClient {
            long_poll_duration: POLL_DURATION,
            ..ScriptedStorageClient::with_long_poll_results(
                std::iter::repeat_with(lost)
                    .take(NUM_INTERRUPTIONS)
                    .chain([Ok(batch(5, 1))])
                    .collect(),
            )
        };
        let mut receiver = start(storage_client, InboundTransport::Auto, 0);
        let update = timeout(Duration::from_secs(2), receive(&mut receiver)).await???;
        assert_eq!(update, batch(5, 1).into());
        Ok(())
    }

    #[tokio::test]
    async fn other_errors_stop_the_link() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::with_long_poll_results(vec![Err(
            StorageClientError::Server("stale scheduler".to_owned()),
        )]);
        let mut receiver = start(storage_client, InboundTransport::Auto, 0);
        let result = receive(&mut receiver).await?;
        assert!(
            matches!(
                result,
                Err(SchedulerError::Storage(StorageClientError::Server(_)))
            ),
            "got {result:?}"
        );
        assert!(timeout(TIMEOUT, receiver.recv()).await?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn a_full_buffer_is_polled_without_room_for_tasks() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::default();
        let _receiver = start(
            storage_client.clone(),
            InboundTransport::LongPoll,
            READY_TASK_CAPACITY + 1,
        );
        wait_for_long_polls(
            &storage_client,
            &[LongPoll {
                max_ready: 0,
                wait: FULL_BUFFER_POLL_TIMEOUT,
                ..long_poll(0, 0)
            }],
        )
        .await
    }

    #[tokio::test]
    async fn unsupported_long_poll_selects_legacy_polls() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::with_long_poll_results(vec![Err(
            StorageClientError::Unsupported,
        )]);
        let regular = entry(1, TaskId::Index(3));
        let commit = entry(2, TaskId::Commit);
        for (results, entry) in [
            (&storage_client.ready_results, regular),
            (&storage_client.commit_ready_results, commit),
        ] {
            results
                .lock()
                .expect("lock should not be poisoned")
                .push_back((5, vec![entry]));
        }

        let mut receiver = start(storage_client.clone(), InboundTransport::Auto, 0);
        assert_eq!(
            receive(&mut receiver).await??,
            InboundBatch {
                session_id: 5,
                entries: vec![commit, regular],
                ..InboundBatch::default()
            }
            .into()
        );
        assert_eq!(storage_client.long_polls(), &[long_poll(0, 0)]);
        Ok(())
    }

    #[tokio::test]
    async fn unsupported_long_poll_is_fatal_if_it_is_required() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::with_long_poll_results(vec![Err(
            StorageClientError::Unsupported,
        )]);
        let mut receiver = start(storage_client, InboundTransport::LongPoll, 0);
        let result = receive(&mut receiver).await?;
        assert!(
            matches!(
                result,
                Err(SchedulerError::Storage(StorageClientError::Unsupported))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn broken_stream_is_resumed_without_repeating_a_batch() -> anyhow::Result<()> {
        let with_tasks = |seq: u64, task_ids: &[TaskId]| -> InboundBatch {
            InboundBatch {
                entries: task_ids.iter().map(|task_id| entry(1, *task_id)).collect(),
                ..batch(5, seq)
            }
        };
        let first = with_tasks(1, &[TaskId::Index(0), TaskId::Index(1), TaskId::Commit]);
        let second = with_tasks(2, &[TaskId::Index(2)]);
        let storage_client = ScriptedStorageClient::default();
        storage_client
            .stream_scripts
            .lock()
            .expect("lock should not be poisoned")
            .extend([
                vec![Ok(empty_batch(5)), Ok(first.clone())],
                vec![
                    Ok(first.clone()),
                    Ok(second.clone()),
                    Err(StorageClientError::Transport("lost".to_owned())),
                ],
                vec![Ok(empty_batch(6)), Ok(batch(6, 1))],
            ]);

        let mut receiver = start(storage_client.clone(), InboundTransport::Stream, 10);
        for expected in [empty_batch(5), first, second, empty_batch(6), batch(6, 1)] {
            assert_eq!(receive(&mut receiver).await??, expected.into());
        }
        let last_controls = timeout(TIMEOUT, async {
            loop {
                let controls: Vec<InboundControl> = storage_client
                    .stream_controls
                    .lock()
                    .expect("lock should not be poisoned")
                    .iter()
                    .map(|controls| *controls.borrow())
                    .collect();
                if controls.len() == 4 {
                    return controls;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await?;
        let control = |session_id: SessionId, acked_seq: u64, ready_limit: u64| -> InboundControl {
            InboundControl {
                session_id,
                acked_seq,
                ready_limit,
            }
        };
        assert_eq!(
            last_controls,
            [
                control(5, 1, 92),
                control(5, 2, 93),
                control(6, 1, 90),
                control(6, 1, 90),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn stream_credit_follows_the_free_slots() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::default();
        let num_buffered = Arc::new(AtomicUsize::new(READY_TASK_CAPACITY));
        let (sender, _receiver) = mpsc::channel(2);
        tokio::spawn(
            InboundLink {
                storage_client: storage_client.clone(),
                transport: InboundTransport::Stream,
                poll_timeout: POLL_TIMEOUT,
                ready_task_capacity: READY_TASK_CAPACITY,
                num_buffered: Arc::clone(&num_buffered),
                num_polls: Arc::default(),
                sender,
            }
            .run(),
        );
        let mut controls = timeout(TIMEOUT, async {
            loop {
                if let Some(controls) = storage_client
                    .stream_controls
                    .lock()
                    .expect("lock should not be poisoned")
                    .first()
                {
                    return controls.clone();
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await?;
        assert_eq!(controls.borrow().ready_limit, 0);
        num_buffered.store(40, Ordering::Relaxed);
        timeout(
            TIMEOUT,
            controls.wait_for(|control| control.ready_limit == 60),
        )
        .await??;
        Ok(())
    }

    #[tokio::test]
    async fn unsupported_stream_is_fatal() -> anyhow::Result<()> {
        let storage_client = ScriptedStorageClient::default();
        storage_client
            .stream_scripts
            .lock()
            .expect("lock should not be poisoned")
            .push_back(vec![Err(StorageClientError::Unsupported)]);
        let mut receiver = start(storage_client, InboundTransport::Stream, 0);
        let result = receive(&mut receiver).await?;
        assert!(
            matches!(
                result,
                Err(SchedulerError::Storage(StorageClientError::Unsupported))
            ),
            "got {result:?}"
        );
        Ok(())
    }
}
