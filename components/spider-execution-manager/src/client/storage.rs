//! Storage client trait.
//!
//! The execution manager interacts with the storage server through this trait to register a task
//! instance, fetch its [`ExecutionContext`], and report success or failure.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::time::Duration;

use async_trait::async_trait;
use spider_core::job::submission::TaskSuccessOutcome;
use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::ExecutionContext;
use tokio::sync::Notify;
use tokio::sync::oneshot;
use tokio::time::Instant;

/// Errors returned by [`StorageClient`] operations.
///
/// Includes local request validation failures, the storage server's externally visible failure
/// modes, and connection or serialization failures.
#[derive(Debug, thiserror::Error)]
pub enum StorageResponseError {
    /// The `session_id` carried with the request does not match storage's current session.
    #[error("stale session: {0}")]
    StaleSession(String),

    /// Storage's job cache rejected the operation as stale (e.g. the task or its job has already
    /// terminated).
    #[error("cache stale: {0}")]
    CacheStale(String),

    /// Connection lost, request timeout, or wire-format serialization failure. Callers may back off
    /// and retry.
    #[error("transport error: {0}")]
    Transport(String),

    /// Storage has no room for the report at the moment and hasn't processed it. Callers may back
    /// off and retry.
    #[error("storage busy: {0}")]
    Busy(String),

    /// The storage server returned an otherwise-uncategorized error.
    #[error("storage server: {0}")]
    Server(String),

    /// The input to the operation is invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// The encoded success report exceeds the task instance management service's message limit.
    #[error("success report of {size} bytes exceeds message limit of {limit} bytes")]
    ReportTooLarge { size: u64, limit: u64 },
}

pub struct TaskHold {
    state: Arc<HoldState>,
    deadline: Instant,
}

impl TaskHold {
    #[must_use]
    pub fn create(deadline: Instant) -> (Self, TaskHoldRevoker, oneshot::Receiver<()>) {
        let (start_sender, start_receiver) = oneshot::channel();
        let state = Arc::new(HoldState {
            start_sender: Mutex::new(Some(start_sender)),
            revoked: Notify::new(),
        });
        let revoker = TaskHoldRevoker {
            state: Arc::clone(&state),
        };
        (Self { state, deadline }, revoker, start_receiver)
    }

    #[must_use]
    pub fn start(self) -> bool {
        Instant::now() < self.deadline
            && self
                .state
                .take_start_sender()
                .is_some_and(|start_sender| start_sender.send(()).is_ok())
    }

    pub fn ended(&self) -> impl Future<Output = ()> + Send + 'static {
        let state = Arc::clone(&self.state);
        let deadline = self.deadline;
        async move {
            tokio::select! {
                () = state.revoked.notified() => {}
                () = tokio::time::sleep_until(deadline) => {}
            }
        }
    }
}

impl Drop for TaskHold {
    fn drop(&mut self) {
        drop(self.state.take_start_sender());
    }
}

pub struct TaskHoldRevoker {
    state: Arc<HoldState>,
}

impl TaskHoldRevoker {
    pub fn revoke(self) {
        drop(self.state.take_start_sender());
        self.state.revoked.notify_one();
    }
}

struct HoldState {
    start_sender: Mutex<Option<oneshot::Sender<()>>>,
    revoked: Notify,
}

impl HoldState {
    fn take_start_sender(&self) -> Option<oneshot::Sender<()>> {
        self.start_sender
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

/// Client interface to the storage server.
#[async_trait]
pub trait StorageClient: Send + Sync {
    /// Registers a task instance and fetches its execution context.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The owning job.
    /// * `task_id` - The task being instantiated.
    /// * `em_id` - The identity of the calling execution manager.
    /// * `session_id` - The session id captured from the scheduler assignment, pinned for the
    ///   lifetime of the attempt.
    ///
    /// # Returns
    ///
    /// The [`ExecutionContext`] for the task instance on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageResponseError::StaleSession`] if `session_id` no longer matches storage's current
    ///   session.
    /// * [`StorageResponseError::CacheStale`] if storage's job cache rejected the registration.
    /// * [`StorageResponseError::Transport`] if the connection was lost or timed out.
    /// * [`StorageResponseError::Server`] if storage returned an otherwise-uncategorized error.
    async fn register_task_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
    ) -> Result<ExecutionContext, StorageResponseError>;

    async fn hold_task_instance(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        max_wait: Duration,
    ) -> Result<(ExecutionContext, TaskHold), StorageResponseError>;

    /// Reports successful execution of a task instance.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The owning job.
    /// * `task_id` - The task that ran.
    /// * `task_instance_id` - The task instance that produced the outcome.
    /// * `em_id` - The identity of the calling execution manager.
    /// * `session_id` - The session id captured from the scheduler assignment.
    /// * `outcome` - The successful task outcome.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageResponseError::StaleSession`] if `session_id` no longer matches storage's current
    ///   session.
    /// * [`StorageResponseError::CacheStale`] if storage's job cache rejected the report.
    /// * [`StorageResponseError::Transport`] if the connection was lost or timed out.
    /// * [`StorageResponseError::Busy`] if storage has no room for the report at the moment.
    /// * [`StorageResponseError::Server`] if storage returned an otherwise-uncategorized error.
    /// * [`StorageResponseError::InvalidInput`] if the outcome does not match the task kind, or
    ///   storage rejects the report.
    /// * [`StorageResponseError::ReportTooLarge`] if the encoded report exceeds the service's
    ///   message limit. The report is not sent.
    async fn report_task_success(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        outcome: TaskSuccessOutcome,
    ) -> Result<(), StorageResponseError>;

    /// Reports failed execution of a task instance.
    ///
    /// # Parameters
    ///
    /// * `job_id` - The owning job.
    /// * `task_id` - The task that ran.
    /// * `task_instance_id` - The task instance that produced the outcome.
    /// * `em_id` - The identity of the calling execution manager.
    /// * `session_id` - The session id captured from the scheduler assignment.
    /// * `error_message` - The formatted error message.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageResponseError::StaleSession`] if `session_id` no longer matches storage's current
    ///   session.
    /// * [`StorageResponseError::CacheStale`] if storage's job cache rejected the report.
    /// * [`StorageResponseError::Transport`] if the connection was lost or timed out.
    /// * [`StorageResponseError::Server`] if storage returned an otherwise-uncategorized error.
    async fn report_task_failure(
        &self,
        job_id: JobId,
        task_id: TaskId,
        task_instance_id: TaskInstanceId,
        em_id: ExecutionManagerId,
        session_id: SessionId,
        error_message: String,
    ) -> Result<(), StorageResponseError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_a_hold_that_is_neither_revoked_nor_over_starts() {
        const LONG: Duration = Duration::from_secs(60);

        for (wait, is_revoked, is_lost, can_start) in [
            (LONG, false, false, true),
            (LONG, true, false, false),
            (LONG, false, true, false),
            (Duration::ZERO, false, false, false),
        ] {
            let (hold, revoker, start) = TaskHold::create(Instant::now() + wait);
            let mut start = Some(start);
            if is_revoked {
                revoker.revoke();
            }
            if is_lost {
                start = None;
            }
            assert_eq!(hold.start(), can_start);
            if let Some(start) = start {
                assert_eq!(start.await.is_ok(), can_start);
            }
        }
    }
}
