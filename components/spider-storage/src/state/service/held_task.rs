use std::time::Duration;

use spider_core::task::TaskIndex;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::time::Instant;

use crate::db::DbStorage;
use crate::inbound_queue::InboundQueueSender;
use crate::state::ServiceState;
use crate::state::StorageServerError;
use crate::task_instance_pool::TaskInstancePoolConnector;

/// How much longer than its execution manager storage waits for the start of a held task. A task that
/// has started in time isn't taken back because the message about it is late. Only a manager that
/// neither starts the task nor gives it back makes storage wait for so long.
pub const MAX_START_DELAY: Duration = Duration::from_secs(1);

pub struct HeldTaskRequest {
    pub session_id: SessionId,
    pub job_id: JobId,
    pub task_index: TaskIndex,
    pub execution_manager_id: ExecutionManagerId,
    pub max_wait: Duration,
}

impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> ServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    pub async fn hold_task_instance(
        &self,
        request: HeldTaskRequest,
        start: impl Future<Output = bool> + Send + 'static,
    ) -> Result<(ExecutionContext, mpsc::Receiver<()>), StorageServerError> {
        self.validate_session(request.session_id)?;
        let deadline = Instant::now() + request.max_wait + MAX_START_DELAY;
        let (held_sender, held_receiver) = oneshot::channel();
        let this = self.clone();
        let body = self.spawn_body(async move {
            this.run_held_task(request, deadline, start, held_sender)
                .await
        });
        tokio::select! {
            biased;
            Ok(held) = held_receiver => Ok(held),
            result = body => match result {
                Ok(()) => Err(Self::stopping_error()),
                Err(error) => Err(error),
            },
        }
    }

    async fn run_held_task(
        &self,
        request: HeldTaskRequest,
        deadline: Instant,
        start: impl Future<Output = bool> + Send + 'static,
        held_sender: oneshot::Sender<(ExecutionContext, mpsc::Receiver<()>)>,
    ) -> Result<(), StorageServerError> {
        let HeldTaskRequest {
            job_id,
            task_index,
            execution_manager_id,
            ..
        } = request;
        let task_id = TaskId::Index(task_index);
        let jcb = self.cached_job(job_id).await?;
        let _guard = jcb.held_tasks().hold();
        let execution_context = self
            .create_instance(&jcb, task_id, execution_manager_id)
            .await?;
        let task_instance_id = execution_context.task_instance_id;
        tracing::info!(
            job_id = ? job_id,
            task_id = ? task_id,
            execution_manager_id = ? execution_manager_id,
            task_instance_id = ? task_instance_id,
            "Task instance created for a busy execution manager.",
        );

        let (revoked_sender, revoked_receiver) = mpsc::channel(1);
        if held_sender
            .send((execution_context, revoked_receiver))
            .is_ok()
        {
            let mut start = std::pin::pin!(start);
            let revoke = async {
                jcb.wait_until_not_running().await;
                let _ = revoked_sender.try_send(());
                std::future::pending::<()>().await;
            };
            let has_started = tokio::select! {
                biased;
                has_started = &mut start => has_started,
                () = revoke => false,
                () = tokio::time::sleep_until(deadline) => false,
            };
            if has_started {
                return Ok(());
            }
        }

        tracing::info!(
            job_id = ? job_id,
            task_id = ? task_id,
            execution_manager_id = ? execution_manager_id,
            task_instance_id = ? task_instance_id,
            "Task instance released before its start.",
        );
        Ok(jcb.release_task_instance(task_instance_id).await?)
    }
}
