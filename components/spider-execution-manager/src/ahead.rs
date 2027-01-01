use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::time::Duration;

use spider_core::session::SessionTracker;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_utils::grpc::retry::backoff;
use spider_utils::shutdown::ShutdownHandle;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::client::SchedulerClient;
use crate::client::SchedulerResponse;
use crate::client::StorageClient;
use crate::client::StorageResponseError;
use crate::client::TaskHold;
use crate::liveness::LivenessHandle;
use crate::runtime::MAX_BACKOFF;

#[derive(Clone, Default)]
pub struct ConsumedAssignments {
    records: Arc<Mutex<VecDeque<TaskAssignmentRecord>>>,
}

impl ConsumedAssignments {
    pub fn push(&self, response: &SchedulerResponse) {
        self.lock().push_back(TaskAssignmentRecord::new(
            response.task_assignment.id,
            response.scheduler_id,
        ));
    }

    pub fn pop(&self) -> Option<TaskAssignmentRecord> {
        self.lock().pop_front()
    }

    pub fn take_all(&self) -> Vec<TaskAssignmentRecord> {
        self.lock().drain(..).collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<TaskAssignmentRecord>> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct HeldTask {
    pub response: SchedulerResponse,
    pub execution_context: ExecutionContext,
    pub hold: TaskHold,
}

impl HeldTask {
    pub fn start(self) -> Option<(SchedulerResponse, ExecutionContext)> {
        self.hold
            .start()
            .then_some((self.response, self.execution_context))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AheadPlan {
    pub delay: Duration,
    pub max_wait: Duration,
}

pub struct AheadPlanner {
    max_wait: Duration,
    last_task: Option<(JobId, Duration)>,
}

impl AheadPlanner {
    pub const fn new(max_wait: Duration) -> Self {
        Self {
            max_wait,
            last_task: None,
        }
    }

    pub const fn record(&mut self, job_id: JobId, duration: Duration) {
        self.last_task = Some((job_id, duration));
    }

    pub fn plan(&self, job_id: JobId) -> Option<AheadPlan> {
        if self.max_wait.is_zero() {
            return None;
        }
        match self.last_task {
            Some((last_job_id, duration)) if last_job_id == job_id => (duration <= self.max_wait)
                .then(|| AheadPlan {
                    delay: duration.saturating_sub(MIN_MARGIN.max(duration / 4)),
                    max_wait: duration.max(MIN_WAIT).min(self.max_wait),
                }),
            _ => Some(AheadPlan {
                delay: Duration::ZERO,
                max_wait: (self.max_wait / 5).max(MIN_WAIT).min(self.max_wait),
            }),
        }
    }
}

const MIN_MARGIN: Duration = Duration::from_millis(3);

const MIN_WAIT: Duration = Duration::from_millis(10);

#[derive(Clone)]
pub struct AheadFetcher<SchedulerClientType, StorageClientType> {
    pub em_id: ExecutionManagerId,
    pub resource_group_id: Option<ResourceGroupId>,
    pub scheduler_client: SchedulerClientType,
    pub storage_client: StorageClientType,
    pub session_tracker: SessionTracker,
    pub liveness_handle: LivenessHandle,
    pub consumed_assignments: ConsumedAssignments,
    pub shutdown_handle: ShutdownHandle,
}

impl<SchedulerClientType: SchedulerClient + 'static, StorageClientType: StorageClient + 'static>
    AheadFetcher<SchedulerClientType, StorageClientType>
{
    pub fn spawn(self, plan: AheadPlan) -> AheadFetch {
        let is_late = CancellationToken::new();
        AheadFetch {
            is_late: is_late.clone(),
            join_handle: tokio::spawn(self.fetch(plan, is_late)),
        }
    }

    async fn fetch(
        self,
        plan: AheadPlan,
        is_late: CancellationToken,
    ) -> Result<Option<HeldTask>, StorageResponseError> {
        if !plan.delay.is_zero() {
            tokio::select! {
                biased;
                () = is_late.cancelled() => return Ok(None),
                () = tokio::time::sleep(plan.delay) => {}
            }
        }
        let response = match self
            .scheduler_client
            .next_task_ahead(
                self.em_id,
                self.resource_group_id,
                self.consumed_assignments.pop(),
            )
            .await
        {
            Ok(Some(response)) => response,
            Ok(None) => return Ok(None),
            Err(error) => {
                tracing::warn!(err = ? error, "Scheduler gave no task ahead.");
                return Ok(None);
            }
        };
        if !admit_session(&response, &self.session_tracker, &self.liveness_handle).await {
            self.consumed_assignments.push(&response);
            return Ok(None);
        }
        self.hold(response, plan.max_wait).await
    }

    async fn hold(
        &self,
        response: SchedulerResponse,
        max_wait: Duration,
    ) -> Result<Option<HeldTask>, StorageResponseError> {
        let assignment = response.task_assignment;
        let TaskId::Index(task_index) = assignment.task_id else {
            return Err(StorageResponseError::InvalidInput(
                "the scheduler assigned a termination task ahead".to_owned(),
            ));
        };
        let mut num_repeats = 0;
        let error = loop {
            let result = tokio::select! {
                biased;
                () = self.shutdown_handle.cancelled() => return Ok(None),
                result = self.storage_client.hold_task_instance(
                    assignment.job_id,
                    task_index,
                    self.em_id,
                    assignment.session_id,
                    max_wait,
                ) => result,
            };
            match result {
                Ok((execution_context, hold)) => {
                    self.consumed_assignments.push(&response);
                    return Ok(Some(HeldTask {
                        response,
                        execution_context,
                        hold,
                    }));
                }
                Err(StorageResponseError::Transport(message)) => {
                    tracing::warn!(
                        err = % message,
                        job_id = ? assignment.job_id,
                        task_id = ? assignment.task_id,
                        num_repeats,
                        "Storage gave no answer to a task hold. Retrying."
                    );
                }
                Err(error) => break error,
            }
            tokio::select! {
                biased;
                () = self.shutdown_handle.cancelled() => return Ok(None),
                () = tokio::time::sleep(backoff(num_repeats, MAX_BACKOFF)) => {}
            }
            num_repeats += 1;
        };
        if matches!(error, StorageResponseError::StaleSession(_)) {
            self.liveness_handle.refresh().await;
        } else if !matches!(error, StorageResponseError::CacheStale(_)) {
            return Err(error);
        }
        tracing::warn!(
            err = % error,
            job_id = ? assignment.job_id,
            task_id = ? assignment.task_id,
            "Storage rejected a task hold. Dropping the assignment."
        );
        self.consumed_assignments.push(&response);
        Ok(None)
    }
}

pub struct AheadFetch {
    is_late: CancellationToken,
    join_handle: JoinHandle<Result<Option<HeldTask>, StorageResponseError>>,
}

impl AheadFetch {
    pub async fn finished(&mut self) -> Result<Option<HeldTask>, StorageResponseError> {
        (&mut self.join_handle)
            .await
            .expect("fetching a task ahead should never panic")
    }

    pub async fn finish(mut self) -> Result<Option<HeldTask>, StorageResponseError> {
        self.is_late.cancel();
        self.finished().await
    }
}

pub async fn admit_session(
    response: &SchedulerResponse,
    session_tracker: &SessionTracker,
    liveness_handle: &LivenessHandle,
) -> bool {
    let current_session = session_tracker.current();
    let assignment = &response.task_assignment;
    if assignment.session_id < current_session {
        tracing::warn!(
            bundle_session = assignment.session_id,
            current_session,
            job_id = ? assignment.job_id,
            task_id = ? assignment.task_id,
            "Dropping stale task assignment from the scheduler."
        );
        return false;
    }
    if assignment.session_id > current_session {
        tracing::info!(
            new_session = assignment.session_id,
            "Observed a newer session via the scheduler. Refreshing liveness."
        );
        liveness_handle.refresh().await;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    fn plan_after(max_wait: Duration, last_task: Duration) -> Option<(Duration, Duration)> {
        let job_id = JobId::from(1);
        let mut planner = AheadPlanner::new(max_wait);
        planner.record(job_id, last_task);
        planner.plan(job_id).map(|plan| (plan.delay, plan.max_wait))
    }

    #[test]
    fn the_next_task_is_fetched_shortly_before_the_expected_end() {
        for (last_task, expected) in [
            (ms(1), Some((ms(0), ms(10)))),
            (ms(6), Some((ms(3), ms(10)))),
            (ms(40), Some((ms(30), ms(40)))),
            (ms(50), Some((Duration::from_micros(37_500), ms(50)))),
            (ms(51), None),
        ] {
            assert_eq!(plan_after(ms(50), last_task), expected, "{last_task:?}");
        }
        assert_eq!(plan_after(ms(4), ms(3)), Some((ms(0), ms(4))));
        assert_eq!(plan_after(Duration::ZERO, ms(0)), None);
    }

    #[test]
    fn a_job_without_a_known_task_waits_for_a_short_time() {
        let mut planner = AheadPlanner::new(ms(200));
        let unknown = Some(AheadPlan {
            delay: Duration::ZERO,
            max_wait: ms(40),
        });
        assert_eq!(planner.plan(JobId::from(1)), unknown);
        planner.record(JobId::from(1), Duration::from_secs(10));
        assert_eq!(planner.plan(JobId::from(1)), None);
        assert_eq!(planner.plan(JobId::from(2)), unknown);
        assert_eq!(AheadPlanner::new(Duration::ZERO).plan(JobId::from(1)), None);
    }
}
