use std::num::NonZeroUsize;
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
use spider_utils::grpc::retry::backoff;
use spider_utils::shutdown::ShutdownHandle;
use tokio_util::sync::CancellationToken;
use tokio_util::sync::DropGuard;
use tokio_util::task::TaskTracker;

use crate::client::SchedulerClient;
use crate::client::SchedulerResponse;
use crate::client::StorageClient;
use crate::client::StorageResponseError;
use crate::client::TaskHold;
use crate::ledger::RequestLedger;
use crate::liveness::LivenessHandle;
use crate::runtime::MAX_BACKOFF;
use crate::shelf::TaskShelf;

pub struct HeldTask {
    pub response: SchedulerResponse,
    pub execution_context: ExecutionContext,
    pub hold: TaskHold,
    pub planner: Arc<Mutex<AheadPlanner>>,
}

impl HeldTask {
    pub fn start(self) -> Option<(SchedulerResponse, ExecutionContext)> {
        let has_started = self.hold.start();
        record_hold(&self.planner, has_started);
        has_started.then_some((self.response, self.execution_context))
    }

    pub fn give_back(self) {
        drop(self.hold);
        record_hold(&self.planner, false);
    }
}

fn record_hold(planner: &Mutex<AheadPlanner>, has_started: bool) {
    planner
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .record_hold(has_started);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AheadPlan {
    pub delay: Duration,
    pub max_wait: Duration,
    pub num_tasks_per_executor: usize,
}

pub struct AheadPlanner {
    max_wait: Duration,
    last_task: Option<(JobId, Duration)>,
    num_brief_tasks: u32,
    num_skips: u32,
    last_num_skips: u32,
}

impl AheadPlanner {
    pub const fn new(max_wait: Duration) -> Self {
        Self {
            max_wait,
            last_task: None,
            num_brief_tasks: 0,
            num_skips: 0,
            last_num_skips: 0,
        }
    }

    pub fn record(&mut self, job_id: JobId, duration: Duration) {
        if self
            .last_task
            .is_none_or(|(last_job_id, _)| last_job_id != job_id)
            || duration > MAX_BRIEF_DURATION
        {
            self.num_brief_tasks = 0;
        }
        if duration <= MAX_BRIEF_DURATION {
            self.num_brief_tasks = self.num_brief_tasks.saturating_add(1);
        }
        self.last_task = Some((job_id, duration));
    }

    /// # Returns
    ///
    /// Whether the last tasks of the executor belong to the job `job_id` and were so short that
    /// another one can wait behind the next one.
    pub fn has_brief_tasks(&self, job_id: JobId) -> bool {
        self.num_brief_tasks >= MIN_NUM_BRIEF_TASKS
            && self
                .last_task
                .is_some_and(|(last_job_id, _)| last_job_id == job_id)
    }

    pub fn record_hold(&mut self, has_started: bool) {
        self.last_num_skips = if has_started {
            0
        } else {
            (2 * self.last_num_skips).clamp(1, MAX_NUM_SKIPS)
        };
        self.num_skips = self.last_num_skips;
    }

    pub const fn is_skipping(&self) -> bool {
        self.num_skips > 0
    }

    pub fn plan(&mut self, job_id: JobId) -> Option<AheadPlan> {
        if self.max_wait.is_zero() {
            return None;
        }
        if self
            .last_task
            .is_none_or(|(last_job_id, _)| last_job_id != job_id)
        {
            (self.num_skips, self.last_num_skips) = (0, 0);
        } else if self.num_skips > 0 {
            self.num_skips -= 1;
            return None;
        }
        match self.last_task {
            Some((last_job_id, duration)) if last_job_id == job_id => (duration <= self.max_wait)
                .then(|| AheadPlan {
                    delay: duration.saturating_sub(MIN_MARGIN.max(duration / 4)),
                    max_wait: duration.max(MIN_WAIT).min(self.max_wait),
                    num_tasks_per_executor: num_tasks_within(MIN_MARGIN, duration)
                        .saturating_add(1)
                        .min(MAX_NUM_TASKS_PER_EXECUTOR),
                }),
            other_job => {
                let max_wait = (self.max_wait / 5).max(MIN_WAIT).min(self.max_wait);
                other_job
                    .is_none_or(|(_, duration)| duration <= max_wait)
                    .then_some(AheadPlan {
                        delay: Duration::ZERO,
                        max_wait,
                        num_tasks_per_executor: 1,
                    })
            }
        }
    }
}

const MIN_MARGIN: Duration = Duration::from_millis(3);

const MAX_NUM_TASKS_PER_EXECUTOR: usize = 4;

const MIN_WAIT: Duration = Duration::from_millis(10);

const MAX_NUM_SKIPS: u32 = 16;

const MAX_BRIEF_DURATION: Duration = Duration::from_millis(2);

const MIN_NUM_BRIEF_TASKS: u32 = 4;

fn num_tasks_within(time: Duration, task_duration: Duration) -> usize {
    usize::try_from(time.as_micros() / task_duration.as_micros().max(1)).unwrap_or(usize::MAX)
}

pub struct AheadFetcher<SchedulerClientType, StorageClientType> {
    pub job_id: JobId,
    pub em_id: ExecutionManagerId,
    pub resource_group_id: Option<ResourceGroupId>,
    pub num_executors: NonZeroUsize,
    pub scheduler_client: SchedulerClientType,
    pub storage_client: StorageClientType,
    pub session_tracker: SessionTracker,
    pub liveness_handle: LivenessHandle,
    pub request_ledger: RequestLedger,
    pub shelf: TaskShelf,
    pub planner: Arc<Mutex<AheadPlanner>>,
    pub shutdown_handle: ShutdownHandle,
}

impl<SchedulerClientType: SchedulerClient + 'static, StorageClientType: StorageClient + 'static>
    AheadFetcher<SchedulerClientType, StorageClientType>
{
    pub fn spawn(self, plan: AheadPlan, tracker: &TaskTracker) -> DropGuard {
        let is_late = CancellationToken::new();
        tracker.spawn(self.run(plan, is_late.clone(), tracker.clone()));
        is_late.drop_guard()
    }

    async fn run(self, plan: AheadPlan, is_late: CancellationToken, tracker: TaskTracker) {
        let max_num_tasks = plan
            .num_tasks_per_executor
            .saturating_mul(self.num_executors.get());
        let begin = async {
            if !plan.delay.is_zero() {
                tokio::time::sleep(plan.delay).await;
            }
            self.shelf.begin_fetch(max_num_tasks).await
        };
        let mut next_guard = tokio::select! {
            biased;
            () = is_late.cancelled() => return,
            () = self.shutdown_handle.cancelled() => return,
            guard = begin => guard,
        };
        while let Some(guard) = next_guard {
            let held = match self.fetch(plan.max_wait).await {
                Ok(Some(held)) => held,
                result => {
                    guard.end(result.map(|_| ()));
                    return;
                }
            };
            let is_same_job = held.response.task_assignment.job_id == self.job_id;
            let hold_ended = held.hold.ended();
            if let Some(place) = guard.put(held) {
                tracker.spawn(give_back_at_end(
                    self.shelf.clone(),
                    place,
                    hold_ended,
                    self.shutdown_handle.clone(),
                ));
            }
            if !is_same_job || self.has_late_holds() {
                return;
            }
            next_guard = self.shelf.try_begin_fetch(max_num_tasks);
        }
    }

    fn has_late_holds(&self) -> bool {
        self.planner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_skipping()
    }

    async fn fetch(&self, max_wait: Duration) -> Result<Option<HeldTask>, StorageResponseError> {
        let (request, progress) = self.request_ledger.begin_request();
        let result = tokio::select! {
            biased;
            () = self.shutdown_handle.cancelled() => return Ok(None),
            result = self.scheduler_client.next_task_ahead(
                self.em_id,
                self.resource_group_id,
                self.num_executors,
                progress.clone(),
            ) => result,
        };
        let response = match result {
            Ok(response) => {
                self.request_ledger.acknowledge(&progress);
                response
            }
            Err(error) => {
                tracing::warn!(err = ? error, "Scheduler gave no task ahead.");
                None
            }
        };
        let Some(response) = response else {
            self.request_ledger.end_request(request, None);
            return Ok(None);
        };
        if !admit_session(&response, &self.session_tracker, &self.liveness_handle) {
            self.request_ledger.end_request(request, Some(&response));
            return Ok(None);
        }
        self.hold(request, response, max_wait).await
    }

    async fn hold(
        &self,
        request: u64,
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
                    self.request_ledger.end_request(request, Some(&response));
                    return Ok(Some(HeldTask {
                        response,
                        execution_context,
                        hold,
                        planner: Arc::clone(&self.planner),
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
            self.liveness_handle.refresh();
        } else if !matches!(error, StorageResponseError::CacheStale(_)) {
            return Err(error);
        }
        tracing::warn!(
            err = % error,
            job_id = ? assignment.job_id,
            task_id = ? assignment.task_id,
            "Storage rejected a task hold. Dropping the assignment."
        );
        self.request_ledger.end_request(request, Some(&response));
        Ok(None)
    }
}

async fn give_back_at_end(
    shelf: TaskShelf,
    place: u64,
    hold_ended: impl Future<Output = ()> + Send,
    shutdown_handle: ShutdownHandle,
) {
    tokio::select! {
        () = shutdown_handle.cancelled() => {}
        () = hold_ended => {}
    }
    if let Some(held) = shelf.remove(place) {
        held.give_back();
    }
}

pub fn admit_session(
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
        liveness_handle.refresh();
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
    fn more_tasks_per_executor_are_fetched_the_shorter_the_last_one_was() {
        let job_id = JobId::from(1);
        let mut planner = AheadPlanner::new(ms(50));
        for (last_task, expected) in [
            (ms(0), 4),
            (ms(1), 4),
            (ms(2), 2),
            (ms(3), 2),
            (ms(4), 1),
            (ms(50), 1),
        ] {
            planner.record(job_id, last_task);
            let plan = planner.plan(job_id).expect("the task should be fetched");
            assert_eq!(plan.num_tasks_per_executor, expected, "{last_task:?}");
        }
        planner.record(job_id, ms(1));
        let plan = planner
            .plan(JobId::from(2))
            .expect("the task should be fetched");
        assert_eq!(plan.num_tasks_per_executor, 1);
    }

    #[test]
    fn a_job_without_a_known_task_waits_for_a_short_time() {
        let mut planner = AheadPlanner::new(ms(200));
        let unknown = Some(AheadPlan {
            delay: Duration::ZERO,
            max_wait: ms(40),
            num_tasks_per_executor: 1,
        });
        assert_eq!(planner.plan(JobId::from(1)), unknown);
        planner.record(JobId::from(1), Duration::from_secs(10));
        assert_eq!(planner.plan(JobId::from(1)), None);
        assert_eq!(planner.plan(JobId::from(2)), None);
        planner.record(JobId::from(1), ms(40));
        assert_eq!(planner.plan(JobId::from(2)), unknown);
        assert_eq!(AheadPlanner::new(Duration::ZERO).plan(JobId::from(1)), None);
    }

    #[test]
    fn a_task_waits_only_behind_several_brief_ones_of_its_job() {
        let (job_id, other_job_id) = (JobId::from(1), JobId::from(2));
        let mut planner = AheadPlanner::new(ms(50));
        for (task_job_id, duration, expected) in [
            (job_id, ms(1), false),
            (job_id, ms(2), false),
            (job_id, ms(0), false),
            (job_id, ms(1), true),
            (job_id, ms(2), true),
            (job_id, ms(3), false),
            (job_id, ms(1), false),
            (job_id, ms(1), false),
            (job_id, ms(1), false),
            (job_id, ms(1), true),
            (other_job_id, ms(1), false),
            (job_id, ms(1), false),
        ] {
            planner.record(task_job_id, duration);
            assert_eq!(planner.has_brief_tasks(job_id), expected);
            assert!(!planner.has_brief_tasks(other_job_id));
        }
    }

    #[test]
    fn a_job_whose_tasks_are_given_back_is_asked_for_less_often() {
        let job_id = JobId::from(1);
        let mut planner = AheadPlanner::new(ms(50));
        planner.record(job_id, ms(5));
        let num_skips = |planner: &mut AheadPlanner| {
            (0..).take_while(|_| planner.plan(job_id).is_none()).count()
        };
        assert_eq!(num_skips(&mut planner), 0);
        for expected in [1, 2, 4, 8, 16, 16] {
            planner.record_hold(false);
            assert_eq!(num_skips(&mut planner), expected);
        }
        planner.record_hold(true);
        assert_eq!(num_skips(&mut planner), 0);
        planner.record_hold(false);
        assert!(planner.plan(JobId::from(2)).is_some());
        assert_eq!(num_skips(&mut planner), 0);
    }
}
