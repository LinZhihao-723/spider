//! Integration tests for tasks that an execution manager fetches while its executor is busy.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use spider_core::task::TaskClass;
use spider_core::task::TdlContext;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskAssignmentId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::TaskInput;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::scheduler::TaskAssignment;
use spider_execution_manager::client::SchedulerError;
use spider_execution_manager::client::SchedulerResponse;
use spider_execution_manager::client::StorageResponseError;
use spider_execution_manager::runtime::Runtime;
use spider_execution_manager::runtime::RuntimeConfig;
use spider_execution_manager::runtime::RuntimeError;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::HeldCall;
use test_utils::MockLiveness;
use test_utils::MockScheduler;
use test_utils::MockStorage;
use test_utils::PACKAGE_NAME;
use test_utils::SignalDir;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::task::JoinHandle;
use tokio::time::Instant;

const SESSION_ID: SessionId = 5;

/// An execution manager waits for a fifth of this in the first task of a job.
const MAX_WAIT: Duration = Duration::from_millis(500);

const TIMEOUT: Duration = Duration::from_secs(10);

struct Env {
    scheduler: MockScheduler,
    storage: MockStorage,
    shutdown_handle: ShutdownHandle,
    join_handle: JoinHandle<Result<(), RuntimeError>>,
}

impl Env {
    /// Starts an execution manager whose first task sleeps for `first_ms`. The tasks that it gets
    /// ahead sleep for 1 ms.
    async fn start(
        next_task_max_wait: Duration,
        first_ms: i64,
        hard_timeout_ms: u64,
        holds: Vec<Result<(), StorageResponseError>>,
        job_id: JobId,
    ) -> anyhow::Result<Self> {
        let env = Self::start_pool(1, next_task_max_wait).await?;
        if !holds.is_empty() {
            env.scheduler.push_ahead(assign(job_id));
        }
        env.push_hold_responses(holds);
        env.push_task(job_id, first_ms, hard_timeout_ms);
        Ok(env)
    }

    async fn start_pool(
        num_executors: usize,
        next_task_max_wait: Duration,
    ) -> anyhow::Result<Self> {
        let scheduler = MockScheduler::new();
        let storage = MockStorage::new();
        let (runtime, shutdown_handle) = Runtime::create(
            scheduler.clone(),
            storage.clone(),
            Arc::new(MockLiveness::with_initial_session(SESSION_ID)),
            RuntimeConfig {
                heartbeat_interval: Duration::from_secs(1),
                scheduler_heartbeat_interval: Duration::from_secs(1),
                scheduler_poll_wait_ms: 1_000,
                next_task_max_wait,
                num_executors: NonZeroUsize::new(num_executors).expect("no executor"),
                executor_binary_path: task_executor_bin(),
                package_dir: tdl_package_dir(),
                max_log_line_bytes: NonZeroUsize::MIN.saturating_add(64 * 1024),
                inherited_env: Vec::new(),
                resource_group_credentials: None,
            },
        )
        .await?;
        Ok(Self {
            scheduler,
            storage,
            shutdown_handle,
            join_handle: tokio::spawn(runtime.run()),
        })
    }

    fn push_task(&self, job_id: JobId, millis: i64, hard_timeout_ms: u64) {
        self.push_context(job_id, sleep_for(millis, hard_timeout_ms));
    }

    fn push_context(&self, job_id: JobId, context: ExecutionContext) {
        self.storage.push_register_response(Ok(context));
        self.scheduler.push(Ok(assign(job_id)));
    }

    fn push_context_ahead(&self, job_id: JobId, context: ExecutionContext) {
        self.scheduler.push_ahead(assign(job_id));
        self.storage.push_hold_response(Ok(context));
    }

    async fn run_tasks_one_by_one(&self, job_id: JobId, num_tasks: u64) {
        for _ in 0..num_tasks {
            let num_calls = self.scheduler.call_count();
            self.push_task(job_id, 0, 5_000);
            self.wait_for_idle_calls(num_calls + 1).await;
        }
    }

    fn push_hold_responses(&self, holds: Vec<Result<(), StorageResponseError>>) {
        for hold in holds {
            self.storage
                .push_hold_response(hold.map(|()| sleep_for(1, 5_000)));
        }
    }

    async fn wait_for_registrations(&self, num_registrations: usize) {
        wait_until("the tasks are registered", || {
            self.storage.register_calls().len() == num_registrations
        })
        .await;
    }

    async fn held_call(&self) -> HeldCall {
        let mut held = None;
        wait_until("a task is held", || {
            held = self.storage.pop_held_call();
            held.is_some()
        })
        .await;
        held.expect("a task should be held")
    }

    /// Waits until the execution manager has asked for a task `num_calls` times because it was
    /// idle.
    async fn wait_for_idle_calls(&self, num_calls: u64) {
        wait_until("the scheduler is asked", || {
            self.scheduler.call_count() == num_calls
        })
        .await;
    }

    async fn wait_for_successes(&self, num_successes: usize) {
        wait_until("the tasks are reported", || {
            self.storage.success_reports().len() == num_successes
        })
        .await;
    }

    async fn stop(self) -> anyhow::Result<()> {
        self.shutdown_handle.shut_down_gracefully();
        self.join_handle.await??;
        assert_eq!(self.scheduler.outstanding(), &[]);
        assert!(!self.shutdown_handle.is_fatal());
        Ok(())
    }
}

struct StoppedClock {
    _blocking_task: mpsc::Sender<()>,
}

impl StoppedClock {
    fn new() -> Self {
        let (sender, receiver) = mpsc::channel();
        tokio::task::spawn_blocking(move || receiver.recv());
        tokio::time::pause();
        Self {
            _blocking_task: sender,
        }
    }
}

impl Drop for StoppedClock {
    fn drop(&mut self) {
        tokio::time::resume();
    }
}

fn assign(job_id: JobId) -> SchedulerResponse {
    SchedulerResponse {
        task_assignment: TaskAssignment {
            id: TaskAssignmentId::random(),
            resource_group_id: ResourceGroupId::random(),
            job_id,
            task_id: TaskId::Index(0),
            session_id: SESSION_ID,
            class: TaskClass::Regular,
        },
        scheduler_id: SchedulerId::random(),
    }
}

fn sleep_for(millis: i64, hard_timeout_ms: u64) -> ExecutionContext {
    task_context("sleep_for", single_input(&millis), hard_timeout_ms)
}

fn wait_for_signal(signals: &SignalDir, signal: &str) -> ExecutionContext {
    let inputs = signals.task_inputs(&format!("before {signal}"), &[signal]);
    task_context("signal_and_wait", inputs, 5_000)
}

fn task_context(task_func: &str, inputs: Vec<TaskInput>, hard_timeout_ms: u64) -> ExecutionContext {
    let mut serializer = TaskInputsSerializer::new();
    for input in inputs {
        serializer
            .append(input)
            .expect("input serialization should succeed");
    }
    ExecutionContext {
        task_instance_id: 1,
        tdl_context: TdlContext {
            package: PACKAGE_NAME.to_owned(),
            task_func: task_func.to_owned(),
        },
        timeout_policy: TimeoutPolicy {
            soft_timeout_ms: 1_000,
            hard_timeout_ms,
        },
        serialized_task_io: serializer.release(),
        num_aggregators: 0,
    }
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let start = std::time::Instant::now();
    while !condition() {
        assert!(start.elapsed() < TIMEOUT, "timeout before {what}");
        tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(1)))
            .await
            .expect("sleeping should not panic");
    }
}

async fn wait_for_start(mut held: HeldCall) {
    wait_until("the held task starts", || held.start.try_recv().is_ok()).await;
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_starts_when_the_executor_is_free() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 40, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.start.await?;
    assert!(held.held_at.elapsed() >= Duration::from_millis(20));
    env.wait_for_idle_calls(2).await;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    assert_eq!(env.storage.register_calls().len(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_that_waits_too_long_is_given_back() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 600, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    assert_eq!(held.max_wait, MAX_WAIT / 5);
    assert!(held.start.await.is_err(), "the task should be given back");
    let waited = held.held_at.elapsed();
    assert!(
        waited >= held.max_wait && waited < held.max_wait + Duration::from_millis(100),
        "the task waited for {waited:?}"
    );
    assert!(env.storage.success_reports().is_empty());
    env.wait_for_idle_calls(2).await;
    wait_until("the long task is reported", || {
        env.storage.success_reports().len() == 1
    })
    .await;
    assert_eq!(env.scheduler.ahead_call_count(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_revoked_task_never_starts() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 60, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.revoker.revoke();
    assert!(held.start.await.is_err(), "the task should not start");
    env.wait_for_idle_calls(2).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(env.storage.success_reports().len(), 1);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_starts_after_its_predecessor_was_killed() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 60_000, 50, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    held.start.await?;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 1 && env.storage.failure_reports().len() == 1
    })
    .await;
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_hold_without_an_answer_is_repeated() -> anyhow::Result<()> {
    let lost = || Err(StorageResponseError::Transport("lost".to_owned()));
    let holds = vec![lost(), lost(), Ok(())];
    let env = Env::start(MAX_WAIT, 1, 5_000, holds, JobId::random()).await?;
    env.held_call().await.start.await?;
    wait_until("both tasks are reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_refused_hold_drops_the_assignment() -> anyhow::Result<()> {
    for refusal in [
        StorageResponseError::CacheStale("ended".to_owned()),
        StorageResponseError::StaleSession("6".to_owned()),
    ] {
        let env = Env::start(MAX_WAIT, 20, 5_000, vec![Err(refusal)], JobId::random()).await?;
        env.wait_for_idle_calls(2).await;
        assert_eq!(env.storage.register_calls().len(), 1);
        env.stop().await?;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_shutdown_gives_a_held_task_back() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 50, 5_000, vec![Ok(())], JobId::random()).await?;
    let held = env.held_call().await;
    env.stop().await?;
    assert!(held.start.await.is_err(), "the task should be given back");
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn nothing_is_fetched_ahead_in_jobs_of_long_tasks_or_if_it_is_off() -> anyhow::Result<()> {
    for (max_wait, num_ahead_calls) in [(Duration::from_millis(50), 1), (Duration::ZERO, 0)] {
        let job_id = JobId::random();
        let env = Env::start(max_wait, 80, 5_000, Vec::new(), job_id).await?;
        env.scheduler.push(Ok(assign(job_id)));
        env.storage.push_register_response(Ok(sleep_for(80, 5_000)));
        env.wait_for_idle_calls(3).await;
        assert_eq!(env.scheduler.ahead_call_count(), num_ahead_calls);
        env.stop().await?;
    }
    Ok(())
}

/// The execution manager can't know whether a lost answer had a task. So it tells the scheduler
/// which requests have ended, and which assignments it got.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn lost_answers_of_the_scheduler_are_told_to_it() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let lost = || SchedulerError::Transport("connection reset".to_owned());
    let env = Env::start(MAX_WAIT, 2_500, 10_000, Vec::new(), job_id).await?;
    env.scheduler.push_ahead_error(lost());

    // The task takes long, so only a heartbeat can tell it.
    let start = Instant::now();
    wait_until("a heartbeat tells of both requests", || {
        env.scheduler.num_ended_requests() == 2
    })
    .await;
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(env.scheduler.outstanding(), &[]);
    assert_eq!(env.scheduler.call_count(), 1);

    env.scheduler.push(Err(lost()));
    env.wait_for_idle_calls(3).await;
    assert_eq!(env.scheduler.num_ended_requests(), 3);
    env.stop().await
}

/// A request hasn't ended before its task is registered, however long that takes.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_that_is_being_registered_is_not_reported_as_lost() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 1, 5_000, Vec::new(), JobId::random()).await?;
    env.wait_for_idle_calls(2).await;
    let num_ended_requests = env.scheduler.num_ended_requests();
    env.storage.block_register();
    env.scheduler.push(Ok(assign(JobId::random())));
    let num_heartbeats = env.scheduler.heartbeat_count();
    wait_until("two heartbeats", || {
        env.scheduler.heartbeat_count() >= num_heartbeats + 2
    })
    .await;
    assert_eq!(env.scheduler.num_ended_requests(), num_ended_requests);
    assert_eq!(env.scheduler.outstanding().len(), 1);
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_silent_scheduler_does_not_keep_an_execution_manager() -> anyhow::Result<()> {
    let env = Env::start(MAX_WAIT, 1, 5_000, Vec::new(), JobId::random()).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.fall_silent();
    let (num_heartbeats, num_ahead_calls) = (
        env.scheduler.heartbeat_count(),
        env.scheduler.ahead_call_count(),
    );
    env.scheduler.push(Ok(assign(JobId::random())));
    env.storage.push_register_response(Ok(sleep_for(1, 5_000)));
    wait_until("a heartbeat and a request without an answer", || {
        env.scheduler.heartbeat_count() > num_heartbeats
            && env.scheduler.ahead_call_count() > num_ahead_calls
    })
    .await;
    env.shutdown_handle.shut_down_gracefully();
    tokio::time::timeout(TIMEOUT, env.join_handle).await???;
    Ok(())
}

/// If the scheduler believed that the task is taken, nobody would give it to another execution
/// manager.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_task_ahead_is_taken_only_once_storage_holds_it() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start(MAX_WAIT, 1_500, 5_000, Vec::new(), job_id).await?;
    env.storage.block_hold();
    env.scheduler.push_ahead(assign(job_id));
    wait_until("storage is asked", || env.storage.num_blocked_holds() == 1).await;
    let num_heartbeats = env.scheduler.heartbeat_count();
    wait_until("a heartbeat", || {
        env.scheduler.heartbeat_count() > num_heartbeats
    })
    .await;
    assert_eq!(env.scheduler.num_ended_requests(), 1);
    assert_eq!(env.scheduler.outstanding().len(), 1);
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    assert_eq!(env.scheduler.outstanding().len(), 1);
    Ok(())
}

/// The task lies with the manager, not with the executor that fetched it, which runs for much
/// longer. Nothing is fetched while the other executor waits for a task.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_goes_to_the_first_free_executor() -> anyhow::Result<()> {
    const LONG_MS: i64 = 1_500;

    let job_id = JobId::random();
    let env = Env::start_pool(2, 5 * MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.push_ahead(assign(job_id));
    env.push_hold_responses(vec![Ok(())]);
    env.push_task(job_id, LONG_MS, 5_000);
    let start = Instant::now();
    env.wait_for_registrations(1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(env.scheduler.ahead_call_count(), 0);
    assert_eq!(env.scheduler.open_requests(), 1);

    env.push_task(job_id, 100, 5_000);
    let held = env.held_call().await;
    held.start.await?;
    assert!(held.held_at.elapsed() >= Duration::from_millis(50));
    wait_until("the short tasks are reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    env.wait_for_idle_calls(3).await;
    assert!(start.elapsed() < Duration::from_millis(LONG_MS.unsigned_abs()));
    assert_eq!(env.storage.register_calls().len(), 2);
    assert_eq!(
        env.scheduler.num_executors(),
        &[NonZeroUsize::new(2).expect("not zero")]
    );
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn an_executor_whose_task_ends_while_another_waits_fetches_nothing_ahead()
-> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start_pool(2, MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.push_ahead(assign(job_id));
    for num_idle_calls in 3..6 {
        env.push_task(job_id, 20, 5_000);
        env.wait_for_idle_calls(num_idle_calls).await;
    }
    assert_eq!(env.scheduler.ahead_call_count(), 0);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn at_most_one_task_waits_for_each_executor() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 3;

    let job_id = JobId::random();
    let env = Env::start_pool(NUM_EXECUTORS, 5 * MAX_WAIT).await?;
    for _ in 0..2 * NUM_EXECUTORS {
        env.scheduler.push_ahead(assign(job_id));
        env.push_hold_responses(vec![Ok(())]);
    }
    for millis in [300, 600, 900] {
        env.push_task(job_id, millis, 5_000);
    }
    let mut held = Vec::new();
    for _ in 0..NUM_EXECUTORS {
        held.push(env.held_call().await);
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(env.storage.pop_held_call().is_none());
    assert_eq!(env.scheduler.ahead_call_count(), 3);
    (&mut held[0].start).await?;
    for held in &mut held[1..] {
        assert!(held.start.try_recv().is_err(), "the oldest task is first");
    }
    held.remove(0);
    for held in held {
        held.start.await?;
    }
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    assert_eq!(env.storage.register_calls().len(), NUM_EXECUTORS);
    Ok(())
}

/// Nothing is fetched ahead for the short tasks, as the scheduler has nothing for them.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn four_tasks_wait_for_an_executor_whose_last_task_was_very_short() -> anyhow::Result<()> {
    const NUM_SHORT_TASKS: u64 = 5;
    const NUM_HELD_TASKS: u64 = 4;

    let job_id = JobId::random();
    let signals = SignalDir::new();
    let env = Env::start_pool(1, MAX_WAIT).await?;
    env.wait_for_idle_calls(1).await;
    let clock = StoppedClock::new();
    env.run_tasks_one_by_one(job_id, NUM_SHORT_TASKS).await;
    let num_fetches = env.scheduler.ahead_call_count();
    for _ in 0..=NUM_HELD_TASKS {
        env.scheduler.push_ahead(assign(job_id));
        env.push_hold_responses(vec![Ok(())]);
    }
    env.push_context(job_id, wait_for_signal(&signals, "end"));
    let mut held = Vec::new();
    for _ in 0..NUM_HELD_TASKS {
        held.push(env.held_call().await);
    }
    drop(clock);
    for held in held {
        assert!(held.start.await.is_err(), "the task should be given back");
    }
    assert!(env.storage.pop_held_call().is_none());
    assert_eq!(
        env.scheduler.ahead_call_count(),
        num_fetches + NUM_HELD_TASKS
    );
    assert_eq!(
        env.storage.success_reports().len(),
        usize::try_from(NUM_SHORT_TASKS)?
    );
    signals.raise("end");
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn an_executor_asks_the_scheduler_if_held_tasks_arrive_after_their_end() -> anyhow::Result<()>
{
    const NUM_TASKS: usize = 20;
    const MAX_WAIT: Duration = Duration::from_millis(50);

    let job_id = JobId::random();
    let env = Env::start_pool(1, MAX_WAIT).await?;
    env.wait_for_idle_calls(1).await;
    env.storage.set_hold_response_delay(MAX_WAIT);
    for _ in 0..NUM_TASKS {
        env.scheduler.push_ahead(assign(job_id));
        env.push_hold_responses(vec![Ok(())]);
    }
    env.push_task(job_id, 0, 5_000);
    env.wait_for_idle_calls(2).await;
    assert!(env.scheduler.ahead_call_count() <= 3);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_held_task_starts_behind_the_running_one_after_several_brief_tasks() -> anyhow::Result<()>
{
    const NUM_BRIEF_TASKS: usize = 4;

    let job_id = JobId::random();
    let signals = SignalDir::new();
    let env = Env::start_pool(1, MAX_WAIT).await?;
    env.wait_for_idle_calls(1).await;
    let clock = StoppedClock::new();
    env.run_tasks_one_by_one(job_id, u64::try_from(NUM_BRIEF_TASKS)?)
        .await;
    env.push_context_ahead(job_id, wait_for_signal(&signals, "second"));
    env.push_context_ahead(job_id, sleep_for(0, 5_000));
    env.push_context(job_id, wait_for_signal(&signals, "first"));
    let (second, third) = (env.held_call().await, env.held_call().await);
    signals.raise("first");
    wait_for_start(second).await;
    wait_for_start(third).await;
    env.wait_for_successes(NUM_BRIEF_TASKS + 1).await;
    signals.raise("second");
    env.wait_for_successes(NUM_BRIEF_TASKS + 3).await;
    assert_eq!(env.storage.register_calls().len(), NUM_BRIEF_TASKS + 1);
    drop(clock);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn nothing_more_is_fetched_behind_a_task_of_another_job() -> anyhow::Result<()> {
    let (job_id, other_job_id) = (JobId::random(), JobId::random());
    let signals = SignalDir::new();
    let env = Env::start_pool(1, MAX_WAIT).await?;
    env.wait_for_idle_calls(1).await;
    let clock = StoppedClock::new();
    env.run_tasks_one_by_one(job_id, 1).await;
    let num_fetches = env.scheduler.ahead_call_count();
    env.push_context_ahead(other_job_id, sleep_for(0, 5_000));
    env.push_context_ahead(job_id, sleep_for(0, 5_000));
    env.push_context(job_id, wait_for_signal(&signals, "first"));
    let held = env.held_call().await;
    assert_eq!(held.job_id, other_job_id);
    assert_eq!(env.scheduler.ahead_call_count(), num_fetches + 1);
    signals.raise("first");
    wait_for_start(held).await;
    env.wait_for_successes(4).await;
    drop(clock);
    env.stop().await
}

/// A free executor waits for what another one is fetching, as it gets a task or the turn to ask
/// the scheduler.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_free_executor_waits_for_the_fetch_of_another_one() -> anyhow::Result<()> {
    const LONG_MS: i64 = 1_000;

    for hold in [
        Ok(()),
        Err(StorageResponseError::CacheStale("ended".to_owned())),
    ] {
        let is_held = hold.is_ok();
        let job_id = JobId::random();
        let env = Env::start_pool(2, MAX_WAIT).await?;
        env.wait_for_idle_calls(2).await;
        env.scheduler.push_ahead(assign(job_id));
        // The first answer about the held task is lost, so that the repeat comes after the end of
        // the short task.
        env.push_hold_responses(vec![
            Err(StorageResponseError::Transport("lost".to_owned())),
            hold,
        ]);
        env.push_task(job_id, LONG_MS, 5_000);
        let start = Instant::now();
        env.wait_for_registrations(1).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        env.push_task(job_id, 1, 5_000);
        env.wait_for_registrations(2).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(env.storage.success_reports().len(), 1);
        assert_eq!(env.scheduler.call_count(), 2);
        if is_held {
            env.held_call().await.start.await?;
            wait_until("the held task is reported", || {
                env.storage.success_reports().len() == 2
            })
            .await;
        }
        env.wait_for_idle_calls(3).await;
        assert!(start.elapsed() < Duration::from_millis(LONG_MS.unsigned_abs()));
        assert_eq!(env.scheduler.open_requests(), 1);
        env.stop().await?;
    }
    Ok(())
}

/// Only one of the three executors fetches ahead, as the last task of the other two was too long.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn only_one_of_several_free_executors_waits_for_a_fetch() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 3;
    const MAX_WAIT: Duration = Duration::from_millis(100);

    let job_id = JobId::random();
    let env = Env::start_pool(NUM_EXECUTORS, MAX_WAIT).await?;
    env.wait_for_idle_calls(3).await;
    for _ in 0..NUM_EXECUTORS {
        env.push_task(job_id, 200, 5_000);
    }
    env.wait_for_idle_calls(6).await;
    env.push_task(job_id, 1, 5_000);
    env.wait_for_idle_calls(7).await;
    let num_fetches = env.scheduler.ahead_call_count();

    env.scheduler.push_ahead(assign(job_id));
    let lost = || Err(StorageResponseError::Transport("lost".to_owned()));
    env.push_hold_responses(vec![lost(), lost(), lost(), lost(), Ok(())]);
    for _ in 0..NUM_EXECUTORS {
        env.push_task(job_id, 200, 5_000);
    }
    wait_until("the tasks are reported", || {
        env.storage.success_reports().len() == 7
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(env.storage.pop_held_call().is_none());
    assert_eq!(env.scheduler.ahead_call_count(), num_fetches + 1);
    assert_eq!(env.scheduler.open_requests(), NUM_EXECUTORS - 1);
    env.held_call().await.start.await?;
    wait_until("the held task is reported", || {
        env.storage.success_reports().len() == 8
    })
    .await;
    env.wait_for_idle_calls(10).await;
    assert_eq!(env.scheduler.open_requests(), NUM_EXECUTORS);
    env.stop().await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn an_error_of_a_hold_reaches_an_executor_that_waits_for_it() -> anyhow::Result<()> {
    let holds = vec![
        Err(StorageResponseError::Transport("lost".to_owned())),
        Err(StorageResponseError::InvalidInput(
            "no such task".to_owned(),
        )),
    ];
    let env = Env::start(MAX_WAIT, 1, 5_000, holds, JobId::random()).await?;
    assert!(matches!(
        tokio::time::timeout(TIMEOUT, env.join_handle).await??,
        Err(RuntimeError::StorageResponse(
            StorageResponseError::InvalidInput(_)
        ))
    ));
    assert_eq!(env.scheduler.call_count(), 1);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn an_error_of_a_hold_ends_the_manager_after_all_running_tasks() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start_pool(2, MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.push_ahead(assign(job_id));
    env.push_hold_responses(vec![Err(StorageResponseError::InvalidInput(
        "no such task".to_owned(),
    ))]);
    env.push_task(job_id, 500, 5_000);
    env.wait_for_registrations(1).await;
    env.push_task(job_id, 200, 5_000);
    wait_until("the short task is reported", || {
        env.storage.success_reports().len() == 1
    })
    .await;
    wait_until("the manager stops", || env.shutdown_handle.is_cancelled()).await;
    assert_eq!(env.storage.success_reports().len(), 1);
    assert!(matches!(
        env.join_handle.await?,
        Err(RuntimeError::StorageResponse(
            StorageResponseError::InvalidInput(_)
        ))
    ));
    assert_eq!(env.storage.success_reports().len(), 2);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_shutdown_gives_all_held_tasks_back_before_the_running_ones_end() -> anyhow::Result<()> {
    const NUM_EXECUTORS: usize = 3;

    let job_id = JobId::random();
    let env = Env::start_pool(NUM_EXECUTORS, 5 * MAX_WAIT).await?;
    env.storage
        .set_success_report_delay(Duration::from_millis(200));
    for _ in 0..NUM_EXECUTORS {
        env.scheduler.push_ahead(assign(job_id));
        env.push_hold_responses(vec![Ok(())]);
        env.push_task(job_id, 400, 5_000);
    }
    let mut held = Vec::new();
    for _ in 0..NUM_EXECUTORS {
        held.push(env.held_call().await);
    }
    env.shutdown_handle.shut_down_gracefully();
    for held in held {
        assert!(held.start.await.is_err(), "the task should be given back");
        assert!(held.held_at.elapsed() < Duration::from_millis(300));
    }
    wait_until("the manager leaves the scheduler", || {
        env.scheduler.outstanding().is_empty()
    })
    .await;
    assert!(env.storage.success_reports().is_empty());
    let storage = env.storage.clone();
    env.stop().await?;
    assert_eq!(storage.success_reports().len(), NUM_EXECUTORS);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_killed_task_disturbs_neither_the_held_task_nor_the_other_executor() -> anyhow::Result<()>
{
    let job_id = JobId::random();
    let env = Env::start_pool(2, 5 * MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    env.scheduler.push_ahead(assign(job_id));
    env.push_hold_responses(vec![Ok(())]);
    env.push_task(job_id, 800, 5_000);
    env.push_task(job_id, 60_000, 100);
    env.held_call().await.start.await?;
    wait_until("the held task is reported", || {
        env.storage.success_reports().len() == 1
    })
    .await;
    assert_eq!(env.storage.failure_reports().len(), 1);
    wait_until("the long task is reported", || {
        env.storage.success_reports().len() == 2
    })
    .await;
    env.stop().await
}

/// One executor's request ends while that of the other one stays open.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_lost_answer_of_one_executor_is_told_while_another_one_waits() -> anyhow::Result<()> {
    let lost = || Err(SchedulerError::Transport("connection reset".to_owned()));
    let env = Env::start_pool(2, MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    let mut open_requests = env.scheduler.progress().requests.open_requests;
    open_requests.sort_unstable();
    assert_eq!(open_requests, [1, 2]);

    env.scheduler.push(lost());
    env.wait_for_idle_calls(3).await;
    let requests = env.scheduler.progress().requests;
    assert_eq!(requests.num_requests, 3);
    assert_eq!(requests.open_requests.len(), 2);
    assert!(requests.open_requests.contains(&3));
    assert_eq!(env.scheduler.num_ended_requests(), 1);

    // The first repeat comes at once, the others after a pause.
    for _ in 0..50 {
        env.scheduler.push(lost());
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let num_calls = env.scheduler.call_count();
    assert!((6..20).contains(&num_calls), "{num_calls} calls");
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    Ok(())
}

/// The last executor that waited is still registering its task, so it fetches nothing itself.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_fetch_begins_as_soon_as_no_executor_waits() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start_pool(2, MAX_WAIT).await?;
    env.wait_for_idle_calls(2).await;
    env.push_task(job_id, 500, 5_000);
    env.wait_for_registrations(1).await;
    env.storage.block_register();
    env.scheduler.push_ahead(assign(job_id));
    env.push_hold_responses(vec![Ok(())]);
    env.scheduler.push(Ok(assign(job_id)));
    env.held_call().await;
    assert!(env.storage.success_reports().is_empty());
    env.shutdown_handle.shut_down_gracefully();
    env.join_handle.await??;
    Ok(())
}

/// The second task is much shorter than the first one, so it ends before the fetch that was planned
/// for it.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_fetch_that_is_planned_too_late_never_begins() -> anyhow::Result<()> {
    let job_id = JobId::random();
    let env = Env::start(MAX_WAIT, 200, 5_000, Vec::new(), job_id).await?;
    env.wait_for_idle_calls(2).await;
    assert_eq!(env.scheduler.ahead_call_count(), 1);
    env.push_task(job_id, 1, 5_000);
    env.wait_for_idle_calls(3).await;
    assert_eq!(env.scheduler.ahead_call_count(), 1);
    env.push_task(JobId::random(), 400, 5_000);
    env.wait_for_idle_calls(4).await;
    assert_eq!(env.scheduler.ahead_call_count(), 2);
    env.stop().await
}
