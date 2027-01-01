//! Jobs with aggregators of maps under the policy `adaptive_round_robin`: a real scheduler that
//! polls the storage service over gRPC.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::time::Duration;
use std::time::Instant;

use spider_core::job::JobState;
use spider_core::job::submission::ChildJobSubmission;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
use spider_core::task::TaskClass;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::SchedulerId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignment;
use spider_core::types::scheduler::TaskAssignmentRecord;
use spider_proto_rust::storage::InboundQueueServiceServer;
use spider_proto_rust::storage::JobOrchestrationServiceServer;
use spider_proto_rust::storage::SchedulerRegistrationServiceServer;
use spider_scheduler::GrpcSchedulerStorageClient;
use spider_scheduler::SchedulerRuntimeError;
use spider_scheduler::SchedulerServiceState;
use spider_storage::grpc::GrpcServiceState;
use spider_storage::state::JobCreationConfig;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tonic::transport::Endpoint;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Pairs;
use crate::map_aggregator_test::Report;
use crate::map_aggregator_test::TIMEOUT;
use crate::map_aggregator_test::all_keys;
use crate::map_aggregator_test::range;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::assert_job_result;
use crate::runtime_infra::reached;

const KEY_COUNT: AggregatorDescriptor = AggregatorDescriptor::map_sum(MapResult::KeyCount);

/// How long a scheduler with nothing to dispatch is observed.
const QUIET_TIME: Duration = Duration::from_millis(500);

/// A scheduler with the only execution manager that asks it for tasks.
struct Scheduler {
    runtime: spider_scheduler::Runtime,
    service: SchedulerServiceState,
    execution_manager_id: ExecutionManagerId,
    progress: RequestProgress,
    is_control_only: bool,
}

impl Scheduler {
    async fn start(env: &TestEnv, storage_port: u16) -> anyhow::Result<Self> {
        let config = serde_json::from_value(serde_json::json!({
            "scheduler": {
                "policy": "adaptive_round_robin",
                "config": {"active_job_list_capacity": 1024, "storage_poll_timeout_ms": 1000},
            },
            "advertised_endpoint": {"host": "127.0.0.1", "port": 1},
        }))?;
        let endpoint = Endpoint::from_shared(format!("http://127.0.0.1:{storage_port}"))?;
        let storage_client =
            GrpcSchedulerStorageClient::connect(endpoint, NonZeroUsize::MIN).await?;
        let (runtime, service, _) =
            spider_scheduler::create_runtime(config, storage_client).await?;
        Ok(Self {
            runtime,
            service,
            execution_manager_id: env.execution_manager_id,
            progress: RequestProgress::default(),
            is_control_only: false,
        })
    }

    async fn next(&mut self, wait: Duration) -> anyhow::Result<Option<TaskAssignment>> {
        let requests = &mut self.progress.requests;
        requests.num_requests += 1;
        requests.open_requests = vec![requests.num_requests];
        let assignment = self
            .service
            .next_task(
                self.execution_manager_id,
                None,
                1,
                wait,
                self.progress.clone(),
                false,
                self.is_control_only,
            )
            .await?;
        self.progress.requests.open_requests.clear();
        self.progress.prev_assignments = assignment
            .map(|assignment| TaskAssignmentRecord {
                id: assignment.id,
                from: self.service.scheduler_id(),
            })
            .into_iter()
            .collect();
        Ok(assignment)
    }

    /// Asks for a task and loses the answer.
    async fn lose_next(&mut self) -> anyhow::Result<()> {
        let consumed = self.progress.prev_assignments.clone();
        self.next(TIMEOUT).await?.expect("a task should be left");
        self.progress.prev_assignments = consumed;
        Ok(())
    }

    async fn assert_quiet(&mut self, what: &str) -> anyhow::Result<()> {
        let assignment = self.next(QUIET_TIME).await?;
        assert!(assignment.is_none(), "{what}: {assignment:?}");
        Ok(())
    }
}

/// Serves `env` on `port`, or on any port if it is 0, until its runtime shuts down.
///
/// # Returns
///
/// A tuple on success, containing:
///
/// * The port.
/// * The handle of the server.
async fn serve(
    env: &TestEnv,
    port: u16,
) -> anyhow::Result<(u16, JoinHandle<Result<(), tonic::transport::Error>>)> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    let port = listener.local_addr()?.port();
    let shutdown_handle = env.runtime.get_shutdown_handle();
    let grpc = GrpcServiceState::new(env.service.clone(), shutdown_handle.clone());
    let server = tokio::spawn(
        Server::builder()
            .add_service(InboundQueueServiceServer::new(grpc.clone()))
            .add_service(JobOrchestrationServiceServer::new(grpc.clone()))
            .add_service(SchedulerRegistrationServiceServer::new(grpc))
            .serve_with_incoming_shutdown(TcpIncoming::from(listener), async move {
                shutdown_handle.cancelled().await;
            }),
    );
    Ok((port, server))
}

/// Runs the regular task of `assignment`, which reports `report`.
async fn run_task(env: &TestEnv, assignment: &TaskAssignment, report: Report) {
    let TaskId::Index(task_index) = assignment.task_id else {
        panic!("{assignment:?} should be a regular task");
    };
    let instance_id = env
        .create_instance(assignment.job_id, assignment.task_id)
        .await;
    let result = env
        .report_maps_until_answered(assignment.job_id, task_index, instance_id, report)
        .await;
    assert_job_result(&result, JobState::Running, "a report of a job with maps");
}

async fn num_rows_of(env: &TestEnv, job_id: JobId) -> i64 {
    env.count(&format!(
        "SELECT COUNT(*) FROM `unique_counts` WHERE `job_id` = {};",
        job_id.get()
    ))
    .await
}

async fn assert_no_map_is_left(env: &TestEnv, job_id: JobId, what: &str) {
    let start = Instant::now();
    while num_rows_of(env, job_id).await != 0 {
        assert!(start.elapsed() < TIMEOUT, "{what}: rows are left");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let num_final = env
        .count(&format!(
            "SELECT COUNT(*) FROM `aggregators` WHERE `is_final` AND `job_id` = {};",
            job_id.get()
        ))
        .await;
    assert_eq!(num_final, 0, "{what}");
}

fn times(pairs: Pairs, factor: i64) -> Pairs {
    pairs
        .into_iter()
        .map(|(key, value)| (key, factor * value))
        .collect()
}

/// The only execution manager stays alive and goes on, but every second answer never reaches it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn tasks_whose_answers_are_lost_are_assigned_again() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 50;

    for is_told_by_heartbeat in [false, true] {
        let env = TestEnv::start().await;
        let (port, _server) = serve(&env, 0).await?;
        let mut scheduler = Scheduler::start(&env, port).await?;
        let job_id = env.start_map_job(&MapJob::new(NUM_TASKS, &[MAP])).await;
        let mut task_ids = HashSet::new();
        while task_ids.len() < NUM_TASKS {
            scheduler.lose_next().await?;
            if is_told_by_heartbeat {
                let progress = scheduler.progress.clone();
                scheduler
                    .service
                    .heartbeat(scheduler.execution_manager_id, 1, progress, false)
                    .await?;
            }
            let assignment = scheduler
                .next(TIMEOUT)
                .await?
                .expect("a lost task should be assigned again");
            assert!(task_ids.insert(assignment.task_id), "{assignment:?}");
            run_task(&env, &assignment, Report::of_range(0, 0, 5)).await;
        }
        env.wait_for_job_state(job_id, JobState::Succeeded).await;
        scheduler.assert_quiet("no task is left").await?;
        env.finish().await;
    }
    Ok(())
}

/// The control tasks of a job go to a request that takes only them, and before the tasks of an
/// earlier job, whatever published them: the start of the job, a success, a failure, a lost answer,
/// a soft timeout and a restart of storage. Those of a cancelled job go nowhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn control_tasks_stay_control_tasks() -> anyhow::Result<()> {
    const NUM_REGULAR_TASKS: usize = 300;

    let env = TestEnv::start_with_task_instance_pool(TaskInstancePoolConfig {
        gc_interval_sec: 1,
        ..TaskInstancePoolConfig::default()
    })
    .await;
    let (port, server) = serve(&env, 0).await?;
    let mut scheduler = Scheduler::start(&env, port).await?;
    let start = async |env: &TestEnv, shape: &JobShape| -> anyhow::Result<JobId> {
        let (graph, inputs) = shape.build();
        let job_id = env.register_job(&graph, &inputs).await;
        env.service.start_job(job_id).await?;
        Ok(job_id)
    };
    let regular = JobShape {
        num_tasks: NUM_REGULAR_TASKS,
        ..JobShape::ONE_TASK
    };
    start(&env, &regular).await?;
    let first = scheduler.next(TIMEOUT).await?.expect("a task is ready");
    assert_eq!(first.class, TaskClass::Regular);

    let control = JobShape {
        num_tasks: 3,
        is_chain: true,
        execution_policy: Some(ExecutionPolicy {
            max_num_retry: 5,
            max_num_instances: 2,
            timeout_policy: TimeoutPolicy {
                soft_timeout_ms: 1_000,
                hard_timeout_ms: 30_000,
            },
            class: TaskClass::Control,
        }),
        ..JobShape::ONE_TASK
    };
    let job_id = start(&env, &control).await?;
    let assert_next = async |scheduler: &mut Scheduler, task_index, what: &str| {
        let assignment = scheduler.next(TIMEOUT).await.expect("a request succeeds");
        assert_eq!(
            assignment.map(|next| (next.job_id, next.task_id, next.class)),
            Some((job_id, TaskId::Index(task_index), TaskClass::Control)),
            "{what}"
        );
    };
    tokio::time::sleep(QUIET_TIME).await;
    assert_next(&mut scheduler, 0, "a general request, after the start").await;
    let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
    env.task_failure(job_id, TaskId::Index(0), instance_id, "failure")
        .await?;
    scheduler.is_control_only = true;
    scheduler.lose_next().await?;
    assert_next(&mut scheduler, 0, "after a failure and a lost answer").await;
    env.create_instance(job_id, TaskId::Index(0)).await;
    assert_next(&mut scheduler, 0, "after the soft timeout").await;
    let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
    env.task_success(job_id, 0, instance_id, b"0", Vec::new())
        .await?;
    // The task may have been sent again more than once before it succeeded.
    while let Some(next) = scheduler.next(TIMEOUT).await? {
        assert_eq!(next.class, TaskClass::Control);
        if next.task_id == TaskId::Index(1) {
            break;
        }
    }

    env.runtime.get_shutdown_handle().shut_down_gracefully();
    server.await??;
    let env = env.restart().await;
    let (_, _server) = serve(&env, port).await?;
    let again = loop {
        let next = scheduler.next(TIMEOUT).await?.expect("a task is ready");
        if next.session_id == env.service.session_id() {
            break next;
        }
    };
    assert_eq!(
        (again.job_id, again.task_id, again.class),
        (job_id, TaskId::Index(0), TaskClass::Control)
    );

    let cancelled = start(
        &env,
        &JobShape {
            is_chain: false,
            ..control
        },
    )
    .await?;
    tokio::time::sleep(QUIET_TIME).await;
    env.cancel(cancelled).await?;
    tokio::time::sleep(QUIET_TIME).await;
    scheduler
        .assert_quiet("the other job was cancelled")
        .await?;
    scheduler.is_control_only = false;
    let next = scheduler.next(TIMEOUT).await?.expect("a task is ready");
    assert_eq!(next.class, TaskClass::Regular);
    scheduler.runtime.stop().await?;
    env.finish().await;
    Ok(())
}

/// The control tasks of a submitted job, of its children, and of its continuation go to a request
/// that takes only them, also if the continuation has to wait for its siblings.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn control_tasks_of_all_jobs_of_a_tree_stay_control_tasks() -> anyhow::Result<()> {
    const CONTROL: JobShape = JobShape {
        execution_policy: Some(ExecutionPolicy {
            max_num_retry: 5,
            max_num_instances: 2,
            timeout_policy: TimeoutPolicy {
                soft_timeout_ms: 30_000,
                hard_timeout_ms: 60_000,
            },
            class: TaskClass::Control,
        }),
        ..JobShape::ONE_TASK
    };

    for early_publication in [false, true] {
        let env = TestEnv::start_with_config(TestRuntimeConfig {
            job_creation: JobCreationConfig { early_publication },
            ..TestRuntimeConfig::default()
        })
        .await;
        let (port, _server) = serve(&env, 0).await?;
        let mut scheduler = Scheduler::start(&env, port).await?;
        scheduler.is_control_only = true;
        let mut expect_control_task = async |job_id: JobId, what: &str| {
            let assignment = scheduler.next(TIMEOUT).await.expect("a request succeeds");
            assert_eq!(
                assignment.map(|next| (next.job_id, next.task_id, next.class)),
                Some((job_id, TaskId::Index(0), TaskClass::Control)),
                "{what}"
            );
        };

        let submitted = env
            .submit_compressed_attempt(
                env.resource_group_id,
                CONTROL.child().job,
                SubmissionToken::generate(),
                true,
            )
            .await?;
        let root_id = submitted.job_id;
        expect_control_task(root_id, "the submitted job").await;

        let continuation = ChildJobSubmission {
            is_continuation: true,
            ..CONTROL.child()
        };
        let instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        env.task_success(
            root_id,
            0,
            instance_id,
            b"0",
            vec![JobShape::ONE_TASK.child(), CONTROL.child(), continuation],
        )
        .await?;
        let children = env.children_of(root_id).await;
        let &[regular_id, control_id, continuation_id] = &children[..] else {
            panic!("there should be three children");
        };
        expect_control_task(control_id, "a child").await;
        for child_id in [control_id, regular_id] {
            env.assert_job_state(continuation_id, JobState::Ready).await;
            env.run_task(child_id, 0, b"0").await;
        }
        expect_control_task(continuation_id, "the continuation").await;
        env.run_task(continuation_id, 0, b"0").await;
        env.wait_for_job_state(root_id, JobState::Succeeded).await;
        scheduler.runtime.stop().await?;
        env.finish().await;
    }
    Ok(())
}

/// A job ends badly after some of its rows are stored and while most of its tasks wait in the
/// scheduler. Only the tasks of the other job are dispatched then.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_map_job_that_ends_badly_leaves_the_scheduler_and_no_map() -> anyhow::Result<()> {
    const NUM_BAD_TASKS: usize = 400;
    const NUM_GOOD_TASKS: usize = 100;
    const NUM_KEYS: u64 = 20_000;

    for (is_failure, with_cleanup) in [(true, true), (false, false), (false, true)] {
        let what = format!("failure: {is_failure}, cleanup: {with_cleanup}");
        let env = TestEnv::start_with_map_memory(8).await;
        let (port, _server) = serve(&env, 0).await?;
        let mut scheduler = Scheduler::start(&env, port).await?;
        let bad = env
            .start_map_job(&MapJob {
                with_cleanup,
                ..MapJob::new(NUM_BAD_TASKS, &[MAP])
            })
            .await;
        let good = env
            .start_map_job(&MapJob::new(NUM_GOOD_TASKS, &[MAP]))
            .await;

        let start = Instant::now();
        let mut num_bad = 0;
        let mut num_good = 0;
        let held = loop {
            assert!(start.elapsed() < TIMEOUT, "{what}: rows should be evicted");
            let assignment = scheduler
                .next(TIMEOUT)
                .await?
                .expect("tasks should be left");
            if assignment.job_id == good {
                run_task(&env, &assignment, Report::of_range(0, 0, 5)).await;
                num_good += 1;
                continue;
            }
            if num_bad > 0 && num_rows_of(&env, bad).await > 0 {
                break assignment;
            }
            run_task(
                &env,
                &assignment,
                Report::of_range(0, num_bad * NUM_KEYS, NUM_KEYS),
            )
            .await;
            num_bad += 1;
        };
        assert!(num_good < NUM_GOOD_TASKS, "{what}");

        let instance_id = env.create_instance(bad, held.task_id).await;
        let state = if is_failure {
            env.task_failure(bad, held.task_id, instance_id, "failure")
                .await?
        } else {
            env.cancel(bad).await?
        };
        let expected_state = match (is_failure, with_cleanup) {
            (true, _) => JobState::Failed,
            (false, false) => JobState::Cancelled,
            (false, true) => JobState::CleanupReady,
        };
        assert_eq!(state, expected_state, "{what}");
        let TaskId::Index(held_index) = held.task_id else {
            panic!("{what}: {held:?} should be a regular task");
        };
        let late = env
            .report_maps(bad, held_index, instance_id, Report::of_range(0, 0, 9))
            .await;
        assert!(late.is_err(), "{what}: {late:?}");
        tokio::time::sleep(QUIET_TIME).await;

        let mut num_cleanups = 0;
        while let Some(assignment) = scheduler.next(QUIET_TIME).await? {
            if assignment.job_id == good {
                run_task(&env, &assignment, Report::of_range(0, 0, 5)).await;
                num_good += 1;
                continue;
            }
            assert_eq!(
                (assignment.job_id, assignment.task_id),
                (bad, TaskId::Cleanup),
                "{what}"
            );
            let instance_id = env.create_instance(bad, TaskId::Cleanup).await;
            let result = env.cleanup_success(bad, instance_id).await;
            assert_job_result(&result, JobState::Cancelled, &what);
            num_cleanups += 1;
        }
        assert_eq!(num_good, NUM_GOOD_TASKS, "{what}");
        assert_eq!(
            num_cleanups,
            usize::from(expected_state == JobState::CleanupReady),
            "{what}"
        );
        env.wait_for_job_state(good, JobState::Succeeded).await;
        assert_eq!(
            env.final_pairs(good, 0, 0).await,
            times(range(0, 5), i64::try_from(NUM_GOOD_TASKS)?),
            "{what}"
        );
        assert_no_map_is_left(&env, bad, &what).await;
        assert!(!env.is_fatal(), "{what}");
        scheduler.runtime.stop().await?;
        env.finish().await;
    }
    Ok(())
}

/// A new scheduler takes over while the map of a job whose tasks are all done is stored. It gets
/// none of these tasks, and the commit task only once the map is stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_new_scheduler_gets_no_task_while_a_map_is_stored() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 6;

    let env = TestEnv::start().await;
    let (port, _server) = serve(&env, 0).await?;
    let mut old_scheduler = Scheduler::start(&env, port).await?;
    let job_id = env
        .start_map_job(&MapJob {
            with_commit: true,
            ..MapJob::new(NUM_TASKS, &[MAP])
        })
        .await;
    let pause = env.pause(
        HookPoint::MapAggregator("writer:inserted"),
        HookFilter::default(),
    );
    for _ in 0..NUM_TASKS {
        let assignment = old_scheduler
            .next(TIMEOUT)
            .await?
            .expect("a task should be left");
        run_task(&env, &assignment, Report::of_range(0, 0, 50)).await;
    }
    reached(&pause, 1).await;
    old_scheduler
        .assert_quiet("while the map is stored")
        .await?;

    let mut scheduler = Scheduler::start(&env, port).await?;
    scheduler.assert_quiet("after the takeover").await?;
    assert_eq!(env.service.get_job_state(job_id).await?, JobState::Running);
    pause.release();
    let commit = scheduler
        .next(TIMEOUT)
        .await?
        .expect("the commit task should be dispatched");
    assert_eq!((commit.job_id, commit.task_id), (job_id, TaskId::Commit));
    assert_eq!(env.num_rows().await, 50);
    let instance_id = env.create_instance(job_id, TaskId::Commit).await;
    assert_job_result(
        &env.commit_success(job_id, instance_id).await,
        JobState::Succeeded,
        "the commit",
    );
    scheduler.assert_quiet("after the commit").await?;
    assert_eq!(
        env.final_pairs(job_id, 0, 0).await,
        times(range(0, 50), i64::try_from(NUM_TASKS)?)
    );
    assert!(!env.is_fatal());
    let old_scheduler_result = old_scheduler.runtime.stop().await;
    assert!(
        matches!(old_scheduler_result, Err(SchedulerRuntimeError::Core(_))),
        "{old_scheduler_result:?}"
    );
    scheduler.runtime.stop().await?;
    env.finish().await;
    Ok(())
}

/// A root with two children that add to its maps. Either all succeed, or a task of one child fails
/// while the other child has tasks in the scheduler.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_tree_of_map_jobs_runs_or_stops_as_a_whole() -> anyhow::Result<()> {
    const NUM_ROOT_TASKS: usize = 4;
    const NUM_CHILD_TASKS: usize = 50;

    for is_failure in [false, true] {
        let env = TestEnv::start().await;
        let (port, _server) = serve(&env, 0).await?;
        let mut scheduler = Scheduler::start(&env, port).await?;
        let root = env
            .start_map_job(&MapJob {
                with_commit: true,
                ..MapJob::new(NUM_ROOT_TASKS, &[MAP, KEY_COUNT])
            })
            .await;
        let child = MapJob {
            num_ancestor_aggregators: 2,
            ..MapJob::new(NUM_CHILD_TASKS, &[MAP])
        };
        let mut num_dispatches: HashMap<(JobId, TaskId), usize> = HashMap::new();
        let mut num_child_tasks = 0;
        let mut last_assigned_at = Instant::now();
        loop {
            let Some(assignment) = scheduler.next(QUIET_TIME).await? else {
                if env.service.get_job_state(root).await?.is_terminal() {
                    break;
                }
                assert!(last_assigned_at.elapsed() < TIMEOUT, "the tree should end");
                continue;
            };
            last_assigned_at = Instant::now();
            let TaskAssignment {
                job_id, task_id, ..
            } = assignment;
            *num_dispatches.entry((job_id, task_id)).or_default() += 1;
            if task_id == TaskId::Commit {
                assert_eq!(job_id, root);
                assert_eq!(num_child_tasks, 2 * NUM_CHILD_TASKS);
                let instance_id = env.create_instance(root, TaskId::Commit).await;
                let result = env.commit_success(root, instance_id).await;
                assert_job_result(&result, JobState::Succeeded, "the commit");
            } else if job_id == root {
                let report = Report {
                    children: if task_id == TaskId::Index(0) {
                        vec![child.child(), child.child()]
                    } else {
                        Vec::new()
                    },
                    ..Report::of(&[(0, &[(b"key", 1)]), (1, &[(b"key", 1)])])
                };
                run_task(&env, &assignment, report).await;
            } else if is_failure && num_child_tasks == NUM_CHILD_TASKS {
                let instance_id = env.create_instance(job_id, task_id).await;
                let state = env
                    .task_failure(job_id, task_id, instance_id, "failure")
                    .await?;
                assert_eq!(state, JobState::Failed);
                tokio::time::sleep(QUIET_TIME).await;
                scheduler.assert_quiet("after a child failed").await?;
            } else {
                let report = Report::of(&[
                    (0, &[(b"key", 1)]),
                    (1, &[(b"child", 1)]),
                    (2, &[(b"own", 1)]),
                ]);
                run_task(&env, &assignment, report).await;
                num_child_tasks += 1;
            }
        }
        assert!(
            num_dispatches.values().all(|count| *count == 1),
            "{num_dispatches:?}"
        );

        let children = env.children_of(root).await;
        assert_eq!(children.len(), 2);
        if is_failure {
            env.wait_for_job_state(root, JobState::Failed).await;
            for job_id in [root, children[0], children[1]] {
                assert_no_map_is_left(&env, job_id, "a failed tree").await;
            }
        } else {
            env.wait_for_job_state(root, JobState::Succeeded).await;
            let num_tasks = i64::try_from(NUM_ROOT_TASKS + 2 * NUM_CHILD_TASKS)?;
            assert_eq!(
                env.final_pairs(root, 0, 0).await,
                BTreeMap::from([(b"key".to_vec(), num_tasks)])
            );
            let mut query = all_keys();
            query.limit = Some(0);
            query.with_num_keys = true;
            assert_eq!(env.read_page(root, 1, &query).await?.num_keys, Some(2));
            for child_id in children {
                assert_eq!(
                    env.final_pairs(child_id, 2, 0).await,
                    BTreeMap::from([(b"own".to_vec(), i64::try_from(NUM_CHILD_TASKS)?)])
                );
            }
        }
        assert!(!env.is_fatal());
        scheduler.runtime.stop().await?;
        env.finish().await;
    }
    Ok(())
}

/// Storage restarts in the middle of a job, whose tasks then all run again. The scheduler stays.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn a_scheduler_that_outlives_storage_runs_a_map_job_again() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 40;
    const NUM_TASKS_BEFORE: usize = 15;

    let env = TestEnv::start().await;
    let (port, server) = serve(&env, 0).await?;
    let mut scheduler = Scheduler::start(&env, port).await?;
    let job_id = env.start_map_job(&MapJob::new(NUM_TASKS, &[MAP])).await;
    for _ in 0..NUM_TASKS_BEFORE {
        let assignment = scheduler
            .next(TIMEOUT)
            .await?
            .expect("a task should be left");
        run_task(&env, &assignment, Report::of_range(0, 0, 9)).await;
    }

    let old_session_id = env.service.session_id();
    env.runtime.get_shutdown_handle().shut_down_gracefully();
    server.await??;
    let env = env.restart().await;
    let (_, _server) = serve(&env, port).await?;
    let session_id = env.service.session_id();
    assert_ne!(session_id, old_session_id);
    let mut num_runs = 0;
    let start = Instant::now();
    while env.service.get_job_state(job_id).await? != JobState::Succeeded {
        assert!(start.elapsed() < TIMEOUT, "{num_runs} tasks were run again");
        let Some(assignment) = scheduler.next(Duration::from_millis(100)).await? else {
            continue;
        };
        if assignment.session_id == old_session_id {
            assert_eq!(
                num_runs, 0,
                "a task of the old session after one of the new one"
            );
            continue;
        }
        assert_eq!(assignment.session_id, session_id);
        run_task(&env, &assignment, Report::of_range(0, 0, 9)).await;
        num_runs += 1;
    }
    assert_eq!(num_runs, NUM_TASKS);
    assert_eq!(
        env.final_pairs(job_id, 0, 0).await,
        times(range(0, 9), i64::try_from(NUM_TASKS)?)
    );
    scheduler.runtime.stop().await?;
    env.finish().await;
    Ok(())
}

/// Ends jobs while their maps are at different steps, and collects what storage announces.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_that_ends_badly_while_its_map_is_stored_is_announced_once() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    sqlx::raw_sql(
        "CREATE TRIGGER `refuse` BEFORE INSERT ON `unique_counts` FOR EACH ROW BEGIN IF NEW.`k` = \
         'bad' THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'a bad key'; END IF; END;",
    )
    .execute(&env.pool)
    .await?;
    let mut expected = Vec::new();
    for step in [
        HookPoint::TaskSuccessBeforeMapsApply,
        HookPoint::MapAggregator("end:drained"),
        HookPoint::MapAggregator("writer:inserted"),
        HookPoint::MapAggregator("writer:committed"),
        HookPoint::TaskSuccessBeforeOutputsCommit,
    ] {
        let job_id = env.start_map_job(&MapJob::new(1, &[MAP])).await;
        let instance_id = env.create_instance(job_id, TaskId::Index(0)).await;
        let pause = env.pause(step, HookFilter::default());
        let report =
            tokio::spawn(env.report_maps(job_id, 0, instance_id, Report::of_range(0, 0, 80)));
        reached(&pause, 1).await;
        assert_eq!(env.cancel(job_id).await?, JobState::Cancelled, "{step:?}");
        pause.release();
        report.await??;
        expected.push(job_id);
    }

    let root = env.start_map_job(&MapJob::new(1, &[KEY_COUNT])).await;
    let child = MapJob {
        num_ancestor_aggregators: 1,
        ..MapJob::new(1, &[])
    };
    env.run_map_task(
        root,
        0,
        &Report {
            children: vec![child.child()],
            ..Report::of_range(0, 0, 10)
        },
    )
    .await;
    env.wait_for_job_state(root, JobState::BlockingOnChildren)
        .await;
    let child_id = env.children_of(root).await[0];
    let pause = env.pause(HookPoint::CommitterBeforeMapOutcome, HookFilter::job(root));
    env.run_map_task(child_id, 0, &Report::of_range(0, 5, 10))
        .await;
    reached(&pause, 1).await;
    assert_eq!(env.cancel(root).await?, JobState::Cancelled);
    pause.release();
    expected.push(root);
    if env.row_state(child_id).await == JobState::Cancelled {
        expected.push(child_id);
    }

    let refused = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    env.run_map_task(refused, 0, &Report::of(&[(0, &[(b"bad", 1)])]))
        .await;
    env.wait_for_job_state(refused, JobState::Failed).await;
    expected.push(refused);
    let succeeded = env.start_map_job(&MapJob::new(1, &[MAP])).await;
    env.run_map_task(succeeded, 0, &Report::of_range(0, 0, 3))
        .await;
    env.wait_for_job_state(succeeded, JobState::Succeeded).await;

    let mut announced = Vec::new();
    let mut acked_seq = 0;
    loop {
        let batch = env
            .service
            .poll_inbound(
                SchedulerId::from(1),
                env.service.session_id(),
                acked_seq,
                usize::MAX,
                QUIET_TIME,
            )
            .await?;
        if batch.is_empty() {
            break;
        }
        acked_seq = batch.seq;
        announced.extend(&batch.terminated_job_ids);
    }
    announced.sort_unstable_by_key(JobId::get);
    expected.sort_unstable_by_key(JobId::get);
    assert_eq!(announced, expected);
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}
