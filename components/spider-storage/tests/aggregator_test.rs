//! Aggregators of job trees on `MariaDB`, including restarts and crashes of the storage service.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::time::Duration;

use serde::Serialize;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskIndex;
use spider_core::task::TdlContext;
use spider_core::task::TerminationTaskDescriptor;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_storage::cache::error::CacheError;
use spider_storage::cache::error::StaleStateError;
use spider_storage::db::DbError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::job_submission::CompressedJobSubmission;
use spider_storage::limits::MAX_DEPTH;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;
use spider_utils::wire::WireFrameBuilder;
use sqlx::MySqlPool;

use crate::runtime_infra::JobResult;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::assert_stale;
use crate::runtime_infra::reached;
use crate::runtime_infra::task_outputs;
use crate::runtime_infra::value;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;

const SUM: AggregatorDescriptor = owned(AggregatorOperation::Sum);
const AVE: AggregatorDescriptor = owned(AggregatorOperation::Ave);
const MIN: AggregatorDescriptor = owned(AggregatorOperation::Min);
const MAX: AggregatorDescriptor = owned(AggregatorOperation::Max);
const FIFTH_LARGEST: AggregatorDescriptor = owned(AggregatorOperation::NthLargest { n: FIVE });
const FIFTH_SMALLEST: AggregatorDescriptor = owned(AggregatorOperation::NthSmallest { n: FIVE });

const FIVE: NonZeroU64 = NonZeroU64::MIN.saturating_add(4);

/// The value of a task's only output that no aggregator takes.
const ORDINARY_OUTPUT: &[u8] = &[1, 2, 3, 4];

/// A job of tasks that each take and return one byte-typed value, and also read and update every
/// aggregator of the job.
#[derive(Clone)]
struct AggregatorJob {
    aggregators: Vec<AggregatorDescriptor>,
    num_tasks: usize,

    /// Whether the last task waits for the first one. All other tasks are independent.
    is_last_task_dependent: bool,

    with_commit: bool,
    with_cleanup: bool,
    execution_policy: ExecutionPolicy,
}

impl AggregatorJob {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A job of `num_tasks` independent tasks with `aggregators`, without a commit or a cleanup
    /// task, under the default execution policy.
    fn new(num_tasks: usize, aggregators: &[AggregatorDescriptor]) -> Self {
        Self {
            aggregators: aggregators.to_vec(),
            num_tasks,
            is_last_task_dependent: false,
            with_commit: false,
            with_cleanup: false,
            execution_policy: ExecutionPolicy::default(),
        }
    }

    /// Builds the job.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The task graph.
    /// * The task graph's inputs.
    ///
    /// # Panics
    ///
    /// Panics if the graph fails to build.
    fn build(&self) -> (SubmittedTaskGraph, TaskGraphInput) {
        let termination_task = |task_func: &str| TerminationTaskDescriptor {
            tdl_context: TdlContext {
                package: "test".to_owned(),
                task_func: task_func.to_owned(),
            },
            execution_policy: Some(self.execution_policy.clone()),
        };
        let mut graph = SubmittedTaskGraph::new(
            self.with_commit.then(|| termination_task("commit")),
            self.with_cleanup.then(|| termination_task("cleanup")),
        )
        .expect("task graph creation should succeed");
        let mut positions = vec![DataTypeDescriptor::Value(ValueTypeDescriptor::bytes())];
        for descriptor in &self.aggregators {
            positions.push(DataTypeDescriptor::Aggregator(
                graph
                    .insert_aggregator(*descriptor)
                    .expect("aggregator insertion should succeed"),
            ));
        }
        let mut inputs = TaskGraphInputBuilder::new();
        for task_index in 0..self.num_tasks {
            let is_dependent = self.is_last_task_dependent && task_index + 1 == self.num_tasks;
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: TdlContext {
                        package: "test".to_owned(),
                        task_func: format!("task{task_index}"),
                    },
                    execution_policy: Some(self.execution_policy.clone()),
                    inputs: positions.clone(),
                    outputs: positions.clone(),
                    input_sources: None,
                    wait_for: if is_dependent { vec![0] } else { Vec::new() },
                })
                .expect("task insertion should succeed");
            inputs
                .append_task_input(&[0u8; 4])
                .expect("task input appending should succeed");
        }
        (graph, inputs.build())
    }

    /// # Returns
    ///
    /// The submission of the job as a child.
    ///
    /// # Panics
    ///
    /// Panics if the job fails to compress.
    fn child(&self) -> CompressedJobSubmission {
        let (graph, inputs) = self.build();
        CompressedJobSubmission {
            compressed_serialized_task_graph: compress_task_graph(&graph)
                .expect("task graph compression should succeed"),
            compressed_serialized_job_inputs: compress_job_inputs(&inputs)
                .expect("input compression should succeed"),
        }
    }
}

impl TestEnv {
    /// Registers `job` as a root and starts it.
    ///
    /// # Returns
    ///
    /// The job ID.
    ///
    /// # Panics
    ///
    /// Panics if the start fails.
    async fn start_aggregator_root(&self, job: &AggregatorJob) -> JobId {
        let (graph, inputs) = job.build();
        let job_id = self.register_job(&graph, &inputs).await;
        self.service
            .start_job(job_id)
            .await
            .expect("the job should start");
        job_id
    }

    /// Creates an instance of the task `task_index` of `job_id`, an [`AggregatorJob`].
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The ID of the instance.
    /// * The aggregator values that the instance reads.
    ///
    /// # Panics
    ///
    /// Panics if the instance creation fails or an aggregator value is not a number or nil.
    async fn create_reading_instance(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
    ) -> (TaskInstanceId, Vec<Option<f64>>) {
        let execution_context = self
            .service
            .create_task_instance(
                self.service.session_id(),
                job_id,
                TaskId::Index(task_index),
                self.execution_manager_id,
            )
            .await
            .expect("the instance creation should succeed");
        let inputs = WireFrameBuilder::unframe_payloads(&execution_context.serialized_task_io)
            .expect("the task inputs should be framed");
        let aggregator_values = inputs[1..]
            .iter()
            .map(|payload| {
                rmp_serde::from_slice(payload).expect("an aggregator value should be a number")
            })
            .collect();
        (execution_context.task_instance_id, aggregator_values)
    }

    /// Reports the success of the instance `task_instance_id` of the task `task_index` of `job_id`,
    /// an [`AggregatorJob`], with `contributions` to the job's aggregators and with `children`.
    ///
    /// # Type Parameters
    ///
    /// * `ContributionType` - The type of a contribution.
    ///
    /// # Returns
    ///
    /// The result of the report.
    async fn report<ContributionType: Serialize + Sync>(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        task_instance_id: TaskInstanceId,
        contributions: &[ContributionType],
        children: Vec<CompressedJobSubmission>,
    ) -> JobResult {
        self.service
            .succeed_task_instance(
                self.service.session_id(),
                job_id,
                task_instance_id,
                task_index,
                serialized_outputs(contributions),
                children,
            )
            .await
    }

    /// Runs a new instance of the task `task_index` of `job_id`, an [`AggregatorJob`], to success
    /// with `contributions` and without children.
    ///
    /// # Returns
    ///
    /// The job state that the report returns.
    ///
    /// # Panics
    ///
    /// Panics if the report fails.
    async fn run_aggregator_task(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        contributions: &[Option<i64>],
    ) -> JobState {
        let (task_instance_id, _) = self.create_reading_instance(job_id, task_index).await;
        self.report(
            job_id,
            task_index,
            task_instance_id,
            contributions,
            Vec::new(),
        )
        .await
        .expect("the report should succeed")
    }

    /// Runs the first task of `job_id`, an [`AggregatorJob`] with one aggregator, to success with
    /// `contribution` and `children`.
    ///
    /// # Returns
    ///
    /// The IDs of the registered children, in the order of `children`.
    ///
    /// # Panics
    ///
    /// Panics if the report fails or doesn't register one job per child.
    async fn run_submitting_task(
        &self,
        job_id: JobId,
        contribution: i64,
        children: Vec<CompressedJobSubmission>,
    ) -> Vec<JobId> {
        let num_children = children.len();
        let (task_instance_id, _) = self.create_reading_instance(job_id, 0).await;
        self.report(job_id, 0, task_instance_id, &[contribution], children)
            .await
            .expect("the report should succeed");
        let child_ids = self.children_of(job_id).await;
        assert_eq!(child_ids.len(), num_children);
        child_ids
    }

    /// Creates an instance of the commit task of `job_id`.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The ID of the instance.
    /// * The instance's serialized context.
    ///
    /// # Panics
    ///
    /// Panics if the instance creation fails.
    async fn create_commit_instance(&self, job_id: JobId) -> (TaskInstanceId, Vec<u8>) {
        let execution_context = self
            .service
            .create_task_instance(
                self.service.session_id(),
                job_id,
                TaskId::Commit,
                self.execution_manager_id,
            )
            .await
            .expect("the commit instance creation should succeed");
        (
            execution_context.task_instance_id,
            execution_context.serialized_task_io,
        )
    }

    /// # Returns
    ///
    /// The final values of the aggregators that `job_id` defines.
    ///
    /// # Panics
    ///
    /// Panics if the values are not available.
    async fn final_values(&self, job_id: JobId) -> Vec<(AggregatorId, AggregatorValue)> {
        self.service
            .get_job_aggregator_values(job_id)
            .await
            .expect("the final values should be available")
    }

    /// Asserts that the values of `job_id`, which is in `expected_state`, are not available.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    async fn assert_no_final_values(&self, job_id: JobId, expected_state: JobState, what: &str) {
        assert_eq!(self.row_state(job_id).await, expected_state, "{what}");
        let result = self.service.get_job_aggregator_values(job_id).await;
        assert!(
            matches!(
                &result,
                Err(StorageServerError::Cache(CacheError::StaleState(
                    StaleStateError::JobNotSucceeded(_)
                )) | StorageServerError::Db(DbError::UnexpectedJobState { .. }))
            ),
            "{what}: a job in {expected_state} should have no final values, got {result:?}"
        );
    }

    /// # Returns
    ///
    /// Whether the row of `job_id` stores an aggregator state.
    ///
    /// # Panics
    ///
    /// Panics if the query fails.
    async fn has_aggregator_state(&self, job_id: JobId) -> bool {
        sqlx::query_scalar::<_, bool>(
            "SELECT `serialized_aggregator_state` IS NOT NULL FROM `jobs` WHERE `id` = ?;",
        )
        .bind(job_id)
        .fetch_one(&self.pool)
        .await
        .expect("the aggregator state query should succeed")
    }
}

/// Where a run of a [`Scenario`] restarts the storage service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Interruption {
    None,

    /// After the step with this index.
    After(usize),

    /// After every step.
    AfterEveryStep,

    /// In the step with this index, by a crash after its contributions were applied in memory, if
    /// it has any, before the database write.
    InBeforeWrite(usize),

    /// In the step with this index, by a crash after its database write, before the report is
    /// answered.
    InAfterWrite(usize),
}

/// A step of a [`Scenario`]. Jobs are referred to by their index in [`Scenario::jobs`].
#[derive(Clone, Copy, Debug)]
enum Step {
    /// The success of a task, with the jobs that it submits.
    Task {
        job: usize,
        task_index: TaskIndex,
        children: &'static [usize],
    },

    /// The success of a commit task.
    Commit { job: usize },
}

impl Step {
    /// The index of the step's job.
    const fn job(self) -> usize {
        match self {
            Self::Task { job, .. } | Self::Commit { job } => job,
        }
    }
}

/// A job of a [`Scenario`], with what happened to it so far.
struct ScenarioJob {
    job: AggregatorJob,
    parent: Option<usize>,
    id: Option<JobId>,
    succeeded_tasks: BTreeSet<TaskIndex>,
    is_committed: bool,
}

/// A run of a tree of jobs with aggregators at three depths, step by step, together with a model of
/// what each aggregator should hold.
///
/// Each task contributes a different power of two to every aggregator of its job, so a sum tells
/// which tasks it counts, and the model needs no knowledge of the implementation. An operation with
/// ranges takes that number once and its half twice.
struct Scenario {
    jobs: Vec<ScenarioJob>,
}

impl Scenario {
    const COMMITTING_CHILD: usize = 1;
    const FIRST_GRANDCHILD: usize = 4;
    const LEAF_CHILD: usize = 2;
    const ROOT: usize = 0;
    const SECOND_GRANDCHILD: usize = 5;
    const SLOW_CHILD: usize = 3;
    /// The steps, which take every job through all its states:
    ///
    /// * Jobs whose tasks are partly done, below a blocking parent and as a root.
    /// * Succeeded children below a blocking parent, at two depths.
    /// * A commit-ready child whose own children have succeeded.
    const STEPS: [Step; 10] = [
        Step::Task {
            job: Self::ROOT,
            task_index: 1,
            children: &[],
        },
        Step::Task {
            job: Self::ROOT,
            task_index: 0,
            children: &[Self::COMMITTING_CHILD, Self::LEAF_CHILD, Self::SLOW_CHILD],
        },
        Step::Task {
            job: Self::LEAF_CHILD,
            task_index: 0,
            children: &[],
        },
        Step::Task {
            job: Self::SLOW_CHILD,
            task_index: 0,
            children: &[],
        },
        Step::Task {
            job: Self::COMMITTING_CHILD,
            task_index: 0,
            children: &[Self::FIRST_GRANDCHILD, Self::SECOND_GRANDCHILD],
        },
        Step::Task {
            job: Self::FIRST_GRANDCHILD,
            task_index: 0,
            children: &[],
        },
        Step::Task {
            job: Self::SECOND_GRANDCHILD,
            task_index: 0,
            children: &[],
        },
        Step::Task {
            job: Self::SLOW_CHILD,
            task_index: 1,
            children: &[],
        },
        Step::Commit {
            job: Self::COMMITTING_CHILD,
        },
        Step::Commit { job: Self::ROOT },
    ];

    /// Factory function.
    ///
    /// # Returns
    ///
    /// The scenario before its first step.
    fn new() -> Self {
        let committing = |job: AggregatorJob| AggregatorJob {
            with_commit: true,
            ..job
        };
        let jobs = [
            (
                None,
                committing(AggregatorJob::new(2, &[SUM, AVE, FIFTH_LARGEST])),
            ),
            (
                Some(Self::ROOT),
                committing(AggregatorJob::new(
                    1,
                    &[
                        inherited(SUM, 0),
                        inherited(AVE, 1),
                        inherited(FIFTH_LARGEST, 2),
                        MAX,
                        SUM,
                        FIFTH_SMALLEST,
                    ],
                )),
            ),
            (
                Some(Self::ROOT),
                AggregatorJob::new(1, &[inherited(AVE, 1), inherited(FIFTH_LARGEST, 2), SUM]),
            ),
            (
                Some(Self::ROOT),
                AggregatorJob::new(2, &[inherited(SUM, 0), inherited(FIFTH_LARGEST, 2)]),
            ),
            (
                Some(Self::COMMITTING_CHILD),
                AggregatorJob::new(
                    1,
                    &[
                        inherited(AVE, 1),
                        inherited(FIFTH_LARGEST, 2),
                        inherited(MAX, 3),
                        inherited(SUM, 4),
                        inherited(FIFTH_SMALLEST, 5),
                        MIN,
                    ],
                ),
            ),
            (
                Some(Self::COMMITTING_CHILD),
                AggregatorJob::new(
                    1,
                    &[
                        inherited(SUM, 0),
                        inherited(SUM, 4),
                        inherited(FIFTH_SMALLEST, 5),
                    ],
                ),
            ),
        ];
        Self {
            jobs: jobs
                .into_iter()
                .map(|(parent, job)| ScenarioJob {
                    job,
                    parent,
                    id: None,
                    succeeded_tasks: BTreeSet::new(),
                    is_committed: false,
                })
                .collect(),
        }
    }

    /// Runs every step with restarts at `interruption`. After each step, checks the state of every
    /// job, the values that its next instances read, and the final values of the succeeded jobs.
    ///
    /// # Panics
    ///
    /// Panics if a step fails or a check doesn't hold.
    async fn run(mut self, interruption: Interruption) {
        let mut env = TestEnv::start().await;
        self.jobs[Self::ROOT].id =
            Some(env.start_aggregator_root(&self.jobs[Self::ROOT].job).await);
        for (index, step) in Self::STEPS.into_iter().enumerate() {
            let what = format!("{interruption:?}, step {index}");
            if interruption == Interruption::InBeforeWrite(index) {
                env = self.crash(env, step, false, &what).await;
                self.lose_running_tasks(&env).await;
            }
            if interruption == Interruption::InAfterWrite(index) {
                env = self.crash(env, step, true, &what).await;
                self.record(&env, step).await;
                self.lose_running_tasks(&env).await;
            } else {
                self.start_step(&env, step, &what)
                    .await
                    .unwrap_or_else(|error| panic!("{what}: the step should succeed: {error:?}"));
                self.record(&env, step).await;
            }
            if interruption == Interruption::After(index)
                || interruption == Interruption::AfterEveryStep
            {
                env = env.restart().await;
                self.lose_running_tasks(&env).await;
            }
            self.check(&env, &what).await;
        }

        let env = env.restart().await;
        self.check(&env, &format!("{interruption:?}, at the end"))
            .await;
        env.finish().await;
    }

    /// Crashes the storage service in `step` and restarts it.
    ///
    /// # Returns
    ///
    /// The restarted environment.
    ///
    /// # Panics
    ///
    /// Panics if the step succeeds, or if the crash doesn't fire.
    async fn crash(&self, env: TestEnv, step: Step, is_written: bool, what: &str) -> TestEnv {
        let filter = HookFilter::job(self.id(step.job()));
        let (point, filter, action) = match step {
            _ if is_written => (
                HookPoint::CommitterRoundAfterDbWrite,
                filter,
                HookAction::Panic,
            ),
            Step::Task { .. } => (
                HookPoint::TaskSuccessAfterTcbFlip,
                filter,
                HookAction::Crash,
            ),
            Step::Commit { .. } => (
                HookPoint::CommitterBeforeReceive,
                HookFilter::job(self.id(Self::ROOT)),
                HookAction::Panic,
            ),
        };
        let crash = env.hooks.arm(point, filter, action, HookCount::Once);
        let result = self.start_step(&env, step, what).await;
        assert!(
            result.is_err(),
            "{what}: the crash should fail the step, got {result:?}"
        );
        assert_eq!(crash.hits(), 1, "{what}: the crash");
        drop(crash);
        env.restart().await
    }

    /// Reports the success of `step`'s task, after checking what its instance reads.
    ///
    /// # Returns
    ///
    /// The result of the report.
    ///
    /// # Panics
    ///
    /// Panics if the instance reads other values than the model holds.
    async fn start_step(&self, env: &TestEnv, step: Step, what: &str) -> JobResult {
        match step {
            Step::Task {
                job,
                task_index,
                children,
            } => {
                let job_id = self.id(job);
                let (task_instance_id, values) =
                    env.create_reading_instance(job_id, task_index).await;
                assert_eq!(values, self.values_to_read(job), "{what}: the values read");
                let contribution = contribution(job, task_index);
                let contributions: Vec<_> = self.jobs[job]
                    .job
                    .aggregators
                    .iter()
                    .map(|descriptor| match descriptor.operation {
                        AggregatorOperation::NthLargest { .. }
                        | AggregatorOperation::NthSmallest { .. } => {
                            serde_json::json!([[contribution, 1], [contribution / 2, 2]])
                        }
                        _ => serde_json::json!(contribution),
                    })
                    .collect();
                let children = children
                    .iter()
                    .map(|child| self.jobs[*child].job.child())
                    .collect();
                env.report(
                    job_id,
                    task_index,
                    task_instance_id,
                    &contributions,
                    children,
                )
                .await
            }
            Step::Commit { job } => {
                let job_id = self.id(job);
                let (task_instance_id, context) = env.create_commit_instance(job_id).await;
                assert_eq!(
                    SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&context)
                        .expect("the context should hold aggregator values"),
                    self.expected_final_values(job),
                    "{what}: the values of the commit task"
                );
                env.commit_success(job_id, task_instance_id).await
            }
        }
    }

    /// Records in the model that `step` succeeded.
    ///
    /// # Panics
    ///
    /// Panics if the step didn't register one job per child.
    async fn record(&mut self, env: &TestEnv, step: Step) {
        match step {
            Step::Task {
                job,
                task_index,
                children,
            } => {
                self.jobs[job].succeeded_tasks.insert(task_index);
                if children.is_empty() {
                    return;
                }
                let child_ids = env
                    .service
                    .get_child_job_ids(self.id(job))
                    .await
                    .expect("the child IDs should be available");
                assert_eq!(child_ids.len(), children.len());
                for (child, child_id) in children.iter().zip(child_ids) {
                    self.jobs[*child].id = Some(child_id);
                }
            }
            Step::Commit { job } => self.jobs[job].is_committed = true,
        }
    }

    /// Records in the model that a restart lost the succeeded tasks of the running jobs, then runs
    /// them again.
    ///
    /// # Panics
    ///
    /// Panics if a lost task doesn't succeed again.
    async fn lose_running_tasks(&mut self, env: &TestEnv) {
        for job in 0..self.jobs.len() {
            if self.jobs[job].id.is_none() || self.expected_state(job) != JobState::Running {
                continue;
            }
            let lost_tasks = std::mem::take(&mut self.jobs[job].succeeded_tasks);
            for task_index in lost_tasks {
                let step = Step::Task {
                    job,
                    task_index,
                    children: &[],
                };
                self.start_step(env, step, "a lost task")
                    .await
                    .expect("a lost task should succeed again");
                self.record(env, step).await;
            }
        }
    }

    /// Checks every registered job against the model: its state, and its final values if it has
    /// succeeded, or that they aren't available otherwise.
    ///
    /// # Panics
    ///
    /// Panics if a check doesn't hold.
    async fn check(&self, env: &TestEnv, what: &str) {
        for job in 0..self.jobs.len() {
            let Some(job_id) = self.jobs[job].id else {
                continue;
            };
            let what = format!("{what}, job {job}");
            let expected_state = self.expected_state(job);
            if expected_state == JobState::Succeeded {
                assert_eq!(env.row_state(job_id).await, expected_state, "{what}");
                assert_eq!(
                    env.final_values(job_id).await,
                    self.expected_final_values(job),
                    "{what}: the final values"
                );
            } else {
                env.assert_no_final_values(job_id, expected_state, &what)
                    .await;
            }
        }
    }

    /// # Returns
    ///
    /// The ID of the job `job`.
    ///
    /// # Panics
    ///
    /// Panics if the job is not registered.
    fn id(&self, job: usize) -> JobId {
        self.jobs[job].id.expect("the job should be registered")
    }

    /// # Returns
    ///
    /// The state that the registered job `job` should be in.
    fn expected_state(&self, job: usize) -> JobState {
        let ScenarioJob {
            job:
                AggregatorJob {
                    num_tasks,
                    with_commit,
                    ..
                },
            succeeded_tasks,
            is_committed,
            ..
        } = &self.jobs[job];
        if succeeded_tasks.len() < *num_tasks {
            return JobState::Running;
        }
        let has_active_child = (0..self.jobs.len()).any(|child| {
            self.jobs[child].parent == Some(job)
                && self.expected_state(child) != JobState::Succeeded
        });
        if has_active_child {
            JobState::BlockingOnChildren
        } else if *with_commit && !*is_committed {
            JobState::CommitReady
        } else {
            JobState::Succeeded
        }
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The job that defines the aggregator `index` of `job`.
    /// * The aggregator's index in that job.
    ///
    /// # Panics
    ///
    /// Panics if a job without a parent inherits an aggregator.
    fn owner_of(&self, job: usize, index: usize) -> (usize, usize) {
        self.jobs[job].job.aggregators[index].inherited_from.map_or(
            (job, index),
            |inherited_from| {
                self.owner_of(
                    self.jobs[job]
                        .parent
                        .expect("a job that inherits should have a parent"),
                    inherited_from.get() as usize,
                )
            },
        )
    }

    /// # Returns
    ///
    /// The value that the aggregator `index` of `job` should have: its operation over the
    /// contributions of every succeeded task of a job with that aggregator.
    fn expected_value(&self, job: usize, index: usize) -> AggregatorValue {
        let owner = self.owner_of(job, index);
        let mut contributions = Vec::new();
        for (contributor, scenario_job) in self.jobs.iter().enumerate() {
            for index in 0..scenario_job.job.aggregators.len() {
                if self.owner_of(contributor, index) == owner {
                    contributions.extend(
                        scenario_job
                            .succeeded_tasks
                            .iter()
                            .map(|task_index| contribution(contributor, *task_index)),
                    );
                }
            }
        }
        let (Some(min), Some(max)) = (contributions.iter().min(), contributions.iter().max())
        else {
            return AggregatorValue::Null;
        };
        let sum: i64 = contributions.iter().sum();
        let mut ranked_values: Vec<_> = contributions
            .iter()
            .flat_map(|contribution| [*contribution, contribution / 2, contribution / 2])
            .collect();
        ranked_values.sort_unstable();
        let nth_value = |ranked_values: &[i64], n: NonZeroU64| {
            ranked_values
                .get(to_u32(n.get()) as usize - 1)
                .copied()
                .map_or(AggregatorValue::Null, AggregatorValue::Int64)
        };
        match self.jobs[job].job.aggregators[index].operation {
            AggregatorOperation::Sum => AggregatorValue::Int64(sum),
            AggregatorOperation::Ave => {
                AggregatorValue::Float64(to_f64(sum) / to_f64(contributions.len()))
            }
            AggregatorOperation::Min => AggregatorValue::Int64(*min),
            AggregatorOperation::Max => AggregatorValue::Int64(*max),
            AggregatorOperation::NthLargest { n } => {
                ranked_values.sort_unstable_by_key(|value| Reverse(*value));
                nth_value(&ranked_values, n)
            }
            AggregatorOperation::NthSmallest { n } => nth_value(&ranked_values, n),
        }
    }

    /// # Returns
    ///
    /// The values that a new instance of `job` should read.
    ///
    /// # Panics
    ///
    /// Panics if a value overflows.
    fn values_to_read(&self, job: usize) -> Vec<Option<f64>> {
        (0..self.jobs[job].job.aggregators.len())
            .map(|index| match self.expected_value(job, index) {
                AggregatorValue::Null => None,
                AggregatorValue::Int64(value) => Some(to_f64(value)),
                AggregatorValue::Float64(value) => Some(value),
                AggregatorValue::Overflow => panic!("the scenario should not overflow"),
            })
            .collect()
    }

    /// # Returns
    ///
    /// The final values that `job` should have.
    fn expected_final_values(&self, job: usize) -> Vec<(AggregatorId, AggregatorValue)> {
        self.jobs[job]
            .job
            .aggregators
            .iter()
            .enumerate()
            .filter(|(_, descriptor)| descriptor.inherited_from.is_none())
            .map(|(index, _)| {
                (
                    AggregatorId::new(to_u32(index)),
                    self.expected_value(job, index),
                )
            })
            .collect()
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_tree_shares_its_aggregators_without_restarts() {
    Scenario::new().run(Interruption::None).await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn restarts_in_every_job_state_count_each_contribution_once() {
    for step in 0..Scenario::STEPS.len() {
        Scenario::new().run(Interruption::After(step)).await;
    }
    Scenario::new().run(Interruption::AfterEveryStep).await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn crashes_before_the_write_of_a_report_lose_its_contributions() {
    for step in 0..Scenario::STEPS.len() {
        Scenario::new().run(Interruption::InBeforeWrite(step)).await;
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn crashes_after_the_write_of_a_report_keep_its_contributions() {
    // The steps that leave tasks of their job undone write nothing.
    const STEPS_WITHOUT_A_WRITE: [usize; 2] = [0, 3];
    for step in 0..Scenario::STEPS.len() {
        if !STEPS_WITHOUT_A_WRITE.contains(&step) {
            Scenario::new().run(Interruption::InAfterWrite(step)).await;
        }
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn only_the_first_successful_instance_of_a_task_contributes() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env
        .start_aggregator_root(&AggregatorJob {
            execution_policy: ExecutionPolicy {
                max_num_instances: 2,
                max_num_retry: 1,
                ..ExecutionPolicy::default()
            },
            ..AggregatorJob::new(3, &[SUM, AVE])
        })
        .await;

    let (failing_id, values) = env.create_reading_instance(job_id, 0).await;
    assert_eq!(values, [None, None]);
    let (winning_id, _) = env.create_reading_instance(job_id, 0).await;
    env.task_failure(job_id, TaskId::Index(0), failing_id, "failure")
        .await?;
    let (losing_id, values) = env.create_reading_instance(job_id, 0).await;
    assert_eq!(values, [None, None], "a failed instance should not count");
    env.report(job_id, 0, winning_id, &[Some(5), None], Vec::new())
        .await?;
    let stale_report = env
        .report(job_id, 0, losing_id, &[Some(70), Some(70)], Vec::new())
        .await;
    assert!(
        matches!(
            stale_report,
            Err(StorageServerError::Cache(CacheError::StaleState(
                StaleStateError::TaskAlreadyTerminated(_)
            )))
        ),
        "the report of a succeeded task's other instance should be stale, got {stale_report:?}"
    );

    let (malformed_id, values) = env.create_reading_instance(job_id, 1).await;
    assert_eq!(values, [Some(5.0), None]);
    assert_eq!(
        env.report(
            job_id,
            1,
            malformed_id,
            &[
                serde_json::json!(100),
                serde_json::json!("not a contribution")
            ],
            Vec::new()
        )
        .await?,
        JobState::Running
    );
    let (retry_id, values) = env.create_reading_instance(job_id, 1).await;
    assert_eq!(
        values,
        [Some(5.0), None],
        "a report with one malformed contribution should not count"
    );
    env.report(job_id, 1, retry_id, &[Some(i64::MAX), Some(3)], Vec::new())
        .await?;

    let (last_id, values) = env.create_reading_instance(job_id, 2).await;
    assert_eq!(values, [Some(2.0_f64.powi(63)), Some(3.0)]);
    assert_eq!(
        env.report(job_id, 2, last_id, &[Some(-10), Some(4)], Vec::new())
            .await?,
        JobState::Succeeded
    );
    let expected_values = [
        (AggregatorId::new(0), AggregatorValue::Int64(i64::MAX - 5)),
        (AggregatorId::new(1), AggregatorValue::Float64(3.5)),
    ];
    assert_eq!(env.final_values(job_id).await, expected_values);
    let env = env.restart().await;
    assert_eq!(env.final_values(job_id).await, expected_values);
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn concurrent_reports_of_a_job_and_its_children_are_each_counted_once() -> anyhow::Result<()>
{
    const NUM_CHILDREN: usize = 4;
    const NUM_TASKS_PER_CHILD: usize = 50;

    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM, AVE]))
        .await;
    let (root_instance_id, _) = env.create_reading_instance(root_id, 0).await;
    let child = AggregatorJob::new(
        NUM_TASKS_PER_CHILD,
        &[inherited(SUM, 0), inherited(AVE, 1), SUM],
    );
    env.report(
        root_id,
        0,
        root_instance_id,
        &[Some(0), None],
        vec![child.child(); NUM_CHILDREN],
    )
    .await?;
    let child_ids = env.children_of(root_id).await;

    let mut reports = Vec::new();
    for (child_index, child_id) in child_ids.iter().enumerate() {
        for task_index in 0..NUM_TASKS_PER_CHILD {
            let value = i64::from(to_u32(child_index * NUM_TASKS_PER_CHILD + task_index));
            let service = env.service.clone();
            let (child_id, execution_manager_id) = (*child_id, env.execution_manager_id);
            reports.push(tokio::spawn(async move {
                let instance = service
                    .create_task_instance(
                        service.session_id(),
                        child_id,
                        TaskId::Index(task_index),
                        execution_manager_id,
                    )
                    .await?;
                service
                    .succeed_task_instance(
                        service.session_id(),
                        child_id,
                        instance.task_instance_id,
                        task_index,
                        serialized_outputs(&[value, 7, 1]),
                        Vec::new(),
                    )
                    .await
            }));
        }
    }
    for report in reports {
        report.await??;
    }

    let num_reports = to_u32(NUM_CHILDREN * NUM_TASKS_PER_CHILD);
    assert_eq!(
        env.final_values(root_id).await,
        [
            (
                AggregatorId::new(0),
                AggregatorValue::Int64(i64::from(num_reports * (num_reports - 1) / 2))
            ),
            (AggregatorId::new(1), AggregatorValue::Float64(7.0)),
        ]
    );
    for child_id in child_ids {
        assert_eq!(
            env.final_values(child_id).await,
            [(
                AggregatorId::new(2),
                AggregatorValue::Int64(i64::from(to_u32(NUM_TASKS_PER_CHILD)))
            )]
        );
    }
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn unused_and_overflowing_aggregators_have_their_own_final_values() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env
        .start_aggregator_root(&AggregatorJob::new(
            2,
            &[SUM, SUM, AVE, MIN, MAX, FIFTH_LARGEST],
        ))
        .await;
    let contributions = [Some(i64::MIN), None, None, None, None, None];
    env.run_aggregator_task(job_id, 0, &contributions).await;
    env.run_aggregator_task(job_id, 1, &contributions).await;

    let expected_values: Vec<_> = [
        AggregatorValue::Overflow,
        AggregatorValue::Null,
        AggregatorValue::Null,
        AggregatorValue::Null,
        AggregatorValue::Null,
        AggregatorValue::Null,
    ]
    .into_iter()
    .zip(0..)
    .map(|(value, id)| (AggregatorId::new(id), value))
    .collect();
    assert_eq!(env.final_values(job_id).await, expected_values);
    let env = env.restart().await;
    assert_eq!(env.final_values(job_id).await, expected_values);
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_rejected_report_with_children_neither_contributes_nor_registers() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_job = AggregatorJob {
        execution_policy: ExecutionPolicy {
            max_num_retry: 3,
            ..ExecutionPolicy::default()
        },
        ..AggregatorJob::new(1, &[SUM, MIN])
    };
    let job_id = env.start_aggregator_root(&root_job).await;
    let valid_child = AggregatorJob::new(1, &[inherited(SUM, 0)]);
    let children_build = env.observe(
        HookPoint::TaskSuccessBeforeChildrenBuild,
        HookFilter::job(job_id),
    );
    for (what, num_builds, contributions, child) in [
        (
            "a malformed contribution",
            0,
            [serde_json::json!(1), serde_json::json!(1.5)],
            &valid_child,
        ),
        (
            "a child that inherits an unknown aggregator",
            1,
            [serde_json::json!(1), serde_json::json!(1)],
            &AggregatorJob::new(1, &[inherited(SUM, 2)]),
        ),
        (
            "a child that inherits another operation",
            2,
            [serde_json::json!(1), serde_json::json!(1)],
            &AggregatorJob::new(1, &[inherited(SUM, 1)]),
        ),
    ] {
        let (task_instance_id, values) = env.create_reading_instance(job_id, 0).await;
        assert_eq!(values, [None, None], "before {what}");
        assert_eq!(
            env.report(
                job_id,
                0,
                task_instance_id,
                &contributions,
                vec![valid_child.child(), child.child()]
            )
            .await?,
            JobState::Running,
            "{what}"
        );
        assert_eq!(env.children_of(job_id).await, Vec::new(), "{what}");
        assert_eq!(
            children_build.hits(),
            num_builds,
            "{what}: the number of reports whose children were built"
        );
    }
    drop(children_build);

    let (task_instance_id, values) = env.create_reading_instance(job_id, 0).await;
    assert_eq!(values, [None, None]);
    assert_eq!(
        env.report(
            job_id,
            0,
            task_instance_id,
            &[Some(1), Some(1)],
            vec![valid_child.child()]
        )
        .await?,
        JobState::BlockingOnChildren
    );
    let [child_id] = env.children_of(job_id).await[..] else {
        panic!("the accepted report should register its child");
    };
    env.run_aggregator_task(child_id, 0, &[Some(10)]).await;
    assert_eq!(
        env.final_values(job_id).await,
        [
            (AggregatorId::new(0), AggregatorValue::Int64(11)),
            (AggregatorId::new(1), AggregatorValue::Int64(1)),
        ]
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn ranges_are_accepted_only_as_a_whole_and_inherited_only_with_the_same_number()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_job = AggregatorJob {
        execution_policy: ExecutionPolicy {
            max_num_retry: 5,
            ..ExecutionPolicy::default()
        },
        ..AggregatorJob::new(1, &[SUM, FIFTH_LARGEST])
    };
    let job_id = env.start_aggregator_root(&root_job).await;
    let valid_child = AggregatorJob::new(1, &[inherited(FIFTH_LARGEST, 1)]);
    let other_child = AggregatorJob::new(
        1,
        &[inherited(
            owned(AggregatorOperation::NthLargest {
                n: FIVE.saturating_add(1),
            }),
            1,
        )],
    );
    let valid_ranges = serde_json::json!([[7, 3], [9, 2]]);
    for (what, ranges, child) in [
        (
            "a count of 0",
            serde_json::json!([[7, 5], [6, 0]]),
            &valid_child,
        ),
        ("a single value", serde_json::json!(7), &valid_child),
        (
            "too many ranges",
            serde_json::json!(vec![(7, 1); 65]),
            &valid_child,
        ),
        (
            "a child with another number",
            valid_ranges.clone(),
            &other_child,
        ),
    ] {
        let (task_instance_id, values) = env.create_reading_instance(job_id, 0).await;
        assert_eq!(values, [None, None], "before {what}");
        assert_eq!(
            env.report(
                job_id,
                0,
                task_instance_id,
                &[serde_json::json!(1), ranges],
                vec![child.child()]
            )
            .await?,
            JobState::Running,
            "{what}"
        );
        assert_eq!(env.children_of(job_id).await, Vec::new(), "{what}");
    }

    let (task_instance_id, values) = env.create_reading_instance(job_id, 0).await;
    assert_eq!(values, [None, None]);
    env.report(
        job_id,
        0,
        task_instance_id,
        &[serde_json::json!(1), valid_ranges],
        vec![valid_child.child()],
    )
    .await?;
    let [child_id] = env.children_of(job_id).await[..] else {
        panic!("the accepted report should register its child");
    };
    let (child_instance_id, values) = env.create_reading_instance(child_id, 0).await;
    assert_eq!(values, [Some(7.0)]);
    env.report(child_id, 0, child_instance_id, &[[(8, 3)]], Vec::new())
        .await?;
    assert_eq!(
        env.final_values(job_id).await,
        [
            (AggregatorId::new(0), AggregatorValue::Int64(1)),
            (AggregatorId::new(1), AggregatorValue::Int64(8)),
        ]
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_root_that_inherits_is_rejected_before_it_is_stored() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let submission = AggregatorJob::new(1, &[inherited(SUM, 0)]).child();
    let result = env
        .service
        .register_job(
            env.resource_group_id,
            submission.compressed_serialized_task_graph,
            submission.compressed_serialized_job_inputs,
        )
        .await;
    assert!(
        matches!(result, Err(StorageServerError::BadRequest(_))),
        "unexpected result {result:?}"
    );
    let num_rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
        .fetch_one(&env.pool)
        .await?;
    assert_eq!(num_rows, 0);
    env.finish().await;
    Ok(())
}

/// The root only plans: it decides how many aggregators there are, and leaves the work to a child.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_client_finds_the_aggregators_of_a_child_that_a_planning_root_created()
-> anyhow::Result<()> {
    for (num_aggregators, with_restarts) in [(1, false), (3, true), (16, true)] {
        let mut env = TestEnv::start().await;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let query_job = AggregatorJob {
            with_commit: true,
            ..AggregatorJob::new(1, &vec![SUM; num_aggregators])
        };
        let scan_job = AggregatorJob::new(
            2,
            &(0..to_u32(num_aggregators))
                .map(|id| inherited(SUM, id))
                .collect::<Vec<_>>(),
        );
        let root_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let root_value = value(0, 0);
        env.task_success(
            root_id,
            0,
            root_instance_id,
            &root_value,
            vec![query_job.child()],
        )
        .await?;
        let query_ids = env.service.get_child_job_ids(root_id).await?;
        let [query_id] = query_ids[..] else {
            panic!("the root should have one child, got {query_ids:?}");
        };

        let contributions = |scale: i64| -> Vec<Option<i64>> {
            (1..=num_aggregators)
                .map(|id| Some(scale * i64::from(to_u32(id))))
                .collect()
        };
        let (query_instance_id, _) = env.create_reading_instance(query_id, 0).await;
        env.report(
            query_id,
            0,
            query_instance_id,
            &contributions(1),
            vec![scan_job.child(); 2],
        )
        .await?;
        for (scan_index, scan_id) in (0..).zip(env.service.get_child_job_ids(query_id).await?) {
            if with_restarts {
                env = env.restart().await;
            }
            env.run_aggregator_task(scan_id, 0, &contributions(10 + scan_index))
                .await;
            env.run_aggregator_task(scan_id, 1, &contributions(100 + scan_index))
                .await;
        }
        if with_restarts {
            env = env.restart().await;
        }
        let expected_values: Vec<_> = contributions(1 + 10 + 11 + 100 + 101)
            .into_iter()
            .zip(0..)
            .map(|(value, id)| {
                (
                    AggregatorId::new(id),
                    value.map_or(AggregatorValue::Null, AggregatorValue::Int64),
                )
            })
            .collect();
        let (commit_instance_id, context) = env.create_commit_instance(query_id).await;
        assert_eq!(
            SerializedTaskOutputs::deserialize_from_raw(&context)?,
            task_outputs([ORDINARY_OUTPUT]),
            "contributions should not be outputs of the job"
        );
        assert_eq!(
            SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&context)?,
            expected_values
        );
        env.commit_success(query_id, commit_instance_id).await?;
        assert_eq!(env.final_values(query_id).await, expected_values);
        assert_eq!(env.final_values(root_id).await, []);
        assert_eq!(
            env.service.get_job_outputs(root_id).await?,
            task_outputs([&root_value])
        );
        let env = env.restart().await;
        assert_eq!(env.service.get_child_job_ids(root_id).await?, [query_id]);
        assert_eq!(env.final_values(query_id).await, expected_values);
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn cancelled_and_failed_trees_have_no_final_values() -> anyhow::Result<()> {
    for is_cancelled in [true, false] {
        for with_restart in [false, true] {
            let what = format!("cancelled: {is_cancelled}, restart: {with_restart}");
            let env = TestEnv::start().await;
            let root_job = AggregatorJob {
                with_cleanup: true,
                ..AggregatorJob::new(1, &[SUM])
            };
            let root_id = env.start_aggregator_root(&root_job).await;
            let (root_instance_id, _) = env.create_reading_instance(root_id, 0).await;
            let done_child = AggregatorJob::new(1, &[inherited(SUM, 0), MAX]);
            let running_child = AggregatorJob::new(2, &[inherited(SUM, 0)]);
            env.report(
                root_id,
                0,
                root_instance_id,
                &[Some(1)],
                vec![done_child.child(), running_child.child()],
            )
            .await?;
            let [done_id, running_id] = env.children_of(root_id).await[..] else {
                panic!("{what}: the root should have two children");
            };
            env.run_aggregator_task(done_id, 0, &[Some(2), Some(3)])
                .await;
            env.run_aggregator_task(running_id, 0, &[Some(4)]).await;
            let (late_id, _) = env.create_reading_instance(running_id, 1).await;

            let expected_child_state = if is_cancelled {
                assert_eq!(env.cancel(root_id).await?, JobState::CleanupReady, "{what}");
                assert_stale(
                    &env.report(running_id, 1, late_id, &[Some(8)], Vec::new())
                        .await,
                    &StaleStateError::JobNoLongerRunning,
                    &what,
                );
                JobState::Cancelled
            } else {
                env.task_failure(running_id, TaskId::Index(1), late_id, "failure")
                    .await?;
                JobState::Failed
            };
            let expected_root_state = env.row_state(root_id).await;
            assert_ne!(expected_root_state, JobState::Succeeded, "{what}");
            let env = if with_restart {
                env.restart().await
            } else {
                env
            };
            env.assert_no_final_values(root_id, expected_root_state, &what)
                .await;
            env.assert_no_final_values(running_id, expected_child_state, &what)
                .await;
            assert_eq!(
                env.final_values(done_id).await,
                [(AggregatorId::new(1), AggregatorValue::Int64(3))],
                "{what}: a child that had succeeded should keep its values"
            );
            if expected_root_state == JobState::CleanupReady {
                let cleanup_id = env.create_instance(root_id, TaskId::Cleanup).await;
                env.cleanup_success(root_id, cleanup_id).await?;
                env.assert_no_final_values(root_id, JobState::Cancelled, &what)
                    .await;
            }
            env.finish().await;
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_tree_without_aggregators_stores_no_aggregator_state() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_shape = JobShape {
        with_commit: true,
        ..JobShape::ONE_TASK
    };
    let root_id = env.start_root(&root_shape).await;
    let root_value = value(0, 0);
    let child_ids = env
        .register_children(root_id, &root_value, &[JobShape::ONE_TASK])
        .await;
    env.run_task(child_ids[0], 0, &value(1, 0)).await;

    let env = env.restart().await;
    let (commit_instance_id, context) = env.create_commit_instance(root_id).await;
    assert_eq!(
        context,
        SerializedTaskOutputs::serialize_with_size_hint(&task_outputs([&root_value]))?.to_raw(),
        "the commit task's context should not change"
    );
    env.commit_success(root_id, commit_instance_id).await?;
    for job_id in [root_id, child_ids[0]] {
        assert!(!env.has_aggregator_state(job_id).await);
        assert_eq!(env.final_values(job_id).await, []);
    }
    let unknown_id = JobId::from(u64::MAX >> 1);
    for error in [
        env.service
            .get_job_aggregator_values(unknown_id)
            .await
            .err(),
        env.service.get_child_job_ids(unknown_id).await.err(),
    ] {
        assert!(
            matches!(
                error,
                Some(StorageServerError::Db(DbError::JobNotFound(id))) if id == unknown_id
            ),
            "unexpected result {error:?}"
        );
    }
    env.finish().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MariaDB"]
async fn a_report_contributes_before_its_successors_are_ready_and_its_task_counts_as_done()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let job_id = env
        .start_aggregator_root(&AggregatorJob {
            is_last_task_dependent: true,
            ..AggregatorJob::new(3, &[SUM])
        })
        .await;
    let (first_instance_id, _) = env.create_reading_instance(job_id, 0).await;
    let before_successors = env.pause(
        HookPoint::TaskSuccessBeforeSuccessorLock,
        HookFilter::job(job_id),
    );
    let before_count = env.pause(HookPoint::TaskSuccessAfterTcbFlip, HookFilter::job(job_id));
    let service = env.service.clone();
    let first_report = tokio::spawn(async move {
        service
            .succeed_task_instance(
                service.session_id(),
                job_id,
                first_instance_id,
                0,
                serialized_outputs(&[1]),
                Vec::new(),
            )
            .await
    });

    reached(&before_successors, 1).await;
    let (independent_instance_id, values) = env.create_reading_instance(job_id, 1).await;
    assert_eq!(values, [Some(1.0)], "before a successor is ready");
    before_successors.release();

    reached(&before_count, 1).await;
    let (dependent_instance_id, values) = env.create_reading_instance(job_id, 2).await;
    assert_eq!(values, [Some(1.0)], "before the task counts as done");
    before_count.release();

    assert_eq!(first_report.await??, JobState::Running);
    env.report(job_id, 1, independent_instance_id, &[2], Vec::new())
        .await?;
    assert_eq!(
        env.report(job_id, 2, dependent_instance_id, &[4], Vec::new())
            .await?,
        JobState::Succeeded
    );
    assert_eq!(
        env.final_values(job_id).await,
        [(AggregatorId::new(0), AggregatorValue::Int64(7))]
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_root_without_a_commit_task_stores_the_contributions_of_its_children() {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob::new(1, &[inherited(SUM, 0)]);
    let child_ids = env
        .run_submitting_task(root_id, 1, vec![child.child()])
        .await;
    env.run_aggregator_task(child_ids[0], 0, &[Some(2)]).await;
    env.assert_job_state(root_id, JobState::Succeeded).await;

    let env = env.restart().await;
    assert_eq!(
        env.final_values(root_id).await,
        [(AggregatorId::new(0), AggregatorValue::Int64(3))]
    );
    env.finish().await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cleanup_ready_child_recovers_after_its_root_was_cancelled() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob {
        with_cleanup: true,
        ..AggregatorJob::new(1, &[inherited(SUM, 0)])
    };
    let child_ids = env
        .run_submitting_task(root_id, 1, vec![child.child()])
        .await;
    assert_eq!(env.cancel(root_id).await?, JobState::Cancelled);

    let env = env.restart().await;
    assert_eq!(env.row_state(child_ids[0]).await, JobState::CleanupReady);
    let cleanup_id = env.create_instance(child_ids[0], TaskId::Cleanup).await;
    assert_eq!(
        env.cleanup_success(child_ids[0], cleanup_id).await?,
        JobState::Cancelled
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_keeps_the_contributions_of_succeeded_descendants_at_every_depth() {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob::new(1, &[inherited(SUM, 0)]);
    let child_ids = env
        .run_submitting_task(root_id, 1, vec![child.child(); 2])
        .await;
    let mut descendant_id = child_ids[0];
    for depth in 1..MAX_DEPTH {
        descendant_id = env
            .run_submitting_task(descendant_id, 1 << depth, vec![child.child()])
            .await[0];
    }
    env.run_aggregator_task(descendant_id, 0, &[Some(1 << MAX_DEPTH)])
        .await;
    env.assert_job_state(child_ids[0], JobState::Succeeded)
        .await;

    let env = env.restart().await;
    let (_, values) = env.create_reading_instance(child_ids[1], 0).await;
    assert_eq!(values, [Some(to_f64((1_u32 << (MAX_DEPTH + 1)) - 1))]);
    env.finish().await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_keeps_the_contributions_below_more_parents_than_one_query_lists() {
    // One more than the database connector lists in one statement.
    const NUM_PARENTS: usize = 501;

    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob::new(1, &[inherited(SUM, 0)]);
    let child_ids = env
        .run_submitting_task(root_id, 0, vec![child.child(); NUM_PARENTS + 1])
        .await;
    for parent_id in &child_ids[..NUM_PARENTS] {
        let grandchild_ids = env
            .run_submitting_task(*parent_id, 1, vec![child.child()])
            .await;
        env.run_aggregator_task(grandchild_ids[0], 0, &[Some(1000)])
            .await;
    }

    let env = env.restart().await;
    let (_, values) = env.create_reading_instance(child_ids[NUM_PARENTS], 0).await;
    assert_eq!(values, [Some(to_f64(1001 * NUM_PARENTS))]);
    env.finish().await;
}

/// A succeeded child that expired is still needed to recover its blocking root.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn an_expired_job_is_kept_until_the_root_of_its_tree_is_terminal() -> anyhow::Result<()> {
    let mut env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let (root_instance_id, _) = env.create_reading_instance(root_id, 0).await;
    let child = AggregatorJob::new(1, &[inherited(SUM, 0)]);
    env.report(
        root_id,
        0,
        root_instance_id,
        &[Some(1)],
        vec![child.child(); 2],
    )
    .await?;
    let [expired_id, running_id] = env.children_of(root_id).await[..] else {
        panic!("the root should have two children");
    };
    env.run_aggregator_task(expired_id, 0, &[Some(2)]).await;

    let stopped_env = env.stop().await;
    expire(&stopped_env.pool, &[expired_id]).await;
    let storage = MariaDbStorageConnector::connect(&stopped_env.config.db).await?;
    assert_eq!(storage.delete_expired_terminated_jobs(60).await?, []);
    drop(storage);
    env = stopped_env.start(TestHooks::default()).await;
    env.run_aggregator_task(running_id, 0, &[Some(4)]).await;
    assert_eq!(
        env.final_values(root_id).await,
        [(AggregatorId::new(0), AggregatorValue::Int64(7))]
    );

    let stopped_env = env.stop().await;
    expire(&stopped_env.pool, &[expired_id, running_id, root_id]).await;
    let storage = MariaDbStorageConnector::connect(&stopped_env.config.db).await?;
    let mut deleted_ids = storage.delete_expired_terminated_jobs(60).await?;
    deleted_ids.sort_unstable_by_key(JobId::get);
    let mut expected_ids = [root_id, expired_id, running_id];
    expected_ids.sort_unstable_by_key(JobId::get);
    assert_eq!(deleted_ids, expected_ids);
    drop(storage);
    stopped_env.start(TestHooks::default()).await.finish().await;
    Ok(())
}

/// Turns a database into one of an older storage service, which lacks the aggregator state, with a
/// tree that blocks on its children.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_start_adds_the_aggregator_state_to_the_table_of_an_older_storage_service()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env.start_root(&JobShape::ONE_TASK).await;
    let child_ids = env
        .register_children(root_id, &value(0, 0), &[JobShape::ONE_TASK])
        .await;
    let stopped_env = env.stop().await;
    sqlx::query("ALTER TABLE `jobs` DROP COLUMN `serialized_aggregator_state`;")
        .execute(&stopped_env.pool)
        .await?;

    // The table stays locked for longer than one attempt waits for it.
    let mut blocker_tx = stopped_env.pool.begin().await?;
    sqlx::query("SELECT `id` FROM `jobs`;")
        .execute(&mut *blocker_tx)
        .await?;
    let unblock = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(7)).await;
        blocker_tx.commit().await
    });
    let env = stopped_env.start(TestHooks::default()).await;
    unblock.await??;

    assert_eq!(
        env.run_task(child_ids[0], 0, &value(1, 0)).await,
        JobState::Succeeded
    );
    env.assert_job_state(root_id, JobState::Succeeded).await;
    let job_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    env.run_aggregator_task(job_id, 0, &[Some(9)]).await;
    let env = env.restart().await;
    assert_eq!(
        env.final_values(job_id).await,
        [(AggregatorId::new(0), AggregatorValue::Int64(9))]
    );
    env.finish().await;
    Ok(())
}

/// Sets the end time of `job_ids` to an hour ago.
///
/// # Panics
///
/// Panics if an update fails or doesn't change exactly one row.
async fn expire(pool: &MySqlPool, job_ids: &[JobId]) {
    for job_id in job_ids {
        let result = sqlx::query(
            "UPDATE `jobs` SET `ended_at` = CURRENT_TIMESTAMP - INTERVAL 1 HOUR WHERE `id` = ?;",
        )
        .bind(job_id)
        .execute(pool)
        .await
        .expect("the end time update should succeed");
        assert_eq!(result.rows_affected(), 1);
    }
}

/// # Returns
///
/// The serialized outputs of a task of an [`AggregatorJob`] that contributes `contributions`.
///
/// # Type Parameters
///
/// * `ContributionType` - The type of a contribution.
///
/// # Panics
///
/// Panics if the serialization fails.
fn serialized_outputs<ContributionType: Serialize>(contributions: &[ContributionType]) -> Vec<u8> {
    let mut builder = WireFrameBuilder::new();
    builder
        .append_serialize(ORDINARY_OUTPUT)
        .expect("the output should serialize");
    for contribution in contributions {
        builder
            .append_serialize(contribution)
            .expect("the contribution should serialize");
    }
    builder.release()
}

/// # Returns
///
/// What the task `task_index` of the job `job` of a [`Scenario`] contributes: between 2^8 and 2^52,
/// so that all sums are exact as floats.
const fn contribution(job: usize, task_index: TaskIndex) -> i64 {
    const MAX_NUM_TASKS_PER_JOB: usize = 2;
    1 << (8 + 4 * (job * MAX_NUM_TASKS_PER_JOB + task_index))
}

/// # Returns
///
/// The descriptor of an integer aggregator that its job defines.
const fn owned(operation: AggregatorOperation) -> AggregatorDescriptor {
    AggregatorDescriptor {
        operation,
        value_type: AggregatorValueType::Int64,
        inherited_from: None,
    }
}

/// # Returns
///
/// `descriptor`, inherited from the parent's aggregator `inherited_from`.
const fn inherited(descriptor: AggregatorDescriptor, inherited_from: u32) -> AggregatorDescriptor {
    AggregatorDescriptor {
        inherited_from: Some(AggregatorId::new(inherited_from)),
        ..descriptor
    }
}

/// # Type Parameters
///
/// * `IntegerType` - The type of `value`.
///
/// # Returns
///
/// `value` as [`f64`].
///
/// # Panics
///
/// Panics if `value` is negative, or 2^53 or more.
fn to_f64<IntegerType: TryInto<u64>>(value: IntegerType) -> f64 {
    let value = value
        .try_into()
        .ok()
        .filter(|value| *value < 1 << f64::MANTISSA_DIGITS)
        .expect("test numbers should be exact as `f64`");
    f64::from(to_u32(value >> u32::BITS)).mul_add(
        f64::from(u32::MAX) + 1.0,
        f64::from(to_u32(value & u64::from(u32::MAX))),
    )
}

/// # Type Parameters
///
/// * `IntegerType` - The type of `value`.
///
/// # Returns
///
/// `value` as [`u32`].
///
/// # Panics
///
/// Panics if `value` doesn't fit in [`u32`].
fn to_u32<IntegerType: TryInto<u32>>(value: IntegerType) -> u32 {
    value
        .try_into()
        .ok()
        .expect("test numbers should fit in `u32`")
}
