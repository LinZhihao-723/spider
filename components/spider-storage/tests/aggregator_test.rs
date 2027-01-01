//! Aggregators of job trees on `MariaDB`, including restarts and crashes of the storage service.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::time::Duration;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use serde::Serialize;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorMaps;
use spider_core::task::AggregatorOperation;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::AggregatorValueType;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::ExecutionPolicy;
use spider_core::task::MapResult;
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
use spider_storage::job_submission::ChildJobSubmission;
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

const SUM: AggregatorDescriptor = int64(AggregatorOperation::Sum);
const AVE: AggregatorDescriptor = int64(AggregatorOperation::Ave);
const MIN: AggregatorDescriptor = int64(AggregatorOperation::Min);
const MAX: AggregatorDescriptor = int64(AggregatorOperation::Max);
const FIFTH_LARGEST: AggregatorDescriptor = int64(AggregatorOperation::NthLargest { n: FIVE });
const FIFTH_SMALLEST: AggregatorDescriptor = int64(AggregatorOperation::NthSmallest { n: FIVE });

const FIVE: NonZeroU64 = NonZeroU64::MIN.saturating_add(4);

/// The value of a task's only output that no aggregator takes.
const ORDINARY_OUTPUT: &[u8] = &[1, 2, 3, 4];

/// A job of tasks that each take and return one byte-typed value, and also read and update some of
/// the aggregators that they can use.
#[derive(Clone)]
struct AggregatorJob {
    /// The number of aggregators that the job's ancestors define.
    num_ancestor_aggregators: u32,

    /// The aggregators that the job defines.
    aggregators: Vec<AggregatorDescriptor>,

    /// The raw IDs of the aggregators that every task reads and updates, in ascending order.
    connected: Vec<u32>,

    /// The raw IDs of the aggregators that every task of [`RandomTrees`] updates at run time, in
    /// ascending order. The task graph doesn't contain them.
    updated: Vec<u32>,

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
    /// A root of `num_tasks` independent tasks that defines `aggregators` and uses all of them,
    /// without a commit or a cleanup task, under the default execution policy.
    fn new(num_tasks: usize, aggregators: &[AggregatorDescriptor]) -> Self {
        Self::child_of(0, num_tasks, aggregators)
    }

    /// Factory function.
    ///
    /// # Returns
    ///
    /// A job like [`Self::new`]'s whose ancestors define `num_ancestor_aggregators` aggregators,
    /// which its tasks use too.
    fn child_of(
        num_ancestor_aggregators: u32,
        num_tasks: usize,
        aggregators: &[AggregatorDescriptor],
    ) -> Self {
        Self {
            num_ancestor_aggregators,
            aggregators: aggregators.to_vec(),
            connected: (0..num_ancestor_aggregators + to_u32(aggregators.len())).collect(),
            updated: Vec::new(),
            num_tasks,
            is_last_task_dependent: false,
            with_commit: false,
            with_cleanup: false,
            execution_policy: ExecutionPolicy::default(),
        }
    }

    /// # Returns
    ///
    /// The job, whose tasks use only the aggregators `connected`.
    fn using(self, connected: &[u32]) -> Self {
        Self {
            connected: connected.to_vec(),
            ..self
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
        let mut graph = SubmittedTaskGraph::new_child(
            AggregatorId::new(self.num_ancestor_aggregators),
            self.with_commit.then(|| termination_task("commit")),
            self.with_cleanup.then(|| termination_task("cleanup")),
        )
        .expect("task graph creation should succeed");
        for descriptor in &self.aggregators {
            graph
                .insert_aggregator(*descriptor)
                .expect("aggregator insertion should succeed");
        }
        let mut positions = vec![DataTypeDescriptor::Value(ValueTypeDescriptor::bytes())];
        positions.extend(
            self.connected
                .iter()
                .copied()
                .map(AggregatorId::new)
                .map(DataTypeDescriptor::Aggregator),
        );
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
    fn child(&self) -> ChildJobSubmission {
        let (graph, inputs) = self.build();
        CompressedJobSubmission {
            compressed_serialized_task_graph: compress_task_graph(&graph)
                .expect("task graph compression should succeed"),
            compressed_serialized_job_inputs: compress_job_inputs(&inputs)
                .expect("input compression should succeed"),
        }
        .into()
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

    /// Creates an instance of the task `task_id` of `job_id`.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The ID of the instance.
    /// * The number of aggregators that the instance is told that it can use.
    ///
    /// # Panics
    ///
    /// Panics if the instance creation fails.
    async fn create_counting_instance(
        &self,
        job_id: JobId,
        task_id: TaskId,
    ) -> (TaskInstanceId, u32) {
        let execution_context = self
            .service
            .create_task_instance(
                self.service.session_id(),
                job_id,
                task_id,
                self.execution_manager_id,
            )
            .await
            .expect("the instance creation should succeed");
        (
            execution_context.task_instance_id,
            execution_context.num_aggregators,
        )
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
        children: Vec<ChildJobSubmission>,
    ) -> JobResult {
        self.report_updates(
            (job_id, task_index, task_instance_id),
            contributions,
            Vec::new(),
            children,
        )
        .await
    }

    /// Like [`Self::report`], with `serialized_updates` as the aggregator updates of the instance.
    ///
    /// # Type Parameters
    ///
    /// * `ContributionType` - The type of a contribution.
    ///
    /// # Returns
    ///
    /// The result of the report.
    async fn report_updates<ContributionType: Serialize + Sync>(
        &self,
        (job_id, task_index, task_instance_id): (JobId, TaskIndex, TaskInstanceId),
        contributions: &[ContributionType],
        serialized_updates: Vec<u8>,
        children: Vec<ChildJobSubmission>,
    ) -> JobResult {
        self.service
            .succeed_task_instance(
                self.service.session_id(),
                job_id,
                task_instance_id,
                task_index,
                serialized_outputs(contributions),
                children,
                serialized_updates,
                Vec::new(),
            )
            .await
    }

    /// Runs a new instance of the task `task_index` of `job_id`, an [`AggregatorJob`] whose tasks
    /// are connected to no aggregator, to success with `updates` and `children`.
    ///
    /// # Returns
    ///
    /// The job state that the report returns.
    ///
    /// # Panics
    ///
    /// Panics if the report fails.
    async fn run_updating_task(
        &self,
        job_id: JobId,
        task_index: TaskIndex,
        updates: &[(u32, AggregatorUpdateValue)],
        children: Vec<ChildJobSubmission>,
    ) -> JobState {
        let (task_instance_id, _) = self.create_reading_instance(job_id, task_index).await;
        self.report_updates::<i64>(
            (job_id, task_index, task_instance_id),
            &[],
            serialized_updates(updates),
            children,
        )
        .await
        .expect("the report should succeed")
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

    /// Runs the first task of `job_id`, an [`AggregatorJob`], to success with `contributions` and
    /// `children`.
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
        contributions: &[i64],
        children: Vec<ChildJobSubmission>,
    ) -> Vec<JobId> {
        let num_children = children.len();
        let (task_instance_id, _) = self.create_reading_instance(job_id, 0).await;
        self.report(job_id, 0, task_instance_id, contributions, children)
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
                committing(AggregatorJob::child_of(3, 1, &[MAX, SUM, FIFTH_SMALLEST])),
            ),
            (
                Some(Self::ROOT),
                AggregatorJob::child_of(3, 1, &[SUM]).using(&[1, 2, 3]),
            ),
            (
                Some(Self::ROOT),
                AggregatorJob::child_of(3, 2, &[]).using(&[0, 2]),
            ),
            (
                Some(Self::COMMITTING_CHILD),
                AggregatorJob::child_of(6, 1, &[MIN]).using(&[1, 2, 3, 4, 5, 6]),
            ),
            (
                Some(Self::COMMITTING_CHILD),
                AggregatorJob::child_of(6, 1, &[]).using(&[0, 4, 5]),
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
                    .connected
                    .iter()
                    .map(|raw_id| {
                        let (owner, index) = self.owner_of(job, *raw_id);
                        match self.jobs[owner].job.aggregators[index].operation {
                            AggregatorOperation::NthLargest { .. }
                            | AggregatorOperation::NthSmallest { .. } => {
                                serde_json::json!([[contribution, 1], [contribution / 2, 2]])
                            }
                            _ => serde_json::json!(contribution),
                        }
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
    /// * The job that defines the aggregator `raw_id` that `job` can use.
    /// * The aggregator's index among those that this job defines.
    ///
    /// # Panics
    ///
    /// Panics if a job without a parent uses an aggregator that it doesn't define.
    fn owner_of(&self, job: usize, raw_id: u32) -> (usize, usize) {
        let first_id = self.jobs[job].job.num_ancestor_aggregators;
        if raw_id >= first_id {
            return (job, (raw_id - first_id) as usize);
        }
        let parent = self.jobs[job]
            .parent
            .expect("a job with aggregators of its ancestors should have a parent");
        self.owner_of(parent, raw_id)
    }

    /// # Returns
    ///
    /// The value that the aggregator `raw_id` of `job` should have: its operation over the
    /// contributions of every succeeded task of a job that uses this aggregator.
    fn expected_value(&self, job: usize, raw_id: u32) -> AggregatorValue {
        let owner = self.owner_of(job, raw_id);
        let contributions: Vec<i64> = self
            .jobs
            .iter()
            .enumerate()
            .filter(|(contributor, scenario_job)| {
                scenario_job.job.connected.contains(&raw_id)
                    && self.owner_of(*contributor, raw_id) == owner
            })
            .flat_map(|(contributor, scenario_job)| {
                scenario_job
                    .succeeded_tasks
                    .iter()
                    .map(move |task_index| contribution(contributor, *task_index))
            })
            .collect();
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
        match self.jobs[owner.0].job.aggregators[owner.1].operation {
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
            AggregatorOperation::MapSum { .. } => AggregatorValue::Null,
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
        self.jobs[job]
            .job
            .connected
            .iter()
            .map(|raw_id| match self.expected_value(job, *raw_id) {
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
        let AggregatorJob {
            num_ancestor_aggregators,
            aggregators,
            ..
        } = &self.jobs[job].job;
        (*num_ancestor_aggregators..)
            .take(aggregators.len())
            .map(|raw_id| (AggregatorId::new(raw_id), self.expected_value(job, raw_id)))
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
    let child = AggregatorJob::child_of(2, NUM_TASKS_PER_CHILD, &[SUM]);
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
                        Vec::new(),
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
            max_num_retry: 4,
            ..ExecutionPolicy::default()
        },
        ..AggregatorJob::new(1, &[SUM, MIN])
    };
    let job_id = env.start_aggregator_root(&root_job).await;
    let valid_child = AggregatorJob::child_of(2, 1, &[]).using(&[0]);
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
            "a child that uses an unknown aggregator",
            1,
            [serde_json::json!(1), serde_json::json!(1)],
            &AggregatorJob::child_of(3, 1, &[]).using(&[2]),
        ),
        (
            "a child that numbers its aggregators like a root",
            2,
            [serde_json::json!(1), serde_json::json!(1)],
            &AggregatorJob::new(1, &[SUM]),
        ),
        (
            "a child that counts too few aggregators of its ancestors",
            3,
            [serde_json::json!(1), serde_json::json!(1)],
            &AggregatorJob::child_of(1, 1, &[]),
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
async fn ranges_are_accepted_only_as_a_whole() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_job = AggregatorJob {
        execution_policy: ExecutionPolicy {
            max_num_retry: 5,
            ..ExecutionPolicy::default()
        },
        ..AggregatorJob::new(1, &[SUM, FIFTH_LARGEST])
    };
    let job_id = env.start_aggregator_root(&root_job).await;
    let child = AggregatorJob::child_of(2, 1, &[]).using(&[1]);
    let valid_ranges = serde_json::json!([[7, 3], [9, 2]]);
    for (what, ranges) in [
        ("a count of 0", serde_json::json!([[7, 5], [6, 0]])),
        ("a single value", serde_json::json!(7)),
        ("too many ranges", serde_json::json!(vec![(7, 1); 65])),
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
        vec![child.child()],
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
async fn a_root_that_does_not_start_at_0_is_rejected_before_it_is_stored() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let submission = AggregatorJob::child_of(1, 1, &[]).child().job;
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
        let scan_job = AggregatorJob::child_of(to_u32(num_aggregators), 2, &[]);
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
            let done_child = AggregatorJob::child_of(1, 1, &[MAX]);
            let running_child = AggregatorJob::child_of(1, 2, &[]);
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
                Vec::new(),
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
    let child = AggregatorJob::child_of(1, 1, &[]);
    let child_ids = env
        .run_submitting_task(root_id, &[1], vec![child.child()])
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
        ..AggregatorJob::child_of(1, 1, &[])
    };
    let child_ids = env
        .run_submitting_task(root_id, &[1], vec![child.child()])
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
    let child = AggregatorJob::child_of(1, 1, &[]);
    let child_ids = env
        .run_submitting_task(root_id, &[1], vec![child.child(); 2])
        .await;
    let mut descendant_id = child_ids[0];
    for depth in 1..MAX_DEPTH {
        descendant_id = env
            .run_submitting_task(descendant_id, &[1 << depth], vec![child.child()])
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

    let env = TestEnv::start_keeping_task_instances().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob::child_of(1, 1, &[]);
    let child_ids = env
        .run_submitting_task(root_id, &[0], vec![child.child(); NUM_PARENTS + 1])
        .await;
    for parent_id in &child_ids[..NUM_PARENTS] {
        let grandchild_ids = env
            .run_submitting_task(*parent_id, &[1], vec![child.child()])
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
    let child = AggregatorJob::child_of(1, 1, &[]);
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

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn only_tasks_of_the_task_graph_are_told_how_many_aggregators_they_can_use()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_job = AggregatorJob {
        with_commit: true,
        with_cleanup: true,
        ..AggregatorJob::new(1, &[SUM, MIN])
    };
    // The task graph starts at 0 because it doesn't use aggregators.
    let planner_job = AggregatorJob::new(1, &[]);
    let leaf_job = AggregatorJob::child_of(2, 1, &[SUM]);

    let root_id = env.start_aggregator_root(&root_job).await;
    let (instance_id, num_aggregators) = env
        .create_counting_instance(root_id, TaskId::Index(0))
        .await;
    assert_eq!(num_aggregators, 2);
    env.report(root_id, 0, instance_id, &[1, 1], vec![planner_job.child()])
        .await?;
    let planner_id = env.children_of(root_id).await[0];
    let (instance_id, num_aggregators) = env
        .create_counting_instance(planner_id, TaskId::Index(0))
        .await;
    assert_eq!(num_aggregators, 2);
    env.report::<i64>(planner_id, 0, instance_id, &[], vec![leaf_job.child()])
        .await?;
    let env = env.restart().await;
    let leaf_id = env.children_of(planner_id).await[0];
    let (instance_id, num_aggregators) = env
        .create_counting_instance(leaf_id, TaskId::Index(0))
        .await;
    assert_eq!(num_aggregators, 3);
    env.report(leaf_id, 0, instance_id, &[1, 1, 1], Vec::new())
        .await?;
    assert_eq!(
        env.create_counting_instance(root_id, TaskId::Commit)
            .await
            .1,
        0
    );
    assert_eq!(env.cancel(root_id).await?, JobState::CleanupReady);
    assert_eq!(
        env.create_counting_instance(root_id, TaskId::Cleanup)
            .await
            .1,
        0
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_counts_the_contributions_below_a_job_without_contributions() {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let leaf = AggregatorJob::child_of(1, 1, &[]);
    let planner = AggregatorJob::child_of(1, 1, &[]).using(&[]);
    let child_ids = env
        .run_submitting_task(root_id, &[1], vec![planner.child(), leaf.child()])
        .await;
    let grandchild_ids = env
        .run_submitting_task(child_ids[0], &[], vec![leaf.child()])
        .await;
    env.run_aggregator_task(grandchild_ids[0], 0, &[Some(10)])
        .await;
    env.assert_job_state(child_ids[0], JobState::Succeeded)
        .await;

    let env = env.restart().await;
    let (_, values) = env.create_reading_instance(child_ids[1], 0).await;
    assert_eq!(values, [Some(11.0)]);
    env.finish().await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_counts_the_contributions_below_unfinished_jobs_that_define_no_aggregators()
-> anyhow::Result<()> {
    for (planner_state, num_leaves) in [
        (JobState::BlockingOnChildren, 2),
        (JobState::CommitReady, 1),
    ] {
        let env = TestEnv::start().await;
        let root_id = env
            .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
            .await;
        let leaf = AggregatorJob::child_of(1, 1, &[]);
        let planner = AggregatorJob {
            with_commit: true,
            ..leaf.clone()
        };
        let [planner_id, other_id] = env
            .run_submitting_task(root_id, &[1], vec![planner.child(), leaf.child()])
            .await[..]
        else {
            panic!("the root should have two children");
        };
        let leaf_ids = env
            .run_submitting_task(planner_id, &[2], vec![leaf.child(); num_leaves])
            .await;
        env.run_aggregator_task(leaf_ids[0], 0, &[Some(10)]).await;
        env.assert_job_state(planner_id, planner_state).await;

        let env = env.restart().await;
        let (instance_id, values) = env.create_reading_instance(other_id, 0).await;
        assert_eq!(values, [Some(13.0)], "a planner in {planner_state}");
        env.report(other_id, 0, instance_id, &[100], Vec::new())
            .await?;
        for leaf_id in &leaf_ids[1..] {
            env.run_aggregator_task(*leaf_id, 0, &[Some(1000)]).await;
        }
        let (commit_instance_id, _) = env.create_commit_instance(planner_id).await;
        env.commit_success(planner_id, commit_instance_id).await?;
        let expected_value = if num_leaves == 1 { 113 } else { 1113 };
        assert_eq!(
            env.final_values(root_id).await,
            [(AggregatorId::new(0), AggregatorValue::Int64(expected_value))]
        );
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_gives_each_contribution_to_the_aggregator_that_it_was_made_to() {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM; 3]))
        .await;
    let child = AggregatorJob::child_of(3, 1, &[SUM; 3]).using(&[1, 5]);
    let child_ids = env
        .run_submitting_task(root_id, &[1, 2, 4], vec![child.child()])
        .await;
    let grandchildren = [
        AggregatorJob::child_of(6, 1, &[SUM]).using(&[2, 4, 6]),
        AggregatorJob::child_of(6, 1, &[]),
    ];
    let grandchild_ids = env
        .run_submitting_task(
            child_ids[0],
            &[8, 16],
            grandchildren.iter().map(AggregatorJob::child).collect(),
        )
        .await;
    env.run_aggregator_task(grandchild_ids[0], 0, &[Some(32), Some(64), Some(128)])
        .await;

    let env = env.restart().await;
    let (_, values) = env.create_reading_instance(grandchild_ids[1], 0).await;
    assert_eq!(
        values,
        [
            Some(1.0),
            Some(10.0),
            Some(36.0),
            None,
            Some(64.0),
            Some(16.0)
        ]
    );
    env.finish().await;
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_restart_counts_a_contribution_once_that_a_commit_ready_owner_has_stored()
-> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let child = AggregatorJob {
        with_commit: true,
        ..AggregatorJob::child_of(1, 1, &[SUM])
    };
    let child_ids = env
        .run_submitting_task(root_id, &[1], vec![child.child()])
        .await;
    let grandchild_ids = env
        .run_submitting_task(
            child_ids[0],
            &[2, 2],
            vec![AggregatorJob::child_of(2, 1, &[]).child()],
        )
        .await;
    env.run_aggregator_task(grandchild_ids[0], 0, &[Some(10), Some(10)])
        .await;
    env.assert_job_state(child_ids[0], JobState::CommitReady)
        .await;

    let env = env.restart().await;
    let (commit_instance_id, _) = env.create_commit_instance(child_ids[0]).await;
    env.commit_success(child_ids[0], commit_instance_id).await?;
    assert_eq!(
        env.final_values(child_ids[0]).await,
        [(AggregatorId::new(1), AggregatorValue::Int64(12))]
    );
    assert_eq!(
        env.final_values(root_id).await,
        [(AggregatorId::new(0), AggregatorValue::Int64(13))]
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_missing_aggregator_state_that_a_restart_needs_fails_the_start() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM]))
        .await;
    let leaf = AggregatorJob::child_of(1, 1, &[]);
    let planner = AggregatorJob {
        with_commit: true,
        ..AggregatorJob::child_of(1, 1, &[]).using(&[])
    };
    let [blocking_id, commit_ready_id] = env
        .run_submitting_task(root_id, &[1], vec![planner.child(); 2])
        .await[..]
    else {
        panic!("the root should have two children");
    };
    let leaf_ids = env
        .run_submitting_task(blocking_id, &[], vec![leaf.child(); 2])
        .await;
    env.run_aggregator_task(leaf_ids[0], 0, &[Some(10)]).await;
    env.run_aggregator_task(commit_ready_id, 0, &[]).await;
    for (job_id, state) in [
        (root_id, JobState::BlockingOnChildren),
        (blocking_id, JobState::BlockingOnChildren),
        (commit_ready_id, JobState::CommitReady),
        (leaf_ids[0], JobState::Succeeded),
        (leaf_ids[1], JobState::Running),
    ] {
        env.assert_job_state(job_id, state).await;
        assert_eq!(
            env.has_aggregator_state(job_id).await,
            state != JobState::Running
        );
    }

    let stopped_env = env.stop().await;
    for job_id in [root_id, blocking_id, commit_ready_id, leaf_ids[0]] {
        let stored_state: Vec<u8> =
            sqlx::query_scalar("SELECT `serialized_aggregator_state` FROM `jobs` WHERE `id` = ?;")
                .bind(job_id)
                .fetch_one(&stopped_env.pool)
                .await?;
        set_aggregator_state(&stopped_env.pool, job_id, None).await;
        let error = stopped_env.start_failing().await;
        assert!(
            format!("{error:?}").contains("CorruptedDbState"),
            "job {job_id}: {error:?}"
        );
        set_aggregator_state(&stopped_env.pool, job_id, Some(&stored_state)).await;
    }

    let env = stopped_env.start(TestHooks::default()).await;
    let (_, values) = env.create_reading_instance(leaf_ids[1], 0).await;
    assert_eq!(values, [Some(11.0)]);
    env.finish().await;
    Ok(())
}

/// Each invalid report has a valid child. The job is retried with a valid report, or has no retries
/// left.
#[tokio::test]
#[ignore = "requires MariaDB"]
#[allow(clippy::too_many_lines)]
async fn an_invalid_aggregator_update_rejects_the_whole_report() -> anyhow::Result<()> {
    const NULL: AggregatorUpdateValue = AggregatorUpdateValue::Null;
    const FLOAT_SUM: AggregatorDescriptor = AggregatorDescriptor {
        operation: AggregatorOperation::Sum,
        value_type: AggregatorValueType::Float64,
    };

    let unchecked = |updates: &[(u32, AggregatorUpdateValue)]| -> Vec<u8> {
        rmp_serde::to_vec(updates).expect("the updates should serialize")
    };
    let valid = serialized_updates(&[(0, 10.into()), (2, 0.5.into()), (3, NULL)]);
    let one = Some(1);
    let cases = [
        (
            "bytes that are no list",
            vec![0xc1],
            one,
            "the aggregator updates are malformed: ",
        ),
        (
            "a truncated list",
            valid[..valid.len() - 1].to_vec(),
            one,
            "the aggregator updates are malformed: ",
        ),
        (
            "bytes after the list",
            [&valid[..], &[0]].concat(),
            one,
            "the aggregator updates are malformed: 1 bytes follow the list",
        ),
        (
            "an unknown kind of value",
            rmp_serde::to_vec(&[(0, "Decimal")])?,
            one,
            "the aggregator updates are malformed: ",
        ),
        (
            "too many bytes",
            [&valid[..], &vec![0; 64 * 1024]].concat(),
            one,
            "bytes exceed the limit of 65536 bytes",
        ),
        (
            "a duplicate",
            unchecked(&[(0, 1.into()), (2, 0.5.into()), (2, 0.5.into())]),
            one,
            "not in ascending order: aggregator 2 follows aggregator 2",
        ),
        (
            "descending IDs",
            unchecked(&[(2, 0.5.into()), (0, 1.into())]),
            one,
            "not in ascending order: aggregator 0 follows aggregator 2",
        ),
        (
            "an ID after the last one",
            serialized_updates(&[(0, 1.into()), (4, 1.into())]),
            one,
            "updates aggregator 4, but its job can only use 4 aggregators",
        ),
        (
            "NULL for an ID after the last one",
            serialized_updates(&[(u32::MAX, NULL)]),
            one,
            "updates aggregator 4294967295, but its job can only use 4 aggregators",
        ),
        (
            "an integer for a float",
            serialized_updates(&[(0, 1.into()), (2, 1.into())]),
            one,
            "updates aggregator 2 with a value of type Int64",
        ),
        (
            "a float for an integer",
            serialized_updates(&[(0, 1.0.into())]),
            one,
            "updates aggregator 0 with a value of type Float64",
        ),
        (
            "a number for ranges",
            serialized_updates(&[(0, 1.into()), (3, 1.into())]),
            one,
            "updates aggregator 3 with a value of type Int64",
        ),
        (
            "an aggregator that is connected too",
            serialized_updates(&[(0, 1.into()), (1, 1.into())]),
            one,
            "updates aggregator 1, which is also connected",
        ),
        (
            "NULL for an aggregator that is connected too",
            serialized_updates(&[(0, 1.into()), (1, NULL)]),
            one,
            "updates aggregator 1, which is also connected",
        ),
        (
            "an aggregator that is connected too, with NULL",
            serialized_updates(&[(0, 1.into()), (1, 1.into())]),
            None,
            "updates aggregator 1, which is also connected",
        ),
    ];

    let env = TestEnv::start().await;
    let child = AggregatorJob::child_of(4, 1, &[]).using(&[]);
    for (what, invalid, contribution, message) in cases {
        for max_num_retry in [0, 1] {
            let job = AggregatorJob {
                execution_policy: ExecutionPolicy {
                    max_num_retry,
                    ..ExecutionPolicy::default()
                },
                ..AggregatorJob::new(1, &[SUM, MIN, FLOAT_SUM, FIFTH_LARGEST]).using(&[1])
            };
            let job_id = env.start_aggregator_root(&job).await;
            let (instance_id, _) = env.create_reading_instance(job_id, 0).await;
            let state = env
                .report_updates(
                    (job_id, 0, instance_id),
                    &[contribution],
                    invalid.clone(),
                    vec![child.child()],
                )
                .await?;
            assert_eq!(env.children_of(job_id).await, Vec::new(), "{what}");
            if max_num_retry == 0 {
                assert_eq!(state, JobState::Failed, "{what}");
                let error = &env.tree_errors(job_id).await[&job_id];
                assert!(error.contains(message), "{what}: {error}");
                env.assert_no_final_values(job_id, JobState::Failed, what)
                    .await;
                continue;
            }
            assert_eq!(state, JobState::Running, "{what}");
            let (instance_id, values) = env.create_reading_instance(job_id, 0).await;
            assert_eq!(values, [None], "{what}");
            env.report_updates(
                (job_id, 0, instance_id),
                &[Some(3)],
                valid.clone(),
                vec![child.child()],
            )
            .await?;
            let [child_id] = env.children_of(job_id).await[..] else {
                panic!("{what}: the accepted report should register its child");
            };
            assert_eq!(
                env.run_updating_task(child_id, 0, &[(0, 100.into())], Vec::new())
                    .await,
                JobState::Succeeded
            );
            assert_eq!(
                env.final_values(job_id).await,
                with_ids(
                    0,
                    &[
                        AggregatorValue::Int64(110),
                        AggregatorValue::Int64(3),
                        AggregatorValue::Float64(0.5),
                        AggregatorValue::Null,
                    ]
                ),
                "{what}"
            );
        }
    }
    env.finish().await;
    Ok(())
}

/// The job is retried after each rejected report.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_with_an_aggregator_of_maps_rejects_numbers_connections_and_maps_for_numbers()
-> anyhow::Result<()> {
    let map = AggregatorDescriptor::map_sum(MapResult::AllPairs);
    let mut maps = AggregatorMaps::default();
    let mut pairs = AggregatorMap::new();
    pairs.add(b"key", 1)?;
    maps.set(AggregatorId::new(0), pairs)?;
    let connected_child = AggregatorJob::child_of(2, 1, &[]).using(&[1]);

    let env = TestEnv::start().await;
    for (what, updates, maps, children, message) in [
        (
            "a number for a map",
            serialized_updates(&[(0, 1.into()), (1, 1.into())]),
            Vec::new(),
            Vec::new(),
            "updates aggregator 1 with a value of type Int64, but the aggregator is MapSum",
        ),
        (
            "a map for a number",
            serialized_updates(&[(0, 1.into())]),
            maps.to_bytes(),
            Vec::new(),
            "the task adds a map to aggregator 0, but the aggregator is Sum over Int64",
        ),
        (
            "a child that is connected to a map",
            Vec::new(),
            Vec::new(),
            vec![connected_child.child()],
            "child job 0 is invalid: a task is connected to aggregator 1, which adds up maps",
        ),
    ] {
        for max_num_retry in [0, 1] {
            let job = AggregatorJob {
                execution_policy: ExecutionPolicy {
                    max_num_retry,
                    ..ExecutionPolicy::default()
                },
                ..AggregatorJob::new(1, &[SUM, map]).using(&[])
            };
            let job_id = env.start_aggregator_root(&job).await;
            let (instance_id, _) = env.create_reading_instance(job_id, 0).await;
            let state = env
                .service
                .succeed_task_instance(
                    env.service.session_id(),
                    job_id,
                    instance_id,
                    0,
                    serialized_outputs::<i64>(&[]),
                    children.clone(),
                    updates.clone(),
                    maps.clone(),
                )
                .await?;
            assert_eq!(env.children_of(job_id).await, Vec::new(), "{what}");
            if max_num_retry == 0 {
                assert_eq!(state, JobState::Failed, "{what}");
                let error = &env.tree_errors(job_id).await[&job_id];
                assert!(error.contains(message), "{what}: {error}");
                continue;
            }
            assert_eq!(state, JobState::Running, "{what}");
            assert_eq!(
                env.run_updating_task(job_id, 0, &[(0, 3.into())], Vec::new())
                    .await,
                JobState::Running,
                "{what}"
            );
            env.wait_for_job_state(job_id, JobState::Succeeded).await;
            assert_eq!(
                env.final_values(job_id).await,
                with_ids(0, &[AggregatorValue::Int64(3), AggregatorValue::Null]),
                "{what}"
            );
        }
    }

    let job_id = env
        .start_aggregator_root(&AggregatorJob::new(1, &[SUM, map]).using(&[0]))
        .await;
    let (instance_id, _) = env.create_reading_instance(job_id, 0).await;
    let child = AggregatorJob::child_of(2, 1, &[map]).using(&[0]).child();
    env.report(job_id, 0, instance_id, &[5], vec![child])
        .await?;
    env.wait_for_job_state(job_id, JobState::BlockingOnChildren)
        .await;
    let children = env.children_of(job_id).await;
    let env = env.restart().await;
    env.run_aggregator_task(children[0], 0, &[Some(20)]).await;
    env.wait_for_job_state(job_id, JobState::Succeeded).await;
    assert_eq!(
        env.final_values(job_id).await,
        with_ids(0, &[AggregatorValue::Int64(25), AggregatorValue::Null])
    );
    assert_eq!(
        env.final_values(children[0]).await,
        with_ids(2, &[AggregatorValue::Null])
    );
    env.finish().await;
    Ok(())
}

/// Updates and connected outputs of the same tasks, and tasks that use only one of the two.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_mixes_updates_and_connected_outputs() -> anyhow::Result<()> {
    let mut env = TestEnv::start().await;
    let job = AggregatorJob {
        with_commit: true,
        is_last_task_dependent: true,
        ..AggregatorJob::new(4, &[SUM, MIN, MAX, AVE, SUM]).using(&[1, 3])
    };
    let job_id = env.start_aggregator_root(&job).await;
    for with_restart in [true, false] {
        if with_restart {
            // The contributions of a running job are lost with the success of its tasks.
            env.run_aggregator_task(job_id, 1, &[Some(-1000), Some(1000)])
                .await;
            let (instance_id, _) = env.create_reading_instance(job_id, 2).await;
            env.report_updates(
                (job_id, 2, instance_id),
                &[None::<i64>; 2],
                serialized_updates(&[(0, 1000.into()), (2, 1000.into()), (4, 1000.into())]),
                Vec::new(),
            )
            .await?;
            env = env.restart().await;
            continue;
        }
        let (instance_id, values) = env.create_reading_instance(job_id, 0).await;
        assert_eq!(values, [None, None]);
        env.report_updates(
            (job_id, 0, instance_id),
            &[Some(7), Some(2)],
            serialized_updates(&[
                (0, 10.into()),
                (2, (-5).into()),
                (4, AggregatorUpdateValue::Null),
            ]),
            Vec::new(),
        )
        .await?;
        env.run_aggregator_task(job_id, 1, &[Some(4), None]).await;
        let (instance_id, values) = env.create_reading_instance(job_id, 2).await;
        assert_eq!(values, [Some(4.0), Some(2.0)]);
        env.report_updates(
            (job_id, 2, instance_id),
            &[None::<i64>; 2],
            serialized_updates(&[(0, 20.into()), (2, (-6).into())]),
            Vec::new(),
        )
        .await?;
        let (instance_id, values) = env.create_reading_instance(job_id, 3).await;
        assert_eq!(values, [Some(4.0), Some(2.0)]);
        assert_eq!(
            env.report_updates(
                (job_id, 3, instance_id),
                &[Some(5), Some(3)],
                serialized_updates(&[(0, 0.into())]),
                Vec::new(),
            )
            .await?,
            JobState::CommitReady
        );
    }
    let expected_values = with_ids(
        0,
        &[
            AggregatorValue::Int64(30),
            AggregatorValue::Int64(4),
            AggregatorValue::Int64(-5),
            AggregatorValue::Float64(2.5),
            AggregatorValue::Null,
        ],
    );
    let env = env.restart().await;
    let (instance_id, context) = env.create_commit_instance(job_id).await;
    assert_eq!(
        SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&context)?,
        expected_values
    );
    env.commit_success(job_id, instance_id).await?;
    assert_eq!(env.final_values(job_id).await, expected_values);
    env.finish().await;
    Ok(())
}

/// The successor's connected input contains the update of its predecessor.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn only_the_first_successful_instance_of_a_task_updates_aggregators() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let planner = AggregatorJob::new(1, &[SUM]).using(&[]);
    let job_id = env.start_aggregator_root(&planner).await;
    let reader = AggregatorJob::child_of(1, 1, &[]);
    let updater = AggregatorJob {
        execution_policy: ExecutionPolicy {
            max_num_instances: 2,
            max_num_retry: 1,
            ..ExecutionPolicy::default()
        },
        ..AggregatorJob::child_of(1, 1, &[]).using(&[])
    };
    env.run_updating_task(
        job_id,
        0,
        &[(0, 1.into())],
        vec![updater.child(), reader.child()],
    )
    .await;
    let [updater_id, reader_id] = env.children_of(job_id).await[..] else {
        panic!("the root should have two children");
    };

    let (failing_id, _) = env.create_reading_instance(updater_id, 0).await;
    let (winning_id, _) = env.create_reading_instance(updater_id, 0).await;
    env.task_failure(updater_id, TaskId::Index(0), failing_id, "failure")
        .await?;
    let (losing_id, _) = env.create_reading_instance(updater_id, 0).await;
    env.report_updates::<i64>(
        (updater_id, 0, winning_id),
        &[],
        serialized_updates(&[(0, 10.into())]),
        Vec::new(),
    )
    .await?;
    for instance_id in [losing_id, winning_id, failing_id] {
        let stale_report = env
            .report_updates::<i64>(
                (updater_id, 0, instance_id),
                &[],
                serialized_updates(&[(0, 100.into())]),
                Vec::new(),
            )
            .await;
        assert!(
            matches!(
                stale_report,
                Err(StorageServerError::Cache(CacheError::StaleState(_)))
            ),
            "unexpected result {stale_report:?}"
        );
    }

    let (instance_id, values) = env.create_reading_instance(reader_id, 0).await;
    assert_eq!(values, [Some(11.0)]);
    env.report(reader_id, 0, instance_id, &[None::<i64>], Vec::new())
        .await?;
    assert_eq!(
        env.final_values(job_id).await,
        with_ids(0, &[AggregatorValue::Int64(11)])
    );
    env.finish().await;
    Ok(())
}

/// The planning root defines an aggregator of its own, so the map that its child, its grandchildren
/// and their children share doesn't start at 0.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn jobs_at_every_depth_update_the_aggregators_of_one_map() -> anyhow::Result<()> {
    const NUM_LEVELS: usize = 4;

    for with_restarts in [false, true] {
        let mut env = TestEnv::start().await;
        let root_id = env
            .start_aggregator_root(&AggregatorJob::new(1, &[MAX]).using(&[]))
            .await;
        let map = [("SUM(a)", 1), ("MIN(a)", 2), ("COUNT(*)", 3)];
        let updates = |value: i64| -> [(u32, AggregatorUpdateValue); 3] {
            map.map(|(key, raw_id)| (raw_id, if key == "COUNT(*)" { 1 } else { value }.into()))
        };
        let defining_job = AggregatorJob::child_of(1, 2, &[SUM, MIN, SUM]).using(&[]);
        // Every second level doesn't state the number of its ancestors' aggregators.
        let deeper_jobs = [
            AggregatorJob::child_of(4, 2, &[]).using(&[]),
            AggregatorJob::new(2, &[]),
        ];

        env.run_updating_task(root_id, 0, &[(0, 5.into())], vec![defining_job.child()])
            .await;
        let query_id = env.children_of(root_id).await[0];
        let mut job_id = query_id;
        for level in 0..NUM_LEVELS {
            if with_restarts {
                env.run_updating_task(job_id, 1, &updates(-1_000_000), Vec::new())
                    .await;
                env = env.restart().await;
            }
            let children = if level + 1 < NUM_LEVELS {
                vec![deeper_jobs[level % 2].child()]
            } else {
                Vec::new()
            };
            let scale = 10_i64.pow(u32::try_from(level)?);
            env.run_updating_task(job_id, 0, &updates(-scale), children)
                .await;
            env.run_updating_task(job_id, 1, &updates(3 * scale), Vec::new())
                .await;
            if with_restarts {
                env = env.restart().await;
            }
            if level + 1 < NUM_LEVELS {
                job_id = env.children_of(job_id).await[0];
            }
        }
        let expected_values = with_ids(
            1,
            &[
                AggregatorValue::Int64(2222),
                AggregatorValue::Int64(-1000),
                AggregatorValue::Int64(8),
            ],
        );
        for _ in 0..2 {
            assert_eq!(env.row_state(root_id).await, JobState::Succeeded);
            assert_eq!(env.final_values(query_id).await, expected_values);
            assert_eq!(
                env.final_values(root_id).await,
                with_ids(0, &[AggregatorValue::Int64(5)])
            );
            env = env.restart().await;
        }
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_nan_with_a_sign_ranks_above_all_numbers_in_both_ways_of_updating() -> anyhow::Result<()>
{
    const NEGATIVE_NAN: f64 = f64::from_bits(0xfff8_0000_0000_0001);

    let float64 = |operation: AggregatorOperation| -> AggregatorDescriptor {
        AggregatorDescriptor {
            operation,
            value_type: AggregatorValueType::Float64,
        }
    };
    let aggregators = [
        float64(AggregatorOperation::Min),
        float64(AggregatorOperation::Max),
    ];
    let env = TestEnv::start().await;
    for is_connected in [true, false] {
        let job = AggregatorJob::new(2, &aggregators);
        let job = if is_connected { job } else { job.using(&[]) };
        let job_id = env.start_aggregator_root(&job).await;
        for (task_index, value) in [NEGATIVE_NAN, f64::NEG_INFINITY].into_iter().enumerate() {
            let (instance_id, _) = env.create_reading_instance(job_id, task_index).await;
            let (contributions, updates) = if is_connected {
                (vec![value; 2], Vec::new())
            } else {
                (
                    Vec::new(),
                    serialized_updates(&[(0, value.into()), (1, value.into())]),
                )
            };
            env.report_updates(
                (job_id, task_index, instance_id),
                &contributions,
                updates,
                Vec::new(),
            )
            .await?;
        }
        let [
            (_, AggregatorValue::Float64(min)),
            (_, AggregatorValue::Float64(max)),
        ] = env.final_values(job_id).await[..]
        else {
            panic!("both aggregators should have a value");
        };
        assert_eq!(min.to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(max.to_bits(), f64::NAN.to_bits());
    }
    env.finish().await;
    Ok(())
}

/// Two random trees run at once, with a restart after every second step on average. One of them
/// succeeds. The other one fails or is cancelled, unless it succeeds before that.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn random_trees_count_each_contribution_once_despite_failures_cancels_and_restarts()
-> anyhow::Result<()> {
    const NUM_CASES: u64 = 24;

    let mut restarted_states = Vec::new();
    for seed in 0..NUM_CASES {
        RandomTrees::new(seed).run(&mut restarted_states).await?;
    }
    for expected in [
        (JobState::Running, false),
        (JobState::BlockingOnChildren, true),
        (JobState::CommitReady, true),
        (JobState::CleanupReady, true),
        (JobState::CleanupReady, false),
        (JobState::Succeeded, true),
        (JobState::Failed, true),
        (JobState::Failed, false),
        (JobState::Cancelled, true),
        (JobState::Cancelled, false),
    ] {
        let num_restarts = restarted_states
            .iter()
            .filter(|restarted| **restarted == expected)
            .count();
        println!("{expected:?}: {num_restarts}");
        assert!(num_restarts > 0, "no restart with a job in {expected:?}");
    }
    Ok(())
}

/// How a tree of [`RandomTrees`] ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fate {
    Success,
    Failure,
    Cancel,
}

/// A job of [`RandomTrees`], with the contribution of each task that succeeded.
struct RandomJob {
    job: AggregatorJob,
    id: JobId,
    parent: Option<usize>,
    depth: u32,
    contributions: BTreeMap<TaskIndex, i64>,

    /// The children that the first task submitted, before the job registers them.
    submitted_children: Vec<AggregatorJob>,
}

/// Random trees of jobs with aggregators on one storage service, and what their aggregators should
/// hold. The states of the jobs are those of their rows.
struct RandomTrees {
    seed: u64,
    rng: StdRng,
    jobs: Vec<RandomJob>,
}

impl RandomTrees {
    const MAX_NUM_JOBS: usize = 14;
    const MAX_TREE_DEPTH: u32 = 4;
    const OPERATIONS: [AggregatorDescriptor; 3] = [SUM, MIN, MAX];

    fn new(seed: u64) -> Self {
        Self {
            seed,
            rng: StdRng::seed_from_u64(seed),
            jobs: Vec::new(),
        }
    }

    /// Runs both trees to their ends. Adds each combination of a job's state and whether it has
    /// stored its aggregators, at a restart, to `restarted_states`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * The errors of the service.
    ///
    /// # Panics
    ///
    /// Panics if a check doesn't hold.
    async fn run(mut self, restarted_states: &mut Vec<(JobState, bool)>) -> anyhow::Result<()> {
        let fates = [
            Fate::Success,
            [Fate::Failure, Fate::Cancel][self.rng.random_range(0..2)],
        ];
        let mut env = TestEnv::start().await;
        for _ in fates {
            let job = self.random_job(0);
            let id = env.start_aggregator_root(&job).await;
            self.jobs.push(RandomJob {
                job,
                id,
                parent: None,
                depth: 0,
                contributions: BTreeMap::new(),
                submitted_children: Vec::new(),
            });
        }
        let mut is_ended_early = false;
        loop {
            let mut active_jobs = Vec::new();
            for (index, job) in self.jobs.iter().enumerate() {
                let state = env.row_state(job.id).await;
                if matches!(
                    state,
                    JobState::Running | JobState::CommitReady | JobState::CleanupReady
                ) {
                    active_jobs.push((index, state));
                }
            }
            let Some((job, state)) = active_jobs.choose(&mut self.rng).copied() else {
                break;
            };
            let fate = fates[self.root_of(job)];
            if !is_ended_early && fate != Fate::Success && self.rng.random_ratio(1, 8) {
                if fate == Fate::Cancel {
                    env.cancel(self.jobs[self.root_of(job)].id).await?;
                } else {
                    let id = self.jobs[job].id;
                    let task_id = if state == JobState::CommitReady {
                        TaskId::Commit
                    } else {
                        TaskId::Index(self.next_task(job))
                    };
                    let instance_id = env.create_instance(id, task_id).await;
                    env.task_failure(id, task_id, instance_id, "failure")
                        .await?;
                }
                is_ended_early = true;
            } else {
                self.step(&env, job, state).await?;
            }
            self.check_final_values(&env).await;
            if self.rng.random() {
                for job in &self.jobs {
                    restarted_states.push((
                        env.row_state(job.id).await,
                        env.has_aggregator_state(job.id).await,
                    ));
                }
                env = env.restart().await;
                for job in &mut self.jobs {
                    if env.row_state(job.id).await == JobState::Running {
                        job.contributions.clear();
                        job.submitted_children.clear();
                    }
                }
                self.check_final_values(&env).await;
            }
        }
        for (root, fate) in fates.into_iter().enumerate() {
            let state = env.row_state(self.jobs[root].id).await;
            assert_eq!(
                state == JobState::Succeeded,
                fate == Fate::Success || !is_ended_early,
                "seed {}: {fate:?} gave {state}",
                self.seed
            );
        }
        env.finish().await;
        Ok(())
    }

    /// Runs one task of `job`, which is in `state`, to success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * The errors of the service.
    ///
    /// # Panics
    ///
    /// Panics if the task gets other values than those of the model.
    async fn step(&mut self, env: &TestEnv, job: usize, state: JobState) -> anyhow::Result<()> {
        let id = self.jobs[job].id;
        let what = format!("seed {}, job {job} in {state}", self.seed);
        match state {
            JobState::CommitReady => {
                let (instance_id, context) = env.create_commit_instance(id).await;
                assert_eq!(
                    SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&context)?,
                    self.expected_final_values(job),
                    "{what}"
                );
                env.commit_success(id, instance_id).await?;
                return Ok(());
            }
            JobState::CleanupReady => {
                let instance_id = env.create_instance(id, TaskId::Cleanup).await;
                env.cleanup_success(id, instance_id).await?;
                return Ok(());
            }
            _ => {}
        }
        let task_index = self.next_task(job);
        let (instance_id, values) = env.create_reading_instance(id, task_index).await;
        let connected = self.jobs[job].job.connected.clone();
        let expected_values: Vec<_> = connected
            .iter()
            .map(|raw_id| match self.expected_value(job, *raw_id) {
                AggregatorValue::Int64(value) => Some(to_f64(value)),
                _ => None,
            })
            .collect();
        assert_eq!(values, expected_values, "{what}: the values read");

        let depth = self.jobs[job].depth;
        let mut children = Vec::new();
        if task_index == 0 && depth < Self::MAX_TREE_DEPTH {
            let num_submitted_children: usize = self
                .jobs
                .iter()
                .map(|job| job.submitted_children.len())
                .sum();
            let max_num_children =
                (Self::MAX_NUM_JOBS - self.jobs.len() - num_submitted_children).min(3);
            let num_visible = self.jobs[job].num_visible();
            for _ in 0..self.rng.random_range(0..=max_num_children) {
                children.push(self.random_job(num_visible));
            }
        }
        let contribution = self.rng.random_range(1..1 << 40);
        let updates: Vec<_> = self.jobs[job]
            .job
            .updated
            .iter()
            .map(|raw_id| (*raw_id, contribution.into()))
            .collect();
        env.report_updates(
            (id, task_index, instance_id),
            &vec![contribution; connected.len()],
            serialized_updates(&updates),
            children.iter().map(AggregatorJob::child).collect(),
        )
        .await?;
        self.jobs[job]
            .contributions
            .insert(task_index, contribution);
        if task_index == 0 {
            self.jobs[job].submitted_children = children;
        }
        if self.jobs[job].contributions.len() == self.jobs[job].job.num_tasks {
            let child_ids = env.children_of(id).await;
            let children = std::mem::take(&mut self.jobs[job].submitted_children);
            assert_eq!(child_ids.len(), children.len(), "{what}: the children");
            for (child, child_id) in children.into_iter().zip(child_ids) {
                self.jobs.push(RandomJob {
                    job: child,
                    id: child_id,
                    parent: Some(job),
                    depth: depth + 1,
                    contributions: BTreeMap::new(),
                    submitted_children: Vec::new(),
                });
            }
            assert!(self.jobs.len() <= Self::MAX_NUM_JOBS, "{what}: the jobs");
        }
        Ok(())
    }

    /// Checks the final values of every job that has succeeded.
    ///
    /// # Panics
    ///
    /// Panics if the check doesn't hold.
    async fn check_final_values(&self, env: &TestEnv) {
        for job in 0..self.jobs.len() {
            let id = self.jobs[job].id;
            if env.row_state(id).await == JobState::Succeeded {
                assert_eq!(
                    env.final_values(id).await,
                    self.expected_final_values(job),
                    "seed {}: the final values of job {job}",
                    self.seed
                );
            }
        }
    }

    /// # Returns
    ///
    /// A random job whose ancestors define `num_ancestor_aggregators` aggregators.
    fn random_job(&mut self, num_ancestor_aggregators: u32) -> AggregatorJob {
        let num_aggregators = self.rng.random_range(0..3);
        let aggregators: Vec<_> = (0..num_aggregators)
            .map(|_| Self::OPERATIONS[self.rng.random_range(0..Self::OPERATIONS.len())])
            .collect();
        let job = AggregatorJob {
            with_commit: self.rng.random(),
            with_cleanup: self.rng.random(),
            ..AggregatorJob::child_of(
                num_ancestor_aggregators,
                self.rng.random_range(1..3),
                &aggregators,
            )
        };
        let connected: Vec<_> = job
            .connected
            .iter()
            .copied()
            .filter(|_| self.rng.random())
            .collect();
        let updated = job
            .connected
            .iter()
            .copied()
            .filter(|raw_id| !connected.contains(raw_id) && self.rng.random_ratio(2, 3))
            .collect();
        AggregatorJob {
            updated,
            ..job.using(&connected)
        }
    }

    /// # Returns
    ///
    /// The first task of the running job `job` that hasn't succeeded.
    ///
    /// # Panics
    ///
    /// Panics if all have.
    fn next_task(&self, job: usize) -> TaskIndex {
        (0..self.jobs[job].job.num_tasks)
            .find(|task_index| !self.jobs[job].contributions.contains_key(task_index))
            .expect("a running job should have a task that hasn't succeeded")
    }

    /// # Returns
    ///
    /// The root of the tree of `job`.
    fn root_of(&self, job: usize) -> usize {
        self.jobs[job]
            .parent
            .map_or(job, |parent| self.root_of(parent))
    }

    /// # Returns
    ///
    /// The job that defines the aggregator `raw_id` of `job`.
    ///
    /// # Panics
    ///
    /// Panics if `job` can't use it.
    fn owner_of(&self, job: usize, raw_id: u32) -> usize {
        if raw_id >= self.jobs[job].job.num_ancestor_aggregators {
            return job;
        }
        self.owner_of(
            self.jobs[job]
                .parent
                .expect("an aggregator should have an owner"),
            raw_id,
        )
    }

    /// # Returns
    ///
    /// The value that the aggregator `raw_id` of `job` should have.
    fn expected_value(&self, job: usize, raw_id: u32) -> AggregatorValue {
        let owner = self.owner_of(job, raw_id);
        let contributions = (0..self.jobs.len())
            .filter(|contributor| {
                let AggregatorJob {
                    connected, updated, ..
                } = &self.jobs[*contributor].job;
                (connected.contains(&raw_id) || updated.contains(&raw_id))
                    && self.owner_of(*contributor, raw_id) == owner
            })
            .flat_map(|contributor| self.jobs[contributor].contributions.values().copied());
        let AggregatorJob {
            num_ancestor_aggregators,
            aggregators,
            ..
        } = &self.jobs[owner].job;
        match aggregators[(raw_id - num_ancestor_aggregators) as usize].operation {
            AggregatorOperation::Sum => contributions.reduce(|left, right| left + right),
            AggregatorOperation::Min => contributions.min(),
            _ => contributions.max(),
        }
        .map_or(AggregatorValue::Null, AggregatorValue::Int64)
    }

    /// # Returns
    ///
    /// The final values that `job` should have.
    fn expected_final_values(&self, job: usize) -> Vec<(AggregatorId, AggregatorValue)> {
        (self.jobs[job].job.num_ancestor_aggregators..self.jobs[job].num_visible())
            .map(|raw_id| (AggregatorId::new(raw_id), self.expected_value(job, raw_id)))
            .collect()
    }
}

impl RandomJob {
    /// # Returns
    ///
    /// The number of aggregators that the job's tasks can use.
    fn num_visible(&self) -> u32 {
        self.job.num_ancestor_aggregators + to_u32(self.job.aggregators.len())
    }
}

/// Sets the stored aggregator state of `job_id`.
///
/// # Panics
///
/// Panics if the update fails or doesn't change exactly one row.
async fn set_aggregator_state(pool: &MySqlPool, job_id: JobId, stored_state: Option<&[u8]>) {
    let result = sqlx::query("UPDATE `jobs` SET `serialized_aggregator_state` = ? WHERE `id` = ?;")
        .bind(stored_state)
        .bind(job_id)
        .execute(pool)
        .await
        .expect("the aggregator state update should succeed");
    assert_eq!(result.rows_affected(), 1);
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
/// The serialized aggregator updates of a task that sets `updates`, which are empty if there are
/// none.
fn serialized_updates(updates: &[(u32, AggregatorUpdateValue)]) -> Vec<u8> {
    let mut aggregator_updates = AggregatorUpdates::default();
    for (raw_id, value) in updates {
        aggregator_updates.set(AggregatorId::new(*raw_id), *value);
    }
    if aggregator_updates.is_empty() {
        Vec::new()
    } else {
        aggregator_updates.to_bytes()
    }
}

/// # Returns
///
/// `values` with the IDs that follow `first_raw_id`.
fn with_ids(first_raw_id: u32, values: &[AggregatorValue]) -> Vec<(AggregatorId, AggregatorValue)> {
    (first_raw_id..)
        .map(AggregatorId::new)
        .zip(values.iter().copied())
        .collect()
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
/// The descriptor of an integer aggregator.
const fn int64(operation: AggregatorOperation) -> AggregatorDescriptor {
    AggregatorDescriptor {
        operation,
        value_type: AggregatorValueType::Int64,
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
