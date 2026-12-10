//! A storage-only latency instrument for early publication and `SubmitJob`, on `MariaDB`.
//!
//! One run of this test measures one [`TestEnv`] with the early publication flag set by
//! `SPIDER_BENCH_EARLY_PUBLICATION` (`0` or `1`), labelled by `SPIDER_BENCH_RUN_LABEL`. It writes
//! `samples_<label>_flag<flag>.csv` and `table_<label>_flag<flag>.md` to the directory in
//! `SPIDER_TEST_INSTRUMENT_OUTPUT_DIR`, and does nothing if that variable is unset.
//!
//! Cells (time from the call to the first ready task in the task lane, and to the call's return):
//!
//! * `M1a`: `RegisterJob` then `StartJob`; `t_mid` is `RegisterJob`'s return.
//! * `M1b`: `SubmitJob`.
//! * `M2`: a parent task's success report with one child job of `k` tasks.
//! * `B_*`: the build time of the graph pieces of a job of `k` tasks.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;

use async_trait::async_trait;
use spider_core::job::JobState;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskIndex;
use spider_core::task::TdlContext;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_storage::cache::error::InternalError;
use spider_storage::cache::job::SharedJobControlBlock;
use spider_storage::cache::task::SharedTaskControlBlock;
use spider_storage::cache::task::SharedTerminationTaskControlBlock;
use spider_storage::cache::task::TaskGraph;
use spider_storage::cache::tree::TreeControlBlock;
use spider_storage::inbound_queue::InboundQueueSender;
use spider_storage::job_submission::CompressedJobSubmission;
use spider_storage::job_submission::ValidatedJobSubmission;
use spider_storage::state::JobCreationConfig;
use spider_storage::task_instance_pool::TaskInstanceMetadata;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::task_instance_pool::TaskInstancePoolConnector;
use spider_storage::test_hooks::TestHooks;
use spider_utils::shutdown::ShutdownHandle;

use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::task_graph_builder::SubmittedTaskGraph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;

fn env_count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn num_warmup() -> usize {
    env_count("SPIDER_BENCH_WARMUP", 50)
}

fn num_measured() -> usize {
    env_count("SPIDER_BENCH_MEASURED", 300)
}
const SHAPES: [usize; 2] = [1, 607];
const TASK_INPUT_BYTES: usize = 300;
const MAX_CLOCK_STEP_US: f64 = 500.0;
const ITERATION_PERIOD: Duration = Duration::from_millis(100);

struct Row {
    cell: &'static str,
    k: usize,
    iteration: usize,
    accepted: bool,
    t_first_us: Option<f64>,
    t_ret_us: f64,
    t_mid_us: Option<f64>,
}

struct Clock {
    base_instant: Instant,
    base_system_us: f64,
}

impl Clock {
    fn new() -> Self {
        Self {
            base_instant: Instant::now(),
            base_system_us: Self::system_us(),
        }
    }

    fn system_us() -> f64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64() * 1e6)
    }

    /// The offset of the realtime clock from the monotonic clock, in microseconds.
    fn offset_us(&self) -> f64 {
        Instant::now()
            .duration_since(self.base_instant)
            .as_secs_f64()
            .mul_add(-1e6, Self::system_us() - self.base_system_us)
    }
}

fn us(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

/// A task input of about `TASK_INPUT_BYTES` bytes that resembles a search task's input: a JSON-ish
/// record of an archive ID, a storage path and a query, with random hexadecimal fields.
fn task_input(seed: usize) -> Vec<u8> {
    let mut text = format!(
        "{{\"archive_id\":\"{:032x}\",\"storage\":\"s3://clp-archives/default/{:016x}\",\"query\":\
         \"{:064x}\",\"begin_ts\":{},\"end_ts\":{},\"ignore_case\":false,",
        rand::random::<u128>(),
        rand::random::<u64>(),
        rand::random::<u128>(),
        seed,
        seed + 1,
    );
    while text.len() < TASK_INPUT_BYTES - 2 {
        let _ = write!(
            text,
            "\"f{}\":\"{:08x}\",",
            text.len(),
            rand::random::<u32>()
        );
    }
    text.truncate(TASK_INPUT_BYTES - 2);
    text.push_str("\"}");
    text.into_bytes()
}

fn search_like_job(num_tasks: usize) -> CompressedJobSubmission {
    let mut graph = SubmittedTaskGraph::new(None, None).expect("graph creation");
    let bytes_type = DataTypeDescriptor::Value(ValueTypeDescriptor::bytes());
    let mut inputs = TaskGraphInputBuilder::new();
    for task_index in 0..num_tasks {
        graph
            .insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: "clp".to_owned(),
                    task_func: "search".to_owned(),
                },
                execution_policy: None,
                inputs: vec![bytes_type.clone()],
                outputs: vec![bytes_type.clone()],
                input_sources: None,
                wait_for: Vec::new(),
            })
            .expect("task insertion");
        inputs
            .append_task_input(&task_input(task_index))
            .expect("input appending");
    }
    CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(&graph).expect("graph compression"),
        compressed_serialized_job_inputs: compress_job_inputs(&inputs.build())
            .expect("input compression"),
    }
}

/// Spawns a poller of the task lane that returns the instant at which the first entry arrives.
fn spawn_poller(env: &TestEnv) -> tokio::task::JoinHandle<(Instant, JobId)> {
    let service = env.service.clone();
    tokio::spawn(async move {
        let entries = service
            .poll_ready_tasks(1, Duration::from_secs(10))
            .await
            .expect("poll should succeed");
        let at = Instant::now();
        let entry = entries.into_iter().next().expect("an entry should arrive");
        (at, entry.job_id)
    })
}

/// Drains `num_entries` entries of the task lane.
async fn drain_task_lane(env: &TestEnv, mut num_entries: usize) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while num_entries > 0 {
            let entries = env
                .service
                .poll_ready_tasks(num_entries, Duration::from_secs(1))
                .await
                .expect("poll should succeed");
            num_entries -= entries.len();
        }
    })
    .await
    .expect("the lane entries should arrive");
}

async fn settle_tree(env: &TestEnv, root_id: JobId) {
    env.cancel(root_id).await.expect("cancel should succeed");
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let rows = sqlx::query_as::<_, (JobId, JobState)>(
                "SELECT `id`, `state` FROM `jobs` WHERE `id` = ? OR `root_id` = ?;",
            )
            .bind(root_id)
            .bind(root_id)
            .fetch_all(&env.pool)
            .await
            .expect("tree row query");
            if rows.iter().all(|(_, state)| state.is_terminal()) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the tree should settle");
}

async fn measure_m1(env: &TestEnv, clock: &Clock, rows: &mut Vec<Row>) {
    for k in SHAPES {
        let job = search_like_job(k);
        for iteration in 0..(num_warmup() + num_measured()) {
            for is_submit in [false, true] {
                tokio::time::sleep(ITERATION_PERIOD).await;
                let poller = spawn_poller(env);
                tokio::time::sleep(Duration::from_millis(2)).await;
                let graph = job.compressed_serialized_task_graph.clone();
                let inputs = job.compressed_serialized_job_inputs.clone();
                let offset_before = clock.offset_us();
                let t0 = Instant::now();
                let (job_id, t_ret, t_mid) = if is_submit {
                    let submitted = env
                        .service
                        .submit_job(
                            env.resource_group_id,
                            graph,
                            inputs,
                            SubmissionToken::generate(),
                            true,
                        )
                        .await
                        .expect("submit should succeed");
                    (submitted.job_id, Instant::now(), None)
                } else {
                    let job_id = env
                        .service
                        .register_job(env.resource_group_id, graph, inputs)
                        .await
                        .expect("register should succeed");
                    let t_mid = Instant::now();
                    env.service
                        .start_job(job_id)
                        .await
                        .expect("start should succeed");
                    (job_id, Instant::now(), Some(t_mid))
                };
                let (t_first, first_job_id) = poller.await.expect("poller should join");
                let offset_after = clock.offset_us();
                assert_eq!(
                    first_job_id, job_id,
                    "the first lane entry should be this job's"
                );
                if iteration >= num_warmup() {
                    rows.push(Row {
                        cell: if is_submit { "M1b" } else { "M1a" },
                        k,
                        iteration: iteration - num_warmup(),
                        accepted: (offset_after - offset_before).abs() <= MAX_CLOCK_STEP_US,
                        t_first_us: Some(us(t_first.saturating_duration_since(t0))),
                        t_ret_us: us(t_ret.duration_since(t0)),
                        t_mid_us: t_mid.map(|t| us(t.duration_since(t0))),
                    });
                }
                drain_task_lane(env, k - 1).await;
                settle_tree(env, job_id).await;
            }
        }
    }
}

async fn measure_m2(env: &TestEnv, clock: &Clock, rows: &mut Vec<Row>) {
    let root = search_like_job(1);
    for k in SHAPES {
        let child = search_like_job(k);
        for iteration in 0..(num_warmup() + num_measured()) {
            tokio::time::sleep(ITERATION_PERIOD).await;
            let root_id = env
                .service
                .register_job(
                    env.resource_group_id,
                    root.compressed_serialized_task_graph.clone(),
                    root.compressed_serialized_job_inputs.clone(),
                )
                .await
                .expect("register should succeed");
            env.service
                .start_job(root_id)
                .await
                .expect("start should succeed");
            drain_task_lane(env, 1).await;
            let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
            let children = vec![CompressedJobSubmission {
                compressed_serialized_task_graph: child.compressed_serialized_task_graph.clone(),
                compressed_serialized_job_inputs: child.compressed_serialized_job_inputs.clone(),
            }];
            let report = env.task_success(root_id, 0, task_instance_id, b"out", children);
            let poller = spawn_poller(env);
            tokio::time::sleep(Duration::from_millis(2)).await;
            let offset_before = clock.offset_us();
            let t0 = Instant::now();
            let state = report.await.expect("the report should succeed");
            let t_ret = Instant::now();
            let (t_first, first_job_id) = poller.await.expect("poller should join");
            let offset_after = clock.offset_us();
            assert_eq!(state, JobState::BlockingOnChildren);
            assert_ne!(first_job_id, root_id);
            if iteration >= num_warmup() {
                rows.push(Row {
                    cell: "M2",
                    k,
                    iteration: iteration - num_warmup(),
                    accepted: (offset_after - offset_before).abs() <= MAX_CLOCK_STEP_US,
                    t_first_us: Some(us(t_first.saturating_duration_since(t0))),
                    t_ret_us: us(t_ret.duration_since(t0)),
                    t_mid_us: None,
                });
            }
            drain_task_lane(env, k - 1).await;
            settle_tree(env, root_id).await;
        }
    }
}

#[derive(Clone)]
struct NullSender;

#[async_trait]
impl InboundQueueSender for NullSender {
    async fn send_task_ready(
        &self,
        _resource_group_id: ResourceGroupId,
        _job_id: JobId,
        _task_indices: Vec<TaskIndex>,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn send_commit_ready(
        &self,
        _resource_group_id: ResourceGroupId,
        _job_id: JobId,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn send_cleanup_ready(
        &self,
        _resource_group_id: ResourceGroupId,
        _job_id: JobId,
    ) -> Result<(), InternalError> {
        Ok(())
    }
}

#[derive(Clone)]
struct NullPool {
    next_id: Arc<AtomicU64>,
}

#[async_trait]
impl TaskInstancePoolConnector for NullPool {
    fn get_next_available_task_instance_id(&self) -> TaskInstanceId {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    async fn register_task_instance(
        &self,
        _tcb: SharedTaskControlBlock,
        _registration: TaskInstanceMetadata,
    ) -> Result<(), InternalError> {
        Ok(())
    }

    async fn register_termination_task_instance(
        &self,
        _termination_tcb: SharedTerminationTaskControlBlock,
        _registration: TaskInstanceMetadata,
    ) -> Result<(), InternalError> {
        Ok(())
    }
}

fn build_rows(cell: &'static str, k: usize, samples: Vec<f64>, rows: &mut Vec<Row>) {
    for (iteration, sample) in samples.into_iter().skip(num_warmup()).enumerate() {
        rows.push(Row {
            cell,
            k,
            iteration,
            accepted: true,
            t_first_us: None,
            t_ret_us: sample,
            t_mid_us: None,
        });
    }
}

async fn measure_build(env: &TestEnv, rows: &mut Vec<Row>) {
    let _ = env;
    for k in SHAPES {
        let job = search_like_job(k);
        let copy = || CompressedJobSubmission {
            compressed_serialized_task_graph: job.compressed_serialized_task_graph.clone(),
            compressed_serialized_job_inputs: job.compressed_serialized_job_inputs.clone(),
        };
        let mut validated_us = Vec::new();
        let mut task_graph_us = Vec::new();
        let mut jcb_create_us = Vec::new();
        let mut jcb_started_us = Vec::new();
        for _ in 0..(num_warmup() + num_measured()) {
            let submission = copy();
            let t0 = Instant::now();
            let validated = ValidatedJobSubmission::create(submission).expect("validation");
            validated_us.push(us(t0.elapsed()));

            let submission = copy();
            let validated_for_graph =
                ValidatedJobSubmission::create(submission).expect("validation");
            let t0 = Instant::now();
            let task_graph = TaskGraph::create(validated_for_graph)
                .await
                .expect("task graph");
            task_graph_us.push(us(t0.elapsed()));
            drop(task_graph);

            for is_started in [false, true] {
                let submission = ValidatedJobSubmission::create(copy()).expect("validation");
                let (tree, _receivers) = TreeControlBlock::new(ShutdownHandle::new());
                let pool = NullPool {
                    next_id: Arc::new(AtomicU64::new(1)),
                };
                let t0 = Instant::now();
                let result = if is_started {
                    SharedJobControlBlock::create_started(
                        JobId::from(1u64),
                        ResourceGroupId::default(),
                        submission,
                        NullSender,
                        pool,
                        TestHooks::default(),
                        tree,
                    )
                    .await
                } else {
                    SharedJobControlBlock::create(
                        JobId::from(1u64),
                        ResourceGroupId::default(),
                        submission,
                        NullSender,
                        pool,
                        TestHooks::default(),
                        tree,
                    )
                    .await
                };
                let elapsed = us(t0.elapsed());
                drop(result.expect("jcb creation"));
                if is_started {
                    jcb_started_us.push(elapsed);
                } else {
                    jcb_create_us.push(elapsed);
                }
            }
            drop(validated);
        }
        build_rows("B_validate", k, validated_us, rows);
        build_rows("B_taskgraph", k, task_graph_us, rows);
        build_rows("B_jcb_create", k, jcb_create_us, rows);
        build_rows("B_jcb_create_started", k, jcb_started_us, rows);
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = p * (sorted.len() - 1) as f64;
    let (low, high) = (rank.floor() as usize, rank.ceil() as usize);
    (sorted[high] - sorted[low]).mul_add(rank - rank.floor(), sorted[low])
}

fn table(rows: &[Row]) -> String {
    let mut out = String::from(
        "| cell | k | metric | n | median (us) | p10 | p90 | mean \
         |\n|---|---|---|---|---|---|---|---|\n",
    );
    let mut keys: Vec<(&str, usize)> = rows.iter().map(|r| (r.cell, r.k)).collect();
    keys.dedup();
    keys.sort_unstable();
    keys.dedup();
    for (cell, k) in keys {
        let selected: Vec<&Row> = rows
            .iter()
            .filter(|r| r.cell == cell && r.k == k && r.accepted)
            .collect();
        type Getter = fn(&Row) -> Option<f64>;
        let metrics: [(&str, Getter); 3] = [
            ("first_task", |r| r.t_first_us),
            ("return", |r| Some(r.t_ret_us)),
            ("register_return", |r| r.t_mid_us),
        ];
        for (name, get) in metrics {
            let mut values: Vec<f64> = selected.iter().filter_map(|r| get(r)).collect();
            if values.is_empty() {
                continue;
            }
            values.sort_by(f64::total_cmp);
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let _ = writeln!(
                out,
                "| {cell} | {k} | {name} | {} | {:.1} | {:.1} | {:.1} | {:.1} |",
                values.len(),
                percentile(&values, 0.5),
                percentile(&values, 0.1),
                percentile(&values, 0.9),
                mean
            );
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn submission_latency_instrument() {
    let Ok(output_dir) = std::env::var("SPIDER_TEST_INSTRUMENT_OUTPUT_DIR") else {
        eprintln!("SPIDER_TEST_INSTRUMENT_OUTPUT_DIR is unset; skipping the instrument");
        return;
    };
    let early_publication = std::env::var("SPIDER_BENCH_EARLY_PUBLICATION").as_deref() == Ok("1");
    let label = std::env::var("SPIDER_BENCH_RUN_LABEL").unwrap_or_else(|_| "run".to_owned());
    let env = TestEnv::start_with_config(TestRuntimeConfig {
        task_instance_pool: TaskInstancePoolConfig {
            execution_manager_stale_cutoff_sec: 24 * 60 * 60,
            ..TaskInstancePoolConfig::default()
        },
        job_creation: JobCreationConfig { early_publication },
        disables_leaked_transaction_check: true,
        ..TestRuntimeConfig::default()
    })
    .await;
    let clock = Clock::new();
    let mut rows = Vec::new();
    measure_build(&env, &mut rows).await;
    measure_m1(&env, &clock, &mut rows).await;
    measure_m2(&env, &clock, &mut rows).await;
    env.finish().await;

    let flag = u8::from(early_publication);
    let mut csv =
        String::from("label,flag,cell,k,iteration,accepted,t_first_us,t_ret_us,t_mid_us\n");
    for row in &rows {
        let _ = writeln!(
            csv,
            "{label},{flag},{},{},{},{},{},{:.1},{}",
            row.cell,
            row.k,
            row.iteration,
            u8::from(row.accepted),
            row.t_first_us.map_or(String::new(), |v| format!("{v:.1}")),
            row.t_ret_us,
            row.t_mid_us.map_or(String::new(), |v| format!("{v:.1}")),
        );
    }
    let dir = std::path::Path::new(&output_dir);
    std::fs::create_dir_all(dir).expect("output dir");
    std::fs::write(dir.join(format!("samples_{label}_flag{flag}.csv")), csv).expect("csv write");
    let md = format!(
        "# Run {label}, early_publication = {early_publication}\n\n{}",
        table(&rows)
    );
    std::fs::write(dir.join(format!("table_{label}_flag{flag}.md")), md).expect("md write");
}
