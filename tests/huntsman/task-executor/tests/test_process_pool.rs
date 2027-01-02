//! End-to-end tests of [`spider_execution_manager::process_pool::ProcessPool`] against the real
//! task-executor binary.
//!
//! Mirrors `tests/executor.rs` but exercises the pool's `execute` API rather than the raw
//! [`task_executor_tests::ExecutorHandle`]. Adds coverage for the paths that respawn the executor:
//!
//! * Hard timeout — a long-running task is force-killed when the parent's timer fires.
//! * Invalid response — malformed and oversized frames require a fresh executor.
//! * Crash — a panicking task aborts the executor process.
//!
//! Each of those paths is followed by a second `execute` that asserts the pool transparently
//! respawned the child and is ready to serve again.
//!
//! The tests of pools with several executors use `signal_and_wait` tasks to make executions
//! overlap.

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMap;
use spider_core::task::AggregatorMaps;
use spider_core::task::AggregatorUpdateValue;
use spider_core::task::AggregatorUpdates;
use spider_core::task::AggregatorValue;
use spider_core::task::TdlContext;
use spider_core::task::TimeoutPolicy;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;
use spider_core::types::io::ExecutionContext;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskInput;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::io::TaskOutputsSerializer;
use spider_execution_manager::executor_log_collection::{self};
use spider_execution_manager::process_pool::ExecuteRequest;
use spider_execution_manager::process_pool::InternalError;
use spider_execution_manager::process_pool::Outcome;
use spider_execution_manager::process_pool::ProcessPool;
use spider_execution_manager::process_pool::ProcessPoolConfig;
use spider_task_executor::ExecutorError;
use spider_tdl::TdlError;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::PACKAGE_NAME;
use test_utils::SignalDir;
use test_utils::decode_single_output;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;
use tokio::io::AsyncBufReadExt;
use tokio::io::BufReader;

/// Generous timeout for tasks expected to finish quickly.
const NORMAL_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum length, in bytes, of a captured executor log line.
const MAX_LOG_LINE_BYTES: usize = 64 * 1024;

/// Hard timeout chosen to fire well before [`SLOW_FIB_INDEX`] can complete even on a fast host.
/// Tokio's sleep granularity is comfortably below this value.
const SHORT_TIMEOUT: Duration = Duration::from_millis(200);

/// Fibonacci index whose naive-recursive execution takes well over [`SHORT_TIMEOUT`] on any
/// realistic host (`fib(45)` ~= 1.1×10^9 recursive calls — about a second in release mode).
const SLOW_FIB_INDEX: u64 = 45;

/// Builds a fresh [`ProcessPool`] wired to the test-harness env (executor binary + package dir),
/// with the executors' logs forwarded into a sink.
///
/// Must be called from within a tokio runtime: both the log actor and the pool's first executor are
/// spawned on the current runtime.
///
/// # Returns
///
/// A ready-to-use pool whose handle already holds a spawned executor.
///
/// # Panics
///
/// Panics if [`ProcessPool::new`] fails — i.e., the task-executor binary cannot be spawned.
fn build_pool() -> ProcessPool {
    let (log_handle, _log_join) =
        executor_log_collection::spawn(tokio::io::sink(), ShutdownHandle::new());
    ProcessPool::new(pool_config(1, task_executor_bin()), log_handle).expect("construct pool")
}

/// Builds the configuration of a pool that runs `num_executors` instances of
/// `executor_binary_path`.
///
/// # Returns
///
/// The pool configuration.
///
/// # Panics
///
/// Panics if `num_executors` is zero.
fn pool_config(num_executors: usize, executor_binary_path: PathBuf) -> ProcessPoolConfig {
    ProcessPoolConfig {
        num_executors: NonZeroUsize::new(num_executors).expect("non-zero executor count"),
        executor_binary_path,
        package_dir: tdl_package_dir(),
        max_log_line_bytes: NonZeroUsize::new(MAX_LOG_LINE_BYTES).expect("non-zero line cap"),
        inherited_env: Vec::new(),
    }
}

/// Builds an [`ExecuteRequest`] targeting `task_func` in the integration package.
///
/// # Returns
///
/// A request with fresh IDs, a placeholder [`TimeoutPolicy`] (which the pool ignores — the caller
/// supplies `hard_timeout` directly to [`ProcessPool::execute`]), and the supplied `inputs`.
fn make_request(task_func: &str, inputs: Vec<TaskInput>) -> ExecuteRequest {
    let mut serializer = TaskInputsSerializer::new();
    for input in inputs {
        serializer
            .append(input)
            .expect("input serialization should succeed");
    }

    ExecuteRequest {
        job_id: JobId::random(),
        task_id: TaskId::Index(0),
        resource_group_id: ResourceGroupId::random(),
        ctx: ExecutionContext {
            task_instance_id: 1,
            tdl_context: TdlContext {
                package: PACKAGE_NAME.to_owned(),
                task_func: task_func.to_owned(),
            },
            timeout_policy: TimeoutPolicy {
                soft_timeout_ms: 100,
                hard_timeout_ms: 1000,
            },
            serialized_task_io: serializer.release(),
            num_aggregators: 0,
        },
    }
}

/// Runs an invalid first response followed by a real executor in a replacement process.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`std::fs::create_dir`]'s errors.
/// * [`std::os::unix::fs::symlink`]'s errors.
/// * [`std::fs::write`]'s errors.
/// * [`std::fs::set_permissions`]'s errors.
/// * [`ProcessPool::new`]'s errors.
/// * [`ProcessPool::execute`]'s errors.
/// * [`std::fs::read_to_string`]'s errors.
/// * [`std::fs::remove_dir_all`]'s errors.
#[cfg(unix)]
async fn assert_invalid_response_respawns(frame: &str) -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let directory =
        std::env::temp_dir().join(format!("spider-invalid-response-{}", JobId::random()));
    std::fs::create_dir(&directory)?;
    let script = directory.join("executor");
    let processes = directory.join("processes");
    std::os::unix::fs::symlink(task_executor_bin(), directory.join("real-executor"))?;
    std::fs::write(
        &script,
        format!(
            r#"#!/bin/sh
directory=${{0%/*}}
echo "$$" >> "$directory/processes"
if [ ! -e "$directory/spawned" ]; then
  touch "$directory/spawned"
  printf '{frame}'
  exec sleep 60
fi
exec "$directory/real-executor"
"#
        ),
    )?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;
    let (log_handle, _log_join) =
        executor_log_collection::spawn(tokio::io::sink(), ShutdownHandle::new());
    let pool = ProcessPool::new(pool_config(1, script), log_handle)?;
    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&7_u64)),
            NORMAL_TIMEOUT,
        )
        .await?;
    assert!(
        matches!(outcome, Outcome::InvalidResponse { .. }),
        "got {outcome:?}"
    );
    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&7_u64)),
            NORMAL_TIMEOUT,
        )
        .await?;
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success after respawn, got {outcome:?}");
    };
    assert_eq!(decode_single_output::<u64>(&outputs), 13);
    let process_ids = std::fs::read_to_string(processes)?;
    let process_ids: Vec<_> = process_ids.lines().collect();
    assert_eq!(process_ids.len(), 2);
    assert_ne!(process_ids[0], process_ids[1]);
    drop(pool);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn fibonacci_succeeds() {
    let pool = build_pool();
    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&10_u64)),
            NORMAL_TIMEOUT,
        )
        .await
        .expect("execute");
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success, got {outcome:?}");
    };
    assert_eq!(decode_single_output::<u64>(&outputs), 55);
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn always_fail_reports_task_error() {
    let pool = build_pool();
    let outcome = pool
        .execute(make_request("always_fail", vec![]), NORMAL_TIMEOUT)
        .await
        .expect("execute");
    let Outcome::InTaskFailure { error, .. } = outcome else {
        panic!("expected InTaskFailure, got {outcome:?}");
    };
    let err: ExecutorError = rmp_serde::from_slice(&error).expect("decode ExecutorError");
    let ExecutorError::TaskError(TdlError::ExecutionError(message)) = err else {
        panic!("expected TaskError(ExecutionError), got {err:?}");
    };
    assert!(
        message.contains("always_fail"),
        "unexpected message: {message}"
    );
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn always_panic_returns_crash_then_respawns() {
    let pool = build_pool();

    let outcome = pool
        .execute(make_request("always_panic", vec![]), NORMAL_TIMEOUT)
        .await
        .expect("execute (crash)");
    assert!(
        matches!(outcome, Outcome::ExecutorCrash { .. }),
        "expected ExecutorCrash, got {outcome:?}",
    );

    // The pool must have respawned the executor before returning. A follow-up call must succeed
    // against the fresh process.
    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&7_u64)),
            NORMAL_TIMEOUT,
        )
        .await
        .expect("execute (after respawn)");
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success after respawn, got {outcome:?}");
    };
    assert_eq!(decode_single_output::<u64>(&outputs), 13);
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn hard_timeout_kills_then_respawns() {
    let pool = build_pool();

    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&SLOW_FIB_INDEX)),
            SHORT_TIMEOUT,
        )
        .await
        .expect("execute (timeout)");
    let Outcome::Timeout { hard_timeout } = outcome else {
        panic!("expected Timeout, got {outcome:?}");
    };
    assert_eq!(hard_timeout, SHORT_TIMEOUT);

    // The pool must have respawned the executor before returning. A follow-up call must succeed
    // against the fresh process.
    let outcome = pool
        .execute(
            make_request("fibonacci", single_input(&7_u64)),
            NORMAL_TIMEOUT,
        )
        .await
        .expect("execute (after respawn)");
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success after respawn, got {outcome:?}");
    };
    assert_eq!(decode_single_output::<u64>(&outputs), 13);
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn requests_that_wait_in_an_executor_run_in_order() -> anyhow::Result<()> {
    const NUM_LARGE_REQUESTS: usize = 3;
    const PAYLOAD_SIZE: usize = 2 * 1024 * 1024;

    let pool = build_pool();
    let mut executor = pool.lease().await?;
    let items = |index: usize| -> Vec<String> { vec![index.to_string(), "x".repeat(PAYLOAD_SIZE)] };
    for index in 0..NUM_LARGE_REQUESTS {
        executor
            .send(make_request("sleep_and_echo", single_input(&items(index))))
            .await?;
        if index == 0 {
            continue;
        }
        let outcome = executor.receive(NORMAL_TIMEOUT).await?;
        let Outcome::Success { outputs, .. } = outcome else {
            panic!("expected Success, got {outcome:?}");
        };
        assert!(decode_single_output::<Vec<String>>(&outputs) == items(index - 1));
    }
    let outcome = executor.receive(NORMAL_TIMEOUT).await?;
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success, got {outcome:?}");
    };
    assert!(decode_single_output::<Vec<String>>(&outputs) == items(NUM_LARGE_REQUESTS - 1));
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn a_request_that_waits_in_a_killed_executor_runs_in_the_next_one() -> anyhow::Result<()> {
    let pool = build_pool();
    for (task_func, inputs) in [
        ("always_panic", Vec::new()),
        ("fibonacci", single_input(&SLOW_FIB_INDEX)),
    ] {
        let mut executor = pool.lease().await?;
        executor.send(make_request(task_func, inputs)).await?;
        executor
            .send(make_request("fibonacci", single_input(&7_u64)))
            .await?;
        let outcome = executor.receive(SHORT_TIMEOUT).await?;
        assert!(
            matches!(
                outcome,
                Outcome::ExecutorCrash { .. } | Outcome::Timeout { .. }
            ),
            "got {outcome:?}"
        );
        let outcome = executor.receive(NORMAL_TIMEOUT).await?;
        let Outcome::Success { outputs, .. } = outcome else {
            panic!("expected Success after respawn, got {outcome:?}");
        };
        assert_eq!(decode_single_output::<u64>(&outputs), 13);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn an_executor_that_still_runs_a_request_never_goes_back_to_the_pool() -> anyhow::Result<()> {
    let signals = SignalDir::new();
    let pool = build_pool();
    let mut executor = pool.lease().await?;
    executor
        .send(make_request(
            "signal_and_wait",
            signals.task_inputs("running", &["end"]),
        ))
        .await?;
    assert!(signals.wait_for("running", NORMAL_TIMEOUT).await);
    drop(executor);
    assert!(matches!(pool.lease().await, Err(InternalError::NotRunning)));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn oversized_frame_respawns_executor() -> anyhow::Result<()> {
    assert_invalid_response_respawns(r"\377\377\377\377").await
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn malformed_frame_respawns_executor() -> anyhow::Result<()> {
    assert_invalid_response_respawns(r"\000\000\000\001\377").await
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn response_larger_than_eight_mib_preserves_outputs() -> anyhow::Result<()> {
    const PAYLOAD_SIZE: usize = 10 * 1024 * 1024;
    let pool = build_pool();
    let outcome = pool
        .execute(
            make_request("generate_payload", single_input(&PAYLOAD_SIZE)),
            NORMAL_TIMEOUT,
        )
        .await?;
    let Outcome::Success {
        outputs, children, ..
    } = outcome
    else {
        panic!("expected Success, got {outcome:?}");
    };
    assert!(outputs.len() > 8 * 1024 * 1024);
    assert_eq!(
        decode_single_output::<String>(&outputs),
        "x".repeat(PAYLOAD_SIZE)
    );
    assert_eq!(
        children,
        [] as [spider_core::job::submission::ChildJobSubmission; 0]
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn nullable_inputs_and_outputs_carry_null() -> anyhow::Result<()> {
    const VALUES: (Option<i64>, Option<f64>) = (Some(-7), None);

    let pool = build_pool();
    let inputs = [single_input(&VALUES.0), single_input(&VALUES.1)].concat();
    let outcome = pool
        .execute(make_request("echo_nullable", inputs), NORMAL_TIMEOUT)
        .await?;
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success, got {outcome:?}");
    };
    assert_eq!(outputs, TaskOutputsSerializer::from_tuple(&VALUES)?);
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn ranges_of_the_largest_values_reach_the_parent() -> anyhow::Result<()> {
    const VALUES: [i64; 12] = [3, 50, 20, 11, 8, 40, 30, 7, 60, 15, 10, 9];

    let pool = build_pool();
    for (cutoff, expected_ranges) in [
        // The best 10 of the 12 values, in ranges of 2.
        (None, Some(vec![(50, 2), (30, 2), (15, 2), (10, 2), (8, 2)])),
        (Some(30), Some(vec![(60, 1), (50, 1), (40, 1)])),
        (Some(60), None),
    ] {
        let inputs = [
            single_input(&VALUES),
            single_input(&10_i64),
            single_input(&cutoff),
        ]
        .concat();
        let outcome = pool
            .execute(
                make_request("report_largest_values", inputs),
                NORMAL_TIMEOUT,
            )
            .await?;
        let Outcome::Success { outputs, .. } = outcome else {
            panic!("expected Success, got {outcome:?}");
        };
        assert_eq!(
            decode_single_output::<Option<Vec<(i64, i64)>>>(&outputs),
            expected_ranges,
            "with the cutoff {cutoff:?}"
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn task_reads_the_number_of_aggregators() -> anyhow::Result<()> {
    let pool = build_pool();
    for num_aggregators in [0, 1024] {
        let mut request = make_request("count_aggregators", Vec::new());
        request.ctx.num_aggregators = num_aggregators;
        let outcome = pool.execute(request, NORMAL_TIMEOUT).await?;
        let Outcome::Success { outputs, .. } = outcome else {
            panic!("expected Success, got {outcome:?}");
        };
        assert_eq!(
            decode_single_output::<i64>(&outputs),
            i64::from(num_aggregators)
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn commit_task_reads_aggregator_values() -> anyhow::Result<()> {
    let aggregator_values = vec![
        (AggregatorId::new(1), AggregatorValue::Int64(-7)),
        (AggregatorId::new(2), AggregatorValue::Null),
    ];

    let pool = build_pool();
    let mut request = make_request("echo_aggregator_values", Vec::new());
    request.task_id = TaskId::Commit;
    request.ctx.serialized_task_io = SerializedTaskOutputs::serialize_with_aggregator_values(
        &[vec![1, 2, 3]],
        &aggregator_values,
    )?
    .to_raw();
    let outcome = pool.execute(request, NORMAL_TIMEOUT).await?;
    let Outcome::Success { outputs, .. } = outcome else {
        panic!("expected Success, got {outcome:?}");
    };
    assert_eq!(
        decode_single_output::<Vec<(AggregatorId, AggregatorValue)>>(&outputs),
        aggregator_values
    );
    Ok(())
}

/// Each instance that updates aggregators is followed by one that updates none.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn only_a_successful_task_updates_aggregators() -> anyhow::Result<()> {
    let updates = [
        (AggregatorId::new(5), AggregatorUpdateValue::Float64(0.5)),
        (AggregatorId::new(0), AggregatorUpdateValue::Int64(1)),
        (AggregatorId::new(3), AggregatorUpdateValue::Int64(3)),
        (AggregatorId::new(0), AggregatorUpdateValue::Int64(-2)),
        (AggregatorId::new(3), AggregatorUpdateValue::Null),
    ];
    let make_updating_request = |updates: &[(AggregatorId, AggregatorUpdateValue)],
                                 ending: &str| {
        let mut inputs = single_input(&updates);
        inputs.extend(single_input(&ending));
        let mut request = make_request("update_aggregators", inputs);
        request.ctx.num_aggregators = 6;
        request
    };

    let pool = build_pool();
    for ending in ["failure", "panic", "hang", "success"] {
        let hard_timeout = if ending == "hang" {
            SHORT_TIMEOUT
        } else {
            NORMAL_TIMEOUT
        };
        let outcome = pool
            .execute(make_updating_request(&updates, ending), hard_timeout)
            .await?;
        match (ending, outcome) {
            ("failure", Outcome::InTaskFailure { .. })
            | ("panic", Outcome::ExecutorCrash { .. })
            | ("hang", Outcome::Timeout { .. }) => {}
            (
                "success",
                Outcome::Success {
                    aggregator_updates, ..
                },
            ) => {
                assert_eq!(
                    AggregatorUpdates::from_bytes(&aggregator_updates)?.as_slice(),
                    [
                        (AggregatorId::new(0), AggregatorUpdateValue::Int64(-2)),
                        (AggregatorId::new(3), AggregatorUpdateValue::Null),
                        (AggregatorId::new(5), AggregatorUpdateValue::Float64(0.5)),
                    ]
                );
            }
            (_, outcome) => panic!("unexpected outcome of {ending}: {outcome:?}"),
        }
        let outcome = pool
            .execute(make_updating_request(&[], "success"), NORMAL_TIMEOUT)
            .await?;
        let Outcome::Success {
            aggregator_updates, ..
        } = outcome
        else {
            panic!("expected Success after {ending}, got {outcome:?}");
        };
        assert_eq!(aggregator_updates, Vec::<u8>::new());
    }

    let unknown = [(AggregatorId::new(6), AggregatorUpdateValue::Null)];
    let outcome = pool
        .execute(make_updating_request(&unknown, "success"), NORMAL_TIMEOUT)
        .await?;
    assert!(
        matches!(outcome, Outcome::InTaskFailure { .. }),
        "expected a rejected update, got {outcome:?}"
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn concurrent_executions_run_on_distinct_executors() -> anyhow::Result<()> {
    const NAMES: [&str; 3] = ["a", "b", "c"];

    let signals = SignalDir::new();
    let (log_handle, _log_join) =
        executor_log_collection::spawn(tokio::io::sink(), ShutdownHandle::new());
    let pool = ProcessPool::new(pool_config(NAMES.len(), task_executor_bin()), log_handle)?;

    // Every task waits for all the tasks to start, so none of them succeeds unless all overlap.
    let executions = NAMES.map(|name| {
        pool.execute(
            make_request("signal_and_wait", signals.task_inputs(name, &NAMES)),
            NORMAL_TIMEOUT,
        )
    });
    let mut process_ids = HashSet::new();
    for outcome in futures_util::future::try_join_all(executions).await? {
        let Outcome::Success { outputs, .. } = outcome else {
            panic!("expected Success, got {outcome:?}");
        };
        process_ids.insert(decode_single_output::<u32>(&outputs));
    }
    assert_eq!(process_ids.len(), NAMES.len());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn failed_respawn_keeps_other_executions_running() -> anyhow::Result<()> {
    let signals = SignalDir::new();
    let directory = std::env::temp_dir().join(format!("spider-failed-respawn-{}", JobId::random()));
    std::fs::create_dir(&directory)?;
    let executor = directory.join("executor");
    std::os::unix::fs::symlink(task_executor_bin(), &executor)?;
    let (log_handle, _log_join) =
        executor_log_collection::spawn(tokio::io::sink(), ShutdownHandle::new());
    let pool = ProcessPool::new(pool_config(2, executor), log_handle)?;
    std::fs::remove_dir_all(directory)?;

    let running = pool.execute(
        make_request(
            "signal_and_wait",
            signals.task_inputs("started", &["release"]),
        ),
        NORMAL_TIMEOUT,
    );
    let failing = async {
        assert!(signals.wait_for("started", NORMAL_TIMEOUT).await);
        let crashed = pool
            .execute(make_request("always_panic", vec![]), NORMAL_TIMEOUT)
            .await;
        let rejected = pool
            .execute(make_request("always_fail", vec![]), NORMAL_TIMEOUT)
            .await;
        signals.raise("release");
        (crashed, rejected)
    };
    let (outcome, (crashed, rejected)) = tokio::join!(running, failing);
    assert!(
        matches!(crashed, Err(InternalError::ExecutorCreationFailure(_))),
        "got {crashed:?}"
    );
    assert!(
        matches!(rejected, Err(InternalError::NotRunning)),
        "got {rejected:?}"
    );
    assert!(
        matches!(outcome, Ok(Outcome::Success { .. })),
        "got {outcome:?}"
    );
    Ok(())
}

/// # Returns
///
/// The map of the task `add_generated_map`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`AggregatorMap::add`]'s errors.
fn generated_map(num_keys: i64, key_size: usize, value: i64) -> anyhow::Result<AggregatorMap> {
    let mut map = AggregatorMap::new();
    for index in 0..num_keys {
        map.add(format!("{index:0key_size$}").as_bytes(), value)?;
    }
    Ok(map)
}

/// Decodes a frame of maps without the types that built it.
///
/// # Returns
///
/// The pairs of each map, by the raw ID of its aggregator.
///
/// # Panics
///
/// Panics if the frame is malformed.
fn decode_frame(mut frame: &[u8]) -> BTreeMap<u16, BTreeMap<Vec<u8>, i64>> {
    fn take<'frame>(frame: &mut &'frame [u8], len: usize) -> &'frame [u8] {
        let (taken, rest) = frame.split_at(len);
        *frame = rest;
        taken
    }
    let take_u16 = |frame: &mut &[u8]| {
        u16::from_le_bytes(take(frame, 2).try_into().expect("two bytes should fit"))
    };

    let num_maps = take_u16(&mut frame);
    let mut maps = BTreeMap::new();
    for _ in 0..num_maps {
        let id = take_u16(&mut frame);
        let num_pairs = u32::from_le_bytes(
            take(&mut frame, 4)
                .try_into()
                .expect("four bytes should fit"),
        );
        let mut pairs = BTreeMap::new();
        for _ in 0..num_pairs {
            let key_len = take_u16(&mut frame);
            let value = i64::from_le_bytes(
                take(&mut frame, 8)
                    .try_into()
                    .expect("eight bytes should fit"),
            );
            let key = take(&mut frame, key_len.into()).to_vec();
            assert_eq!(pairs.insert(key, value), None);
        }
        assert_eq!(maps.insert(id, pairs), None);
    }
    assert!(frame.is_empty());
    maps
}

/// Each instance that adds maps is followed by one that adds none.
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn only_a_successful_task_adds_maps() -> anyhow::Result<()> {
    let id = AggregatorId::new;
    let maps = [
        (id(4), vec![("dropped", 9)]),
        (
            id(0),
            vec![("a", 1), ("b", 2), ("a", 10), ("zero", 3), ("zero", -3)],
        ),
        (id(4), vec![("", -7), ("\0", i64::MAX - 7)]),
        (id(2), vec![]),
    ];
    let make_mapping_request = |maps: &[(AggregatorId, Vec<(&str, i64)>)], ending: &str| {
        let mut inputs = single_input(&maps);
        inputs.extend(single_input(&ending));
        let mut request = make_request("add_maps", inputs);
        request.ctx.num_aggregators = 5;
        request
    };
    let expected: BTreeMap<u16, BTreeMap<Vec<u8>, i64>> = [
        (0, vec![("a", 11), ("b", 2), ("zero", 0)]),
        (2, vec![]),
        (4, vec![("", -7), ("\0", i64::MAX - 7)]),
    ]
    .into_iter()
    .map(|(id, pairs)| {
        let pairs = pairs
            .into_iter()
            .map(|(key, value): (&str, i64)| (key.as_bytes().to_vec(), value))
            .collect();
        (id, pairs)
    })
    .collect();

    let pool = build_pool();
    for ending in ["failure", "panic", "hang", "success"] {
        let hard_timeout = if ending == "hang" {
            SHORT_TIMEOUT
        } else {
            NORMAL_TIMEOUT
        };
        let outcome = pool
            .execute(make_mapping_request(&maps, ending), hard_timeout)
            .await?;
        assert_eq!(outcome.has_aggregator_maps(), ending == "success");
        match (ending, outcome) {
            ("failure", Outcome::InTaskFailure { .. })
            | ("panic", Outcome::ExecutorCrash { .. })
            | ("hang", Outcome::Timeout { .. }) => {}
            (
                "success",
                Outcome::Success {
                    aggregator_updates,
                    aggregator_maps,
                    ..
                },
            ) => {
                assert_eq!(aggregator_updates, Vec::<u8>::new());
                assert_eq!(decode_frame(&aggregator_maps), expected);
            }
            (_, outcome) => panic!("unexpected outcome of {ending}: {outcome:?}"),
        }
        let outcome = pool
            .execute(make_mapping_request(&[], "success"), NORMAL_TIMEOUT)
            .await?;
        let Outcome::Success {
            aggregator_maps, ..
        } = outcome
        else {
            panic!("expected Success after {ending}, got {outcome:?}");
        };
        assert_eq!(aggregator_maps, Vec::<u8>::new());
    }

    for (invalid, message) in [
        ((id(5), vec![("a", 1)]), "aggregator 5 is unknown"),
        (
            (id(0), vec![("a", i64::MAX), ("b", 1)]),
            "the sum of the absolute values of a map reaches 2^63",
        ),
        (
            (id(0), vec![("a", i64::MAX), ("a", 1)]),
            "the sum of the absolute values of a map reaches 2^63",
        ),
    ] {
        let outcome = pool
            .execute(make_mapping_request(&[invalid], "success"), NORMAL_TIMEOUT)
            .await?;
        let Outcome::InTaskFailure { error, .. } = outcome else {
            panic!("expected a rejected map, got {outcome:?}");
        };
        let error: ExecutorError = rmp_serde::from_slice(&error)?;
        assert!(error.to_string().contains(message), "{error}");
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn maps_up_to_the_limit_survive_the_executor_protocol() -> anyhow::Result<()> {
    const KEY_SIZE: i64 = 40;
    const PAIR_SIZE: i64 = KEY_SIZE + 10;
    const MAX_NUM_KEYS: i64 = (10 * 1024 * 1024 - 8) / PAIR_SIZE;

    let pool = build_pool();
    for num_keys in [1000, MAX_NUM_KEYS, MAX_NUM_KEYS + 1] {
        let mut inputs = single_input(&AggregatorId::new(1));
        for input in [0, num_keys, KEY_SIZE, 3] {
            inputs.extend(single_input(&input));
        }
        let mut request = make_request("add_generated_map", inputs);
        request.ctx.num_aggregators = 2;
        let outcome = pool.execute(request, NORMAL_TIMEOUT).await?;
        if num_keys > MAX_NUM_KEYS {
            let Outcome::InTaskFailure { error, .. } = outcome else {
                panic!("expected a rejected map");
            };
            let error: ExecutorError = rmp_serde::from_slice(&error)?;
            assert!(
                error
                    .to_string()
                    .contains("exceeds the limit of 10485760 bytes"),
                "{error}"
            );
            continue;
        }
        let Outcome::Success {
            aggregator_maps, ..
        } = outcome
        else {
            panic!("expected Success for {num_keys} keys");
        };
        let map = generated_map(num_keys, usize::try_from(KEY_SIZE)?, 3)?;
        let mut expected = AggregatorMaps::default();
        expected.set(AggregatorId::new(1), map)?;
        assert_eq!(aggregator_maps.len(), expected.to_bytes().len());
        assert!(decode_frame(&aggregator_maps) == decode_frame(&expected.to_bytes()));
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires `integration-test-tasks` cdylib and `spider-task-executor` binary"]
async fn logs_of_every_executor_are_forwarded() -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    const NUM_EXECUTORS: usize = 3;
    const PIPE_CAPACITY: usize = 64;

    let directory = std::env::temp_dir().join(format!("spider-executor-logs-{}", JobId::random()));
    std::fs::create_dir(&directory)?;
    let script = directory.join("executor");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho \"started $$\" >&2\nexec '{}'\n",
            task_executor_bin().display()
        ),
    )?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))?;
    let (writer, reader) = tokio::io::duplex(PIPE_CAPACITY);
    let (log_handle, _log_join) = executor_log_collection::spawn(writer, ShutdownHandle::new());
    let mut lines = BufReader::new(reader).lines();
    let pool = ProcessPool::new(pool_config(NUM_EXECUTORS, script), log_handle)?;

    // The executors may also log through the same stream, depending on `RUST_LOG`.
    let mut next_started_line = async || {
        loop {
            let line = tokio::time::timeout(NORMAL_TIMEOUT, lines.next_line())
                .await
                .expect("the executor should log in time")
                .expect("log stream should be readable")
                .expect("log stream should stay open");
            if line.starts_with("started ") {
                return line;
            }
        }
    };
    let mut started = HashSet::new();
    for _ in 0..NUM_EXECUTORS {
        assert!(started.insert(next_started_line().await));
    }

    // The replacement's logs are forwarded like those of the initial executors.
    let (outcome, line) = tokio::join!(
        pool.execute(make_request("always_panic", vec![]), NORMAL_TIMEOUT),
        next_started_line()
    );
    assert!(started.insert(line));
    assert!(
        matches!(outcome, Ok(Outcome::ExecutorCrash { .. })),
        "got {outcome:?}"
    );
    drop(pool);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}
