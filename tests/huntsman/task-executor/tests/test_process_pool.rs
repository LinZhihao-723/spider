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

use std::num::NonZeroUsize;
use std::time::Duration;

use spider_core::task::AggregatorId;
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
use spider_execution_manager::process_pool::Outcome;
use spider_execution_manager::process_pool::ProcessPool;
use spider_execution_manager::process_pool::ProcessPoolConfig;
use spider_task_executor::ExecutorError;
use spider_tdl::TdlError;
use spider_utils::shutdown::ShutdownHandle;
use test_utils::PACKAGE_NAME;
use test_utils::decode_single_output;
use test_utils::single_input;
use test_utils::task_executor_bin;
use test_utils::tdl_package_dir;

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
    let config = ProcessPoolConfig {
        executor_binary_path: task_executor_bin(),
        package_dir: tdl_package_dir(),
        max_log_line_bytes: NonZeroUsize::new(MAX_LOG_LINE_BYTES).expect("non-zero line cap"),
        inherited_env: Vec::new(),
    };
    ProcessPool::new(config, log_handle).expect("construct pool")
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
    let pool = ProcessPool::new(
        ProcessPoolConfig {
            executor_binary_path: script,
            package_dir: tdl_package_dir(),
            max_log_line_bytes: NonZeroUsize::new(MAX_LOG_LINE_BYTES).expect("non-zero line cap"),
            inherited_env: Vec::new(),
        },
        log_handle,
    )?;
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
        [] as [spider_core::job::submission::CompressedJobSubmission; 0]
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
