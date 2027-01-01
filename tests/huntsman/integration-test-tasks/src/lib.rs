//! Test TDL package used by the `task-executor` integration tests.
//!
//! Exposes tasks that exercise distinct executor code paths:
//!
//! * [`task_decl::fibonacci`] — basic compute + correctness.
//! * [`task_decl::generate_payload`] — produces a requested number of bytes.
//! * [`task_decl::always_fail`] — in-task error reporting.
//! * [`task_decl::always_panic`] — process-level crash handling.
//! * [`task_decl::create_children`] — successful child-submission transport.
//! * [`task_decl::create_children_then_fail`] — child-submission discard after failure.
//! * [`task_decl::create_children_then_panic`] — child-submission discard after panic.
//! * [`task_decl::sleep_and_echo`] — fixed-cost task: sleeps for a known [`INSTRUMENT_SLEEP_US`]
//!   duration then echoes its `Vec<String>` payload back. Used by the overhead bench so the
//!   non-sleep portion of the executor's reported FFI time isolates the in-executor input/output
//!   serde cost, while the parent-side delta isolates IPC framing cost.
//! * [`task_decl::signal_and_wait`] — blocks on files, so a test controls when tasks run and
//!   overlap.
//! * [`task_decl::assert_outputs_sum_zero`] — commit task: reads the job's task-graph outputs from
//!   its [`TaskContext`](spider_tdl::TaskContext) and asserts the `i64` outputs sum to zero.
//! * [`task_decl::echo_nullable`] — nullable inputs and outputs, as for positions connected to
//!   aggregators.
//! * [`task_decl::report_largest_values`] — ranges of sorted values, as for an aggregator of the
//!   Nth largest value.
//! * [`task_decl::count_aggregators`] — returns the number of aggregators that its
//!   [`TaskContext`](spider_tdl::TaskContext) carries.
//! * [`task_decl::echo_aggregator_values`] — commit task: returns the aggregator values that its
//!   [`TaskContext`](spider_tdl::TaskContext) carries.
//! * [`task_decl::update_aggregators`] — run-time aggregator updates, for each way a task can end.
//! * [`task_decl::update_aggregators_on_retry`] — updates of an instance that panics, then of one
//!   that succeeds.
//! * [`task_decl::update_aggregators_along_a_chain`] — updates by a map that the task passes on to
//!   the child that it submits.
//! * [`task_decl::add_maps`] — maps for aggregators, for each way a task can end.
//! * [`task_decl::add_maps_and_updates`] — maps and updates together, for an instance that panics
//!   or not.
//! * [`task_decl::add_generated_map`] — a map of a given size for an aggregator.
//! * [`task_decl::assert_initialized`] — confirms the package's init hook ran on load.
//!
//! The package also registers an init hook ([`task_decl::package_init`]) that runs once when the
//! package is loaded.

/// The constant sleep duration used by [`task_decl::sleep_and_echo`].
///
/// Exposed at crate scope so the overhead bench (linked dynamically, so it can't read the value
/// through the cdylib) can reference the same number to keep them in sync if changed.
pub const INSTRUMENT_SLEEP_US: u64 = 50;

mod task_decl {
    use std::cmp::Reverse;
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::thread::sleep;
    use std::time::Duration;

    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorMap;
    use spider_core::task::AggregatorUpdateValue;
    use spider_core::task::AggregatorValue;
    use spider_core::task::DataTypeDescriptor;
    use spider_core::task::TaskDescriptor;
    use spider_core::task::TaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::task::ValueTypeDescriptor;
    use spider_core::types::io::TaskGraphInput;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_tdl::TaskContext;
    use spider_tdl::TdlError;
    use spider_tdl::r#std::List;
    use spider_tdl::r#std::RankedRange;
    use spider_tdl::r#std::double;
    use spider_tdl::r#std::int64;
    use spider_tdl::task;

    use crate::INSTRUMENT_SLEEP_US;

    #[derive(serde::Deserialize)]
    pub struct EmptyParams {}

    /// A task that returns malformed bytes from its return serializer.
    pub struct MalformedSuccess;

    impl spider_tdl::Task for MalformedSuccess {
        type Params = EmptyParams;
        type Return = ();

        const NAME: &'static str = "malformed_success";

        fn execute(_ctx: TaskContext, _params: Self::Params) -> Result<Self::Return, TdlError> {
            Ok(())
        }

        fn serialize_return(_result: &Self::Return) -> Result<Vec<u8>, TdlError> {
            Ok(Vec::new())
        }
    }

    /// Package init hook. Records that init ran, or fails when `SPIDER_TEST_TDL_INIT_SHOULD_FAIL`
    /// is set (used by the executor's init integration test).
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if `SPIDER_TEST_TDL_INIT_SHOULD_FAIL` is set in the
    ///   environment.
    pub fn package_init() -> Result<(), TdlError> {
        if std::env::var_os("SPIDER_TEST_TDL_INIT_SHOULD_FAIL").is_some() {
            return Err(TdlError::ExecutionError(
                "integration_test_tasks: init failure requested".to_owned(),
            ));
        }
        INITIALIZED.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Computes the `index`-th Fibonacci number with a deliberately naive recursive implementation
    /// so the call has measurable CPU cost for the overhead benchmark.
    #[task(name = "fibonacci")]
    pub fn fibonacci(_ctx: TaskContext, index: u64) -> Result<u64, TdlError> {
        Ok(fib(index))
    }

    /// Produces a string containing `size` copies of `x`.
    ///
    /// # Returns
    ///
    /// The generated string on success.
    #[task(name = "generate_payload")]
    pub fn generate_payload(_ctx: TaskContext, size: usize) -> Result<String, TdlError> {
        Ok("x".repeat(size))
    }

    /// Always returns a [`TdlError::ExecutionError`].
    #[task(name = "always_fail")]
    pub fn always_fail(_ctx: TaskContext) -> Result<u64, TdlError> {
        Err(TdlError::ExecutionError(
            "always_fail: intentional failure".to_owned(),
        ))
    }

    /// Always panics. The panic crosses the `extern "C"` FFI boundary, which aborts the executor
    /// process — the test asserts the parent observes that crash.
    #[task(name = "always_panic")]
    pub fn always_panic(_ctx: TaskContext) -> Result<u64, TdlError> {
        panic!("always_panic: intentional panic")
    }

    /// Queues Fibonacci child job submissions with sequential inputs.
    ///
    /// # Returns
    ///
    /// The number of submissions queued on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`submit_child`]'s errors.
    #[task(name = "create_children")]
    pub fn create_children(ctx: TaskContext, count: u64) -> Result<u64, TdlError> {
        for index in 0..count {
            submit_child(&ctx, index)?;
        }
        Ok(count)
    }

    /// Queues a child job submission and then returns an error.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] after queuing the submission.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`submit_child`]'s errors.
    #[task(name = "create_children_then_fail")]
    pub fn create_children_then_fail(ctx: TaskContext) -> Result<(), TdlError> {
        submit_child(&ctx, 1)?;
        Err(TdlError::ExecutionError(
            "intentional failure after child creation".to_owned(),
        ))
    }

    /// Queues a child job submission and then panics.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`submit_child`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics after queuing the submission.
    #[task(name = "create_children_then_panic")]
    pub fn create_children_then_panic(ctx: TaskContext) -> Result<(), TdlError> {
        submit_child(&ctx, 1)?;
        panic!("intentional panic after child creation")
    }

    /// Sleeps for a fixed [`INSTRUMENT_SLEEP_US`] microseconds, then echoes the input back.
    ///
    /// The fixed-cost body lets the overhead bench subtract the known sleep from the executor's
    /// reported FFI duration, isolating the in-executor input/output serde overhead.
    #[task(name = "sleep_and_echo")]
    pub fn sleep_and_echo(_ctx: TaskContext, items: Vec<String>) -> Result<Vec<String>, TdlError> {
        sleep(Duration::from_micros(INSTRUMENT_SLEEP_US));
        Ok(items)
    }

    /// Sleeps for `millis` milliseconds, then returns it.
    #[task(name = "sleep_for")]
    pub fn sleep_for(_ctx: TaskContext, millis: int64) -> Result<int64, TdlError> {
        sleep(Duration::from_millis(millis.unsigned_abs()));
        Ok(millis)
    }

    /// Creates the file `signal`, then blocks until every file in `awaited` exists.
    ///
    /// # Returns
    ///
    /// The ID of the executor process that ran the task on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`std::fs::write`]'s errors, as [`TdlError::ExecutionError`].
    #[task(name = "signal_and_wait")]
    pub fn signal_and_wait(
        _ctx: TaskContext,
        signal: String,
        awaited: Vec<String>,
    ) -> Result<u32, TdlError> {
        std::fs::write(signal, []).map_err(|e| TdlError::ExecutionError(e.to_string()))?;
        while !awaited.iter().all(|path| Path::new(path).exists()) {
            sleep(Duration::from_millis(1));
        }
        Ok(std::process::id())
    }

    /// Commit task that reads the job's task-graph outputs and asserts that the `i64` values they
    /// carry sum to zero.
    #[task(name = "assert_outputs_sum_zero")]
    pub fn assert_outputs_sum_zero(ctx: TaskContext) -> Result<(), TdlError> {
        let outputs = ctx.get_task_graph_outputs()?.ok_or_else(|| {
            TdlError::ExecutionError("assert_outputs_sum_zero must run as a commit task".to_owned())
        })?;
        if outputs.is_empty() {
            return Err(TdlError::ExecutionError(
                "assert_outputs_sum_zero: task-graph outputs empty".to_owned(),
            ));
        }
        let mut sum: i64 = 0;
        for output in &outputs {
            let value: i64 = rmp_serde::from_slice(output)
                .map_err(|e| TdlError::DeserializationError(e.to_string()))?;
            sum += value;
        }
        if sum != 0 {
            return Err(TdlError::ExecutionError(format!(
                "task-graph outputs do not sum to zero: got {sum}"
            )));
        }
        Ok(())
    }

    /// Returns both nullable inputs as nullable outputs.
    #[task(name = "echo_nullable")]
    pub fn echo_nullable(
        _ctx: TaskContext,
        integer: Option<int64>,
        floating_point: Option<double>,
    ) -> Result<(Option<int64>, Option<double>), TdlError> {
        Ok((integer, floating_point))
    }

    /// Returns ranges of `values` for an aggregator of the `n`th largest value, or NULL if none of
    /// them is above `cutoff`, the aggregator's current value.
    #[task(name = "report_largest_values")]
    pub fn report_largest_values(
        _ctx: TaskContext,
        values: List<int64>,
        n: int64,
        cutoff: Option<int64>,
    ) -> Result<Option<List<RankedRange<int64>>>, TdlError> {
        const MAX_NUM_RANGES: NonZeroUsize = NonZeroUsize::MIN.saturating_add(7);

        let mut largest_values: Vec<_> = values
            .into_iter()
            .filter(|value| cutoff.is_none_or(|cutoff| *value > cutoff))
            .collect();
        largest_values.sort_unstable_by_key(|value| Reverse(*value));
        largest_values.truncate(usize::try_from(n).unwrap_or(usize::MAX));
        Ok((!largest_values.is_empty())
            .then(|| RankedRange::split_sorted(&largest_values, MAX_NUM_RANGES)))
    }

    /// Returns the number of aggregators that the task can use.
    #[task(name = "count_aggregators")]
    pub fn count_aggregators(ctx: TaskContext) -> Result<int64, TdlError> {
        Ok(ctx.num_aggregators().into())
    }

    /// Commit task that returns the final values of the aggregators that the job defines.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if this isn't run as a commit task.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskContext::get_aggregator_values`]'s errors.
    #[task(name = "echo_aggregator_values")]
    pub fn echo_aggregator_values(
        ctx: TaskContext,
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, TdlError> {
        ctx.get_aggregator_values()?.ok_or_else(|| {
            TdlError::ExecutionError("echo_aggregator_values must run as a commit task".to_owned())
        })
    }

    /// Updates aggregators, then ends as `ending` states: "success", "failure", "panic" or "hang".
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskContext::set_aggregator_update`]'s errors.
    /// * [`end`]'s errors.
    #[task(name = "update_aggregators")]
    pub fn update_aggregators(
        ctx: TaskContext,
        updates: Vec<(AggregatorId, AggregatorUpdateValue)>,
        ending: String,
    ) -> Result<(), TdlError> {
        for (aggregator, value) in updates {
            ctx.set_aggregator_update(aggregator, value)?;
        }
        end(&ending)
    }

    /// Adds a map to an aggregator for each entry of `maps`, a list of keys and values. The values
    /// of equal keys of an entry are added. Then ends as `ending` states: "success", "failure",
    /// "panic" or "hang".
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`AggregatorMap::add`]'s errors, as [`TdlError::InvalidAggregatorMap`].
    /// * [`TaskContext::set_aggregator_map`]'s errors.
    /// * [`end`]'s errors.
    #[task(name = "add_maps")]
    pub fn add_maps(
        ctx: TaskContext,
        maps: Vec<(AggregatorId, Vec<(String, int64)>)>,
        ending: String,
    ) -> Result<(), TdlError> {
        for (aggregator, pairs) in maps {
            let mut map = AggregatorMap::new();
            for (key, value) in pairs {
                map.add(key.as_bytes(), value)?;
            }
            ctx.set_aggregator_map(aggregator, map)?;
        }
        end(&ending)
    }

    /// Adds maps like [`add_maps`] and updates aggregators, then panics if `marker` is the name of
    /// a file that doesn't exist yet, which it creates.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskContext::set_aggregator_update`]'s errors.
    /// * [`AggregatorMap::add`]'s errors, as [`TdlError::InvalidAggregatorMap`].
    /// * [`TaskContext::set_aggregator_map`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if `marker` isn't empty and doesn't exist.
    #[task(name = "add_maps_and_updates")]
    pub fn add_maps_and_updates(
        ctx: TaskContext,
        maps: Vec<(AggregatorId, Vec<(String, int64)>)>,
        updates: Vec<(AggregatorId, AggregatorUpdateValue)>,
        marker: String,
    ) -> Result<(), TdlError> {
        for (aggregator, value) in updates {
            ctx.set_aggregator_update(aggregator, value)?;
        }
        for (aggregator, pairs) in maps {
            let mut map = AggregatorMap::new();
            for (key, value) in pairs {
                map.add(key.as_bytes(), value)?;
            }
            ctx.set_aggregator_map(aggregator, map)?;
        }
        assert!(
            marker.is_empty() || std::fs::File::create_new(marker).is_err(),
            "intentional panic of the first instance"
        );
        Ok(())
    }

    /// Adds a map of `num_keys` keys of `key_size` bytes, each with `value`, to `aggregator`. The
    /// keys are the numbers from `first_key` on in decimal, with leading zeros.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if `key_size` is negative.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`AggregatorMap::add`]'s errors, as [`TdlError::InvalidAggregatorMap`].
    /// * [`TaskContext::set_aggregator_map`]'s errors.
    #[task(name = "add_generated_map")]
    pub fn add_generated_map(
        ctx: TaskContext,
        aggregator: AggregatorId,
        first_key: int64,
        num_keys: int64,
        key_size: int64,
        value: int64,
    ) -> Result<(), TdlError> {
        let key_size = usize::try_from(key_size)
            .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
        let mut map = AggregatorMap::new();
        for index in first_key..first_key + num_keys {
            map.add(format!("{index:0key_size$}").as_bytes(), value)?;
        }
        ctx.set_aggregator_map(aggregator, map)
    }

    /// Updates aggregators, then panics unless the file `marker` exists, which it creates.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskContext::set_aggregator_update`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if `marker` doesn't exist.
    #[task(name = "update_aggregators_on_retry")]
    pub fn update_aggregators_on_retry(
        ctx: TaskContext,
        updates: Vec<(AggregatorId, AggregatorUpdateValue)>,
        marker: String,
    ) -> Result<(), TdlError> {
        for (aggregator, value) in updates {
            ctx.set_aggregator_update(aggregator, value)?;
        }
        assert!(
            std::fs::File::create_new(marker).is_err(),
            "intentional panic of the first instance"
        );
        Ok(())
    }

    /// Updates the aggregators "sum", "min", "max" and "count" of `aggregators` with `value`, and
    /// submits a child that does the same with ten times the value, down to `depth` levels below.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if `aggregators` has another key.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskContext::set_aggregator_update`]'s errors.
    /// * [`submit_task`]'s errors.
    #[task(name = "update_aggregators_along_a_chain")]
    pub fn update_aggregators_along_a_chain(
        ctx: TaskContext,
        aggregators: BTreeMap<String, AggregatorId>,
        value: int64,
        depth: int64,
    ) -> Result<(), TdlError> {
        for (key, aggregator) in &aggregators {
            ctx.set_aggregator_update(*aggregator, AggregatorUpdateValue::Null)?;
            let update: AggregatorUpdateValue = match key.as_str() {
                "sum" => value.into(),
                "min" => (-value).into(),
                "max" => f64::from(i32::try_from(value).unwrap_or(i32::MAX)).into(),
                "count" => 1_i64.into(),
                _ => return Err(TdlError::ExecutionError(format!("unknown key {key}"))),
            };
            ctx.set_aggregator_update(*aggregator, update)?;
        }
        if depth == 0 {
            return Ok(());
        }
        let mut inputs = TaskGraphInputBuilder::new();
        inputs
            .append_task_input(&aggregators)
            .and_then(|()| inputs.append_task_input(&(value * 10)))
            .and_then(|()| inputs.append_task_input(&(depth - 1)))
            .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
        submit_task(
            &ctx,
            "update_aggregators_along_a_chain",
            vec![
                DataTypeDescriptor::Value(ValueTypeDescriptor::bytes()),
                DataTypeDescriptor::Value(ValueTypeDescriptor::int64()),
                DataTypeDescriptor::Value(ValueTypeDescriptor::int64()),
            ],
            Vec::new(),
            &inputs.build(),
        )
    }

    /// Adds `value` to `sum`. Unless `value` is 0, a continuation goes on with the value below it.
    ///
    /// # Returns
    ///
    /// The new sum on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraphInputBuilder::append_task_input`]'s errors, as [`TdlError::ExecutionError`].
    /// * [`single_task_graph`]'s errors.
    /// * [`TaskContext::create_continuation_submission`]'s errors.
    #[task(name = "add_up_along_continuations")]
    pub fn add_up_along_continuations(
        ctx: TaskContext,
        sum: int64,
        value: int64,
    ) -> Result<int64, TdlError> {
        let sum = sum + value;
        if value != 0 {
            let mut inputs = TaskGraphInputBuilder::new();
            inputs
                .append_task_input(&sum)
                .and_then(|()| inputs.append_task_input(&(value - 1)))
                .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
            let integer = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
            let graph = single_task_graph(
                "add_up_along_continuations",
                vec![integer.clone(); 2],
                vec![integer],
            )?;
            ctx.create_continuation_submission(&graph, &inputs.build())?;
        }
        Ok(sum)
    }

    /// Submits one [`square`] per number below `num_siblings`, and [`add_up_squares`] as the
    /// continuation that reads their results, as the first child.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraphInputBuilder::append_task_input`]'s errors, as [`TdlError::ExecutionError`].
    /// * [`single_task_graph`]'s errors.
    /// * [`TaskContext::create_continuation_submission`]'s errors.
    /// * [`TaskContext::create_child_job_submission`]'s errors.
    #[task(name = "add_up_squares_in_a_stage")]
    pub fn add_up_squares_in_a_stage(
        ctx: TaskContext,
        num_siblings: int64,
    ) -> Result<(), TdlError> {
        let integer = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
        let inputs_of = |value: int64| {
            let mut inputs = TaskGraphInputBuilder::new();
            inputs
                .append_task_input(&value)
                .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
            Ok::<_, TdlError>(inputs.build())
        };
        let continuation = single_task_graph(
            "add_up_squares",
            vec![integer.clone(), DataTypeDescriptor::StageResult],
            vec![integer.clone(); 2],
        )?;
        ctx.create_continuation_submission(&continuation, &inputs_of(num_siblings)?)?;
        for number in 0..num_siblings {
            let graph =
                single_task_graph("square", vec![integer.clone()], vec![integer.clone(); 2])?;
            ctx.create_child_job_submission(&graph, &inputs_of(number)?)?;
        }
        Ok(())
    }

    /// # Returns
    ///
    /// `number` and its square.
    #[task(name = "square")]
    pub fn square(_ctx: TaskContext, number: int64) -> Result<(int64, int64), TdlError> {
        Ok((number, number * number))
    }

    /// The result of a job of one [`square`].
    #[derive(serde::Deserialize)]
    pub struct Square {
        number: int64,
        square: int64,
    }

    /// # Returns
    ///
    /// The number of siblings and the sum of their squares on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if `stage` isn't the results of `num_siblings` siblings in
    ///   their order.
    #[task(name = "add_up_squares")]
    pub fn add_up_squares(
        _ctx: TaskContext,
        num_siblings: int64,
        stage: List<Square>,
    ) -> Result<(int64, int64), TdlError> {
        let is_in_order = (0..num_siblings).eq(stage.iter().map(|sibling| sibling.number));
        if !is_in_order {
            return Err(TdlError::ExecutionError(
                "the stage is out of order".to_owned(),
            ));
        }
        Ok((
            num_siblings,
            stage.iter().map(|sibling| sibling.square).sum(),
        ))
    }

    /// Succeeds only if the package's init hook set the [`INITIALIZED`] flag on load.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if the init hook did not run before this task was dispatched.
    #[task(name = "assert_initialized")]
    pub fn assert_initialized(_ctx: TaskContext) -> Result<(), TdlError> {
        if INITIALIZED.load(Ordering::SeqCst) {
            Ok(())
        } else {
            Err(TdlError::ExecutionError(
                "assert_initialized: package init hook did not run".to_owned(),
            ))
        }
    }

    /// Set by [`package_init`] so [`assert_initialized`] can confirm the init hook ran on load.
    static INITIALIZED: AtomicBool = AtomicBool::new(false);

    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError::ExecutionError`] if `ending` is "failure" or unknown.
    ///
    /// # Panics
    ///
    /// Panics if `ending` is "panic".
    fn end(ending: &str) -> Result<(), TdlError> {
        match ending {
            "success" => Ok(()),
            "sleep" => {
                sleep(Duration::from_millis(200));
                Ok(())
            }
            "panic" => panic!("intentional panic after aggregator updates"),
            "hang" => {
                sleep(Duration::from_secs(60));
                Ok(())
            }
            _ => Err(TdlError::ExecutionError(
                "intentional failure after aggregator updates".to_owned(),
            )),
        }
    }

    fn fib(index: u64) -> u64 {
        if index < 2 {
            index
        } else {
            fib(index - 1) + fib(index - 2)
        }
    }

    /// Submits a child graph that computes a Fibonacci number.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraphInputBuilder::append_task_input`]'s errors, as [`TdlError::ExecutionError`].
    /// * [`submit_task`]'s errors.
    fn submit_child(ctx: &TaskContext, index: u64) -> Result<(), TdlError> {
        let integer = DataTypeDescriptor::Value(ValueTypeDescriptor::int64());
        let mut inputs = TaskGraphInputBuilder::new();
        inputs
            .append_task_input(&index)
            .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
        submit_task(
            ctx,
            "fibonacci",
            vec![integer.clone()],
            vec![integer],
            &inputs.build(),
        )
    }

    /// Submits a child graph of the single task `task_func` of this package.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`single_task_graph`]'s errors.
    /// * [`TaskContext::create_child_job_submission`]'s errors.
    fn submit_task(
        ctx: &TaskContext,
        task_func: &str,
        inputs: Vec<DataTypeDescriptor>,
        outputs: Vec<DataTypeDescriptor>,
        graph_input: &TaskGraphInput,
    ) -> Result<(), TdlError> {
        let graph = single_task_graph(task_func, inputs, outputs)?;
        ctx.create_child_job_submission(&graph, graph_input)
    }

    /// # Returns
    ///
    /// A graph of the single task `task_func` of this package on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskGraph::insert_task`]'s errors, as [`TdlError::ExecutionError`].
    fn single_task_graph(
        task_func: &str,
        inputs: Vec<DataTypeDescriptor>,
        outputs: Vec<DataTypeDescriptor>,
    ) -> Result<TaskGraph, TdlError> {
        let mut graph = TaskGraph::default();
        graph
            .insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: "integration_test_tasks".to_owned(),
                    task_func: task_func.to_owned(),
                },
                execution_policy: None,
                inputs,
                outputs,
                input_sources: None,
                wait_for: Vec::new(),
            })
            .map_err(|error| TdlError::ExecutionError(error.to_string()))?;
        Ok(graph)
    }
}

spider_tdl::register_tdl_package! {
    package_name: "integration_test_tasks",
    init: task_decl::package_init,
    tasks: [
        task_decl::fibonacci,
        task_decl::generate_payload,
        task_decl::always_fail,
        task_decl::always_panic,
        task_decl::MalformedSuccess,
        task_decl::create_children,
        task_decl::create_children_then_fail,
        task_decl::create_children_then_panic,
        task_decl::sleep_and_echo,
        task_decl::sleep_for,
        task_decl::signal_and_wait,
        task_decl::assert_outputs_sum_zero,
        task_decl::echo_nullable,
        task_decl::report_largest_values,
        task_decl::count_aggregators,
        task_decl::echo_aggregator_values,
        task_decl::update_aggregators,
        task_decl::update_aggregators_on_retry,
        task_decl::update_aggregators_along_a_chain,
        task_decl::add_up_along_continuations,
        task_decl::add_up_squares_in_a_stage,
        task_decl::square,
        task_decl::add_up_squares,
        task_decl::add_maps,
        task_decl::add_maps_and_updates,
        task_decl::add_generated_map,
        task_decl::assert_initialized,
    ],
}
