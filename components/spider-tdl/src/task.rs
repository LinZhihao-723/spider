//! Task execution traits and runtime handler.
//!
//! This module defines the [`Task`] trait (implemented by the `#[task]` proc-macro for each
//! user-defined task function), the [`TaskHandler`] trait (the type-erased interface used by the
//! registration macro's dispatch table), and [`TaskHandlerImpl`] (the bridge between them).

use std::marker::PhantomData;

use spider_core::job::submission::ChildJobSubmission;
use spider_core::job::submission::CompressedJobSubmission;
use spider_core::task::TaskContext as CoreTaskContext;
use spider_core::types::io::TaskInputsSerializer;
use spider_core::types::io::TaskOutputsSerializer;
use spider_utils::wire::WireError;
use spider_utils::wire::WireFrameBuilder;

use crate::error::ExecutionSuccessDecodeError;
use crate::error::TdlError;
use crate::task_context::TaskContext;

/// The result of executing a task through the [`TaskHandler`] interface.
///
/// Both variants carry a byte buffer:
///
/// * [`ExecutionResult::Ok`] holds a wire-format [`ExecutionSuccessOutcome`].
/// * [`ExecutionResult::Err`] holds a msgpack-encoded [`TdlError`].
pub type ExecutionResult = std::result::Result<Vec<u8>, Vec<u8>>;

/// Wire-format task outputs, child job submissions in submission order, aggregator updates, and
/// aggregator maps.
///
/// The serialized form consists of two or three consecutive wire frames. The first contains the
/// task outputs. The second contains, for each child, a graph payload, an inputs payload and a
/// payload of one byte, which is 1 if the child is the job's continuation and 0 otherwise.
/// The third exists only if the task updated aggregators or added maps to them. It contains the
/// serialized [`AggregatorUpdates`](spider_core::task::AggregatorUpdates), which are empty if there
/// are none, and, only if there are any, the serialized
/// [`AggregatorMaps`](spider_core::task::AggregatorMaps).
#[derive(Debug)]
pub struct ExecutionSuccessOutcome {
    outputs: Vec<u8>,
    children: Vec<ChildJobSubmission>,

    /// Empty if there are none.
    serialized_aggregator_updates: Vec<u8>,

    /// Empty if there are none.
    serialized_aggregator_maps: Vec<u8>,
}

impl ExecutionSuccessOutcome {
    /// Decodes the frames. The aggregator updates and maps stay serialized and aren't checked.
    ///
    /// # Returns
    ///
    /// The task outputs, child submissions, aggregator updates, and aggregator maps on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ExecutionSuccessDecodeError`] if bytes follow the third frame, if the third frame
    ///   doesn't have one or two payloads, or if a child doesn't have its three payloads, with a
    ///   [`WireError::InvalidFormat`] as its cause.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::unframe_payload_slices`]'s errors, as [`ExecutionSuccessDecodeError`],
    ///   if a frame is malformed.
    pub fn from_wire(mut bytes: Vec<u8>) -> Result<Self, ExecutionSuccessDecodeError> {
        let to_decode_error = ExecutionSuccessDecodeError::new;
        let (_, remaining) =
            WireFrameBuilder::unframe_payload_slices(&bytes).map_err(to_decode_error)?;
        let outputs_len = bytes.len() - remaining.len();
        let (child_payloads, remaining) =
            WireFrameBuilder::unframe_payload_slices(remaining).map_err(to_decode_error)?;
        let (serialized_aggregator_updates, serialized_aggregator_maps) = if remaining.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let (payloads, remaining) =
                WireFrameBuilder::unframe_payload_slices(remaining).map_err(to_decode_error)?;
            let (updates, maps): (&[u8], &[u8]) = match payloads[..] {
                [updates] => (updates, &[]),
                [updates, maps] => (updates, maps),
                _ => {
                    return Err(to_decode_error(WireError::InvalidFormat(
                        "aggregator frame must have one or two payloads",
                    )));
                }
            };
            if !remaining.is_empty() {
                return Err(to_decode_error(WireError::InvalidFormat(
                    "bytes after aggregator frame",
                )));
            }
            (updates.to_vec(), maps.to_vec())
        };
        let (children, incomplete) = child_payloads.as_chunks::<3>();
        if !incomplete.is_empty() {
            return Err(to_decode_error(WireError::InvalidFormat(
                "child submission must have three payloads",
            )));
        }
        let children = children
            .iter()
            .map(|[graph, inputs, is_continuation]| {
                let is_continuation = match is_continuation {
                    [0] => false,
                    [1] => true,
                    _ => {
                        return Err(to_decode_error(WireError::InvalidFormat(
                            "child submission must say whether it is a continuation",
                        )));
                    }
                };
                Ok(ChildJobSubmission {
                    job: CompressedJobSubmission {
                        compressed_serialized_task_graph: graph.to_vec(),
                        compressed_serialized_job_inputs: inputs.to_vec(),
                    },
                    is_continuation,
                })
            })
            .collect::<Result<_, _>>()?;
        bytes.truncate(outputs_len);
        let outcome = Self {
            outputs: bytes,
            children,
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        };
        Ok(outcome)
    }

    #[must_use]
    pub fn outputs(&self) -> &[u8] {
        &self.outputs
    }

    #[must_use]
    pub fn children(&self) -> &[ChildJobSubmission] {
        &self.children
    }

    /// # Returns
    ///
    /// The serialized [`AggregatorUpdates`](spider_core::task::AggregatorUpdates), which are empty
    /// if there are none.
    #[must_use]
    pub fn serialized_aggregator_updates(&self) -> &[u8] {
        &self.serialized_aggregator_updates
    }

    /// # Returns
    ///
    /// The serialized [`AggregatorMaps`](spider_core::task::AggregatorMaps), which are empty if
    /// there are none.
    #[must_use]
    pub fn serialized_aggregator_maps(&self) -> &[u8] {
        &self.serialized_aggregator_maps
    }

    /// Consumes the outcome and returns its contents.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The wire-format task outputs.
    /// * The child job submissions in submission order.
    /// * The serialized [`AggregatorUpdates`](spider_core::task::AggregatorUpdates), which are
    ///   empty if there are none.
    /// * The serialized [`AggregatorMaps`](spider_core::task::AggregatorMaps), which are empty if
    ///   there are none.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<ChildJobSubmission>, Vec<u8>, Vec<u8>) {
        (
            self.outputs,
            self.children,
            self.serialized_aggregator_updates,
            self.serialized_aggregator_maps,
        )
    }

    /// Appends the child submissions frame and, if there are aggregator updates or maps, the
    /// aggregator frame to the outputs frame.
    ///
    /// # Returns
    ///
    /// The consecutive frames on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::append_payload`]'s errors.
    fn into_wire(self) -> Result<Vec<u8>, WireError> {
        let mut builder = WireFrameBuilder::with_prefix(self.outputs);
        for child in self.children {
            builder.append_payload(&child.job.compressed_serialized_task_graph)?;
            builder.append_payload(&child.job.compressed_serialized_job_inputs)?;
            builder.append_payload(&[u8::from(child.is_continuation)])?;
        }
        let has_maps = !self.serialized_aggregator_maps.is_empty();
        if has_maps || !self.serialized_aggregator_updates.is_empty() {
            builder = WireFrameBuilder::with_prefix(builder.release());
            builder.append_payload(&self.serialized_aggregator_updates)?;
        }
        if has_maps {
            builder.append_payload(&self.serialized_aggregator_maps)?;
        }
        Ok(builder.release())
    }
}

/// Trait implemented by the `#[task]` proc-macro for each user-defined task function.
///
/// It is intended to be implemented by the proc-macro's generated code. Manually implementing this
/// trait must follow the contract outlined in the docstrings.
///
/// The proc-macro generates a marker struct, a params struct, and an impl of this trait that wires
/// deserialized parameters into the user's function body.
pub trait Task {
    /// The deserialized parameter struct (generated by the proc-macro, excludes [`TaskContext`]).
    type Params: for<'deserializer_lifetime> serde::Deserialize<'deserializer_lifetime>;

    /// The return type of the task (must be a tuple, even for single values).
    ///
    /// NOTE: Unfortunately, the tuple trait is a nightly-only feature. Otherwise, we should enforce
    /// the type to implement [`std::marker::Tuple`]. For now, the type error can only be reported
    /// at runtime.
    type Return: serde::Serialize;

    /// The name of the task, used as the lookup key in the registration table.
    const NAME: &'static str;

    /// Executes the task with the given context and deserialized parameters.
    ///
    /// # Parameters
    ///
    /// * `ctx` - The runtime metadata passed to every task.
    /// * `params` - The deserialized task parameter struct.
    ///
    /// # Returns
    ///
    /// The task's return tuple on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError`] if the task fails.
    fn execute(ctx: TaskContext, params: Self::Params) -> Result<Self::Return, TdlError>;

    /// Serializes the return tuple into wire-format bytes.
    ///
    /// # Parameters
    ///
    /// * `result` - The task's return tuple.
    ///
    /// # Returns
    ///
    /// The wire-format byte stream on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`TaskOutputsSerializer::from_tuple`]'s errors, as [`TdlError::SerializationError`].
    fn serialize_return(result: &Self::Return) -> Result<Vec<u8>, TdlError> {
        TaskOutputsSerializer::from_tuple(result)
            .map_err(|e| TdlError::SerializationError(e.to_string()))
    }
}

/// Type-erased task execution interface.
///
/// Used by the registration macro's dispatch table to invoke tasks by name without knowing the
/// concrete [`Task`] type. Implementations must be thread-safe since the dispatch table is a
/// `static` object shared across threads.
pub trait TaskHandler: Send + Sync {
    /// Executes the task from raw serialized inputs.
    ///
    /// # Parameters
    ///
    /// * `raw_ctx` - Msgpack-encoded task metadata.
    /// * `raw_args` - Wire-format-encoded task inputs.
    ///
    /// # Returns
    ///
    /// The wire-format [`ExecutionSuccessOutcome`] on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TdlError`], msgpack-encoded, if decoding inputs or context, executing the task, or
    ///   serializing its result fails.
    fn execute_raw(&self, raw_ctx: &[u8], raw_args: &[u8]) -> ExecutionResult;

    /// # Returns
    ///
    /// The task's registered name ([`Task::NAME`]).
    fn name(&self) -> &'static str;
}

/// Bridges a concrete [`Task`] implementation to the type-erased [`TaskHandler`] interface.
///
/// Decodes task metadata and parameters, delegates to [`Task::execute`], and serializes the result.
///
/// # Type Parameters
///
/// * `TaskType` - The concrete [`Task`] implementation.
pub struct TaskHandlerImpl<TaskType: Task> {
    _marker: PhantomData<TaskType>,
}

impl<TaskType: Task> TaskHandlerImpl<TaskType> {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created handler for the given task type.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<TaskType: Task + Send + Sync> TaskHandler for TaskHandlerImpl<TaskType> {
    fn execute_raw(&self, raw_ctx: &[u8], raw_args: &[u8]) -> ExecutionResult {
        let raw: CoreTaskContext = rmp_serde::from_slice(raw_ctx).map_err(|e| {
            serialize_error(&TdlError::DeserializationError(format!(
                "failed to deserialize task metadata: {e}"
            )))
        })?;
        let params: TaskType::Params = TaskInputsSerializer::deserialize(raw_args)
            .map_err(|e| serialize_error(&TdlError::DeserializationError(e.to_string())))?;
        let (ctx, submission_receiver) = TaskContext::from_raw(raw);
        let result = TaskType::execute(ctx, params);
        let (children, aggregator_updates, aggregator_maps) = submission_receiver.take();
        let outputs = result
            .and_then(|result_tuple| TaskType::serialize_return(&result_tuple))
            .map_err(|e| serialize_error(&e))?;
        let outcome = ExecutionSuccessOutcome {
            outputs,
            children,
            serialized_aggregator_updates: if aggregator_updates.is_empty() {
                Vec::new()
            } else {
                aggregator_updates.to_bytes()
            },
            serialized_aggregator_maps: if aggregator_maps.is_empty() {
                Vec::new()
            } else {
                aggregator_maps.to_bytes()
            },
        };
        outcome
            .into_wire()
            .map_err(|e| serialize_error(&TdlError::SerializationError(e.to_string())))
    }

    fn name(&self) -> &'static str {
        TaskType::NAME
    }
}

impl<TaskType: Task> Default for TaskHandlerImpl<TaskType> {
    fn default() -> Self {
        Self::new()
    }
}

/// # Returns
///
/// The given `err` serialized as a msgpack byte stream.
///
/// # Panics
///
/// Panics if the serialization fails ([`rmp_serde::to_vec`]). The messagepack serialization should
/// always success.
fn serialize_error(err: &TdlError) -> Vec<u8> {
    rmp_serde::to_vec(err).expect("failed to serialize `TdlError` as msgpack")
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use serde::Deserialize;
    use serde::Serialize;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorMap;
    use spider_core::task::AggregatorMaps;
    use spider_core::task::AggregatorUpdateValue;
    use spider_core::task::AggregatorUpdates;
    use spider_core::task::TaskGraph;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::TaskId;
    use spider_core::types::io::TaskGraphInputBuilder;
    use spider_core::types::io::TaskInput;
    use spider_core::types::io::TaskInputsSerializer;
    use spider_core::types::io::TaskOutputsSerializer;

    use super::*;
    use crate::error::TdlError;
    use crate::r#std::int32;
    use crate::task_context::TaskContext;

    const INTENTIONAL_FAILURE: &str = "intentional failure";

    thread_local! {
        static RETAINED_CONTEXT: RefCell<Option<TaskContext>> = const { RefCell::new(None) };
    }

    #[derive(Deserialize)]
    struct AddParams {
        a: int32,
        b: int32,
    }

    struct Add;

    impl Add {
        fn make_inputs(a: int32, b: int32) -> anyhow::Result<Vec<u8>> {
            let mut inputs = TaskInputsSerializer::new();
            inputs.append(TaskInput::ValuePayload(rmp_serde::to_vec(&a)?))?;
            inputs.append(TaskInput::ValuePayload(rmp_serde::to_vec(&b)?))?;
            Ok(inputs.release())
        }
    }

    impl Task for Add {
        type Params = AddParams;
        type Return = (int32,);

        const NAME: &'static str = "test::add";

        fn execute(_ctx: TaskContext, params: Self::Params) -> Result<Self::Return, TdlError> {
            Ok((params.a + params.b,))
        }
    }

    /// A task with as many inputs as the graph gives it.
    struct Sum;

    impl Task for Sum {
        type Params = Vec<int32>;
        type Return = (int32,);

        const NAME: &'static str = "sum";

        fn execute(_ctx: TaskContext, numbers: Self::Params) -> Result<Self::Return, TdlError> {
            Ok((numbers.iter().sum(),))
        }
    }

    #[derive(Deserialize)]
    struct EmptyParams {}

    struct AlwaysFail;

    impl Task for AlwaysFail {
        type Params = EmptyParams;
        type Return = (int32,);

        const NAME: &'static str = "test::fail";

        fn execute(_ctx: TaskContext, _params: Self::Params) -> Result<Self::Return, TdlError> {
            Err(TdlError::ExecutionError(INTENTIONAL_FAILURE.to_owned()))
        }
    }

    #[derive(Serialize)]
    struct IllegalReturn {
        value: int32,
    }

    /// Illegal [`Task`] impl: `Return` is a struct rather than a tuple. Because the tuple
    /// constraint is runtime-checked (see the [`Task::Return`] docstring), such an impl compiles
    /// but fails inside [`TaskHandler::execute_raw`] at the serialization step.
    struct Illegal;

    impl Task for Illegal {
        type Params = EmptyParams;
        type Return = IllegalReturn;

        const NAME: &'static str = "test::illegal";

        fn execute(_ctx: TaskContext, _params: Self::Params) -> Result<Self::Return, TdlError> {
            Ok(IllegalReturn { value: 0 })
        }
    }

    #[derive(Serialize, Deserialize)]
    enum SubmitMode {
        Succeed,
        FailExecution,
        FailSerialization,
    }

    #[derive(Deserialize)]
    struct SubmitParams {
        mode: SubmitMode,
    }

    struct SubmitChild;

    impl Task for SubmitChild {
        type Params = SubmitParams;
        type Return = (SubmitMode,);

        const NAME: &'static str = "test::submit_child";

        fn execute(ctx: TaskContext, params: Self::Params) -> Result<Self::Return, TdlError> {
            ctx.create_child_job_submission(
                &TaskGraph::default(),
                &TaskGraphInputBuilder::new().build(),
            )?;
            ctx.set_aggregator_update(AggregatorId::new(1), 7)?;
            ctx.set_aggregator_map(AggregatorId::new(0), create_map())?;
            RETAINED_CONTEXT.with(|retained| *retained.borrow_mut() = Some(ctx));
            match params.mode {
                SubmitMode::Succeed | SubmitMode::FailSerialization => Ok((params.mode,)),
                SubmitMode::FailExecution => {
                    Err(TdlError::ExecutionError(INTENTIONAL_FAILURE.to_owned()))
                }
            }
        }

        fn serialize_return(result: &Self::Return) -> Result<Vec<u8>, TdlError> {
            RETAINED_CONTEXT.with(|retained| {
                let retained = retained.borrow();
                assert_submissions_closed(retained.as_ref().expect("task must retain its context"));
            });
            match result.0 {
                SubmitMode::Succeed | SubmitMode::FailExecution => {
                    TaskOutputsSerializer::from_tuple(result)
                        .map_err(|e| TdlError::SerializationError(e.to_string()))
                }
                SubmitMode::FailSerialization => {
                    Err(TdlError::SerializationError(INTENTIONAL_FAILURE.to_owned()))
                }
            }
        }
    }

    /// # Returns
    ///
    /// The map that [`SubmitChild`] adds.
    ///
    /// # Panics
    ///
    /// Never: the value fits.
    fn create_map() -> AggregatorMap {
        let mut map = AggregatorMap::new();
        map.add(b"key", 5).expect("the value should fit");
        map
    }

    fn assert_submissions_closed(ctx: &TaskContext) {
        assert!(matches!(
            ctx.create_child_job_submission(
                &TaskGraph::default(),
                &TaskGraphInputBuilder::new().build(),
            ),
            Err(TdlError::InvalidTaskContext(_))
        ));
        assert!(matches!(
            ctx.set_aggregator_update(AggregatorId::new(1), 8),
            Err(TdlError::InvalidTaskContext(_))
        ));
        assert!(matches!(
            ctx.set_aggregator_map(AggregatorId::new(0), AggregatorMap::new()),
            Err(TdlError::InvalidTaskContext(_))
        ));
    }

    fn make_encoded_ctx() -> Vec<u8> {
        let ctx = CoreTaskContext::new(
            JobId::random(),
            TaskId::Index(0),
            1,
            ResourceGroupId::random(),
            None,
        )
        .and_then(|ctx| ctx.with_num_aggregators(2))
        .expect("failed to build task metadata");
        rmp_serde::to_vec(&ctx).expect("failed to serialize task metadata")
    }

    /// Asserts the given result contains a deserialization error
    /// (`[TdlError::DeserializationError]`).
    fn assert_deserialization_failure(result: ExecutionResult) {
        match result {
            Ok(_) => panic!("expected error"),
            Err(bytes) => {
                let err: TdlError =
                    rmp_serde::from_slice(&bytes).expect("failed to deserialize error");
                assert!(matches!(err, TdlError::DeserializationError(_)));
            }
        }
    }

    #[test]
    fn handler_success() -> anyhow::Result<()> {
        const A: int32 = 10;
        const B: int32 = 32;

        let handler = TaskHandlerImpl::<Add>::new();
        assert_eq!(handler.name(), "test::add");

        let raw_ctx = make_encoded_ctx();
        let raw_args = Add::make_inputs(A, B)?;

        let result = handler.execute_raw(&raw_ctx, &raw_args);
        match result {
            Ok(bytes) => {
                let mut expected = TaskOutputsSerializer::from_tuple(&(A + B,))?;
                expected.extend_from_slice(&0_u32.to_le_bytes());
                assert_eq!(bytes, expected);

                let ExecutionSuccessOutcome {
                    outputs: serialized_outputs,
                    children,
                    serialized_aggregator_updates,
                    serialized_aggregator_maps,
                } = ExecutionSuccessOutcome::from_wire(bytes)?;
                assert_eq!(children, Vec::new());
                assert_eq!(serialized_aggregator_updates, [] as [u8; 0]);
                assert_eq!(serialized_aggregator_maps, [] as [u8; 0]);
                let outputs = TaskOutputsSerializer::deserialize(&serialized_outputs)?;
                assert_eq!(outputs.len(), 1);
                let sum: int32 = rmp_serde::from_slice(&outputs[0])?;
                assert_eq!(sum, A + B);
            }
            Err(bytes) => {
                let err: TdlError = rmp_serde::from_slice(&bytes)?;
                panic!("unexpected error: {err}");
            }
        }
        Ok(())
    }

    #[test]
    fn success_outcome_rejects_malformed_frames() -> anyhow::Result<()> {
        use std::error::Error;

        let outputs = TaskOutputsSerializer::new().release();
        let mut trailing_bytes = WireFrameBuilder::with_prefix(outputs.clone()).release();
        trailing_bytes.push(0);
        let mut builder = WireFrameBuilder::with_prefix(outputs.clone());
        builder.append_payload(b"graph")?;
        let without_updates = WireFrameBuilder::with_prefix(outputs.clone()).release();
        let empty_updates_frame = WireFrameBuilder::with_prefix(without_updates.clone()).release();
        let mut updates_builder = WireFrameBuilder::with_prefix(without_updates);
        updates_builder.append_payload(b"updates")?;
        let mut bytes_after_updates = updates_builder.release();
        assert_eq!(
            ExecutionSuccessOutcome::from_wire(bytes_after_updates.clone())?
                .serialized_aggregator_updates(),
            b"updates"
        );
        bytes_after_updates.push(0);
        let mut maps_builder = WireFrameBuilder::with_prefix(
            WireFrameBuilder::with_prefix(outputs.clone()).release(),
        );
        maps_builder.append_payload(b"")?;
        maps_builder.append_payload(b"maps")?;
        let only_maps = ExecutionSuccessOutcome::from_wire(maps_builder.release())?;
        assert_eq!(only_maps.serialized_aggregator_updates(), b"");
        assert_eq!(only_maps.serialized_aggregator_maps(), b"maps");
        let mut long_builder = WireFrameBuilder::with_prefix(
            WireFrameBuilder::with_prefix(outputs.clone()).release(),
        );
        for payload in [&b"updates"[..], b"maps", b""] {
            long_builder.append_payload(payload)?;
        }

        for (bytes, diagnostic) in [
            (outputs, "buffer too small for the payload count header"),
            (
                trailing_bytes,
                "buffer too small for the payload count header",
            ),
            (
                builder.release(),
                "child submission must have three payloads",
            ),
            (
                empty_updates_frame,
                "aggregator frame must have one or two payloads",
            ),
            (
                long_builder.release(),
                "aggregator frame must have one or two payloads",
            ),
            (bytes_after_updates, "bytes after aggregator frame"),
        ] {
            let error =
                ExecutionSuccessOutcome::from_wire(bytes).expect_err("a malformed frame must fail");
            let Some(WireError::InvalidFormat(reason)) =
                error.source().and_then(|source| source.downcast_ref())
            else {
                panic!("expected invalid wire format, got {error:?}");
            };
            assert_eq!(*reason, diagnostic);
        }
        Ok(())
    }

    #[test]
    fn handler_task_error() -> anyhow::Result<()> {
        let handler = TaskHandlerImpl::<AlwaysFail>::new();

        let raw_ctx = make_encoded_ctx();
        let raw_args = TaskInputsSerializer::new().release();

        let result = handler.execute_raw(&raw_ctx, &raw_args);
        match result {
            Ok(_) => panic!("expected error"),
            Err(bytes) => {
                let err: TdlError = rmp_serde::from_slice(&bytes)?;
                assert!(
                    matches!(err, TdlError::ExecutionError(ref msg) if msg == INTENTIONAL_FAILURE)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_task_can_take_any_number_of_inputs() -> anyhow::Result<()> {
        let handler = TaskHandlerImpl::<Sum>::new();
        for numbers in [vec![], vec![7], (1..=1000).collect::<Vec<int32>>()] {
            let mut inputs = TaskInputsSerializer::new();
            for number in &numbers {
                inputs.append(TaskInput::ValuePayload(rmp_serde::to_vec(number)?))?;
            }
            let Ok(bytes) = handler.execute_raw(&make_encoded_ctx(), &inputs.release()) else {
                panic!("the task failed with {} inputs", numbers.len());
            };
            assert_eq!(
                ExecutionSuccessOutcome::from_wire(bytes)?.outputs,
                TaskOutputsSerializer::from_tuple(&(numbers.iter().sum::<int32>(),))?
            );
        }

        let mut inputs = TaskInputsSerializer::new();
        inputs.append(TaskInput::ValuePayload(rmp_serde::to_vec("text")?))?;
        assert_deserialization_failure(
            handler.execute_raw(&make_encoded_ctx(), &inputs.release()),
        );
        Ok(())
    }

    #[test]
    fn handler_bad_ctx() -> anyhow::Result<()> {
        let handler = TaskHandlerImpl::<Add>::new();
        let raw_args = Add::make_inputs(1, 2)?;

        // 0xC1 is a reserved/invalid msgpack byte.
        let result = handler.execute_raw(&[0xc1], &raw_args);
        assert_deserialization_failure(result);
        Ok(())
    }

    #[test]
    fn handler_bad_inputs() {
        let handler = TaskHandlerImpl::<Add>::new();
        let raw_ctx = make_encoded_ctx();

        // Pass truncated wire data.
        let result = handler.execute_raw(&raw_ctx, &[0x01]);
        assert_deserialization_failure(result);
    }

    #[test]
    fn handler_illegal_non_tuple_return() -> anyhow::Result<()> {
        let handler = TaskHandlerImpl::<Illegal>::new();
        let raw_ctx = make_encoded_ctx();
        let raw_args = TaskInputsSerializer::new().release();

        let result = handler.execute_raw(&raw_ctx, &raw_args);
        match result {
            Ok(_) => panic!("expected serialization error for non-tuple return"),
            Err(bytes) => {
                let err: TdlError = rmp_serde::from_slice(&bytes)?;
                assert!(matches!(err, TdlError::SerializationError(_)));
            }
        }
        Ok(())
    }

    #[test]
    fn handler_closes_submissions_on_success_and_failure() -> anyhow::Result<()> {
        let handler = TaskHandlerImpl::<SubmitChild>::new();
        let raw_ctx = make_encoded_ctx();
        for mode in [
            SubmitMode::Succeed,
            SubmitMode::FailExecution,
            SubmitMode::FailSerialization,
        ] {
            let mut inputs = TaskInputsSerializer::new();
            inputs.append(TaskInput::ValuePayload(rmp_serde::to_vec(&mode)?))?;
            let result = handler.execute_raw(&raw_ctx, &inputs.release());
            match mode {
                SubmitMode::Succeed => {
                    let bytes = result.expect("child-producing task must succeed");
                    let ExecutionSuccessOutcome {
                        outputs: serialized_outputs,
                        children,
                        serialized_aggregator_updates,
                        serialized_aggregator_maps,
                    } = ExecutionSuccessOutcome::from_wire(bytes)?;
                    assert_eq!(children.len(), 1);
                    assert_eq!(
                        AggregatorUpdates::from_bytes(&serialized_aggregator_updates)?.as_slice(),
                        [(AggregatorId::new(1), AggregatorUpdateValue::Int64(7))]
                    );
                    let mut maps = AggregatorMaps::default();
                    maps.set(AggregatorId::new(0), create_map())?;
                    assert_eq!(serialized_aggregator_maps, maps.to_bytes());
                    assert_eq!(
                        TaskOutputsSerializer::deserialize(&serialized_outputs)?,
                        vec![rmp_serde::to_vec(&mode)?]
                    );
                }
                SubmitMode::FailExecution | SubmitMode::FailSerialization => {
                    let bytes = result.expect_err("task must fail");
                    let error: TdlError = rmp_serde::from_slice(&bytes)?;
                    let reason = match (mode, error) {
                        (SubmitMode::FailExecution, TdlError::ExecutionError(reason))
                        | (SubmitMode::FailSerialization, TdlError::SerializationError(reason)) => {
                            reason
                        }
                        (_, error) => panic!("unexpected task error: {error:?}"),
                    };
                    assert_eq!(reason, INTENTIONAL_FAILURE);
                }
            }
            let retained = RETAINED_CONTEXT
                .with(|ctx| ctx.borrow_mut().take())
                .expect("task must retain its context");
            assert_submissions_closed(&retained);
        }
        Ok(())
    }
    #[test]
    fn child_submissions_keep_their_payloads_and_whether_they_are_the_continuation()
    -> anyhow::Result<()> {
        let children: Vec<ChildJobSubmission> = [(1, false), (2, true)]
            .map(|(byte, is_continuation)| ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![byte],
                    compressed_serialized_job_inputs: vec![byte; 2],
                },
                is_continuation,
            })
            .to_vec();
        let bytes = ExecutionSuccessOutcome {
            outputs: TaskOutputsSerializer::from_tuple(&(1_i32,))?,
            children: children.clone(),
            serialized_aggregator_updates: Vec::new(),
            serialized_aggregator_maps: Vec::new(),
        }
        .into_wire()?;
        assert_eq!(
            ExecutionSuccessOutcome::from_wire(bytes)?.children(),
            children
        );
        Ok(())
    }

    #[test]
    fn malformed_child_submissions_are_rejected() -> anyhow::Result<()> {
        for payloads in [
            &[&[1_u8][..], &[2]][..],
            &[&[1], &[2], &[]],
            &[&[1], &[2], &[2]],
            &[&[1], &[2], &[0, 0]],
        ] {
            let mut builder =
                WireFrameBuilder::with_prefix(TaskOutputsSerializer::from_tuple(&(1_i32,))?);
            for payload in payloads {
                builder.append_payload(payload)?;
            }
            assert!(
                ExecutionSuccessOutcome::from_wire(builder.release()).is_err(),
                "{payloads:?} should be rejected"
            );
        }
        Ok(())
    }
}
