mod task_graph_input;

use std::borrow::Cow;

use serde::Deserialize;
use serde::Serialize;
use spider_utils::wire::StreamDeserializer;
use spider_utils::wire::WireError;
use spider_utils::wire::WireFrameBuilder;
use spider_utils::wire::{self};
pub use task_graph_input::SharedInputId;
pub use task_graph_input::SharedInputPayload;
pub use task_graph_input::TaskGraphInput;
pub use task_graph_input::TaskGraphInputBuilder;
pub use task_graph_input::TaskGraphInputEntry;
pub use task_graph_input::TaskGraphInputError;

use crate::compression::decode_zstd_bytes;
use crate::compression::encode_zstd_bytes;
use crate::compression::{self};
use crate::task::AggregatorId;
use crate::task::AggregatorValue;
use crate::task::TdlContext;
use crate::task::TimeoutPolicy;
use crate::types::id::TaskInstanceId;

/// Represents an input of a task.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum TaskInput {
    ValuePayload(Vec<u8>),
}

/// Represents an output of a task.
pub type TaskOutput = Vec<u8>;

/// Serializes `results`, the outputs of each sibling of a continuation, into the payload of a task
/// input that is the stage result (see
/// [`DataTypeDescriptor::StageResult`](crate::task::DataTypeDescriptor::StageResult)).
///
/// # Returns
///
/// The payload, at most [`STAGE_RESULT_OVERHEAD`] bytes larger than the sum of the results' sizes
/// (see [`stage_result_size_of`]).
///
/// # Panics
///
/// Never: the results are in memory, so their size fits in `usize`.
#[must_use]
pub fn serialize_stage_result(results: &[Vec<TaskOutput>]) -> Vec<u8> {
    let size: u64 = results.iter().map(|outputs| stage_result_size_of(outputs)).sum();
    let mut payload = Vec::with_capacity(
        usize::try_from(STAGE_RESULT_OVERHEAD + size).expect("the results are in memory"),
    );
    append_array_header(&mut payload, results.len());
    for outputs in results {
        append_array_header(&mut payload, outputs.len());
        for output in outputs {
            payload.extend_from_slice(output);
        }
    }
    payload
}

/// # Returns
///
/// The most bytes that a job with the result `outputs` adds to a stage result.
#[must_use]
pub fn stage_result_size_of(outputs: &[TaskOutput]) -> u64 {
    STAGE_RESULT_OVERHEAD + outputs.iter().map(|output| output.len() as u64).sum::<u64>()
}

/// The most bytes of a `MessagePack` array's header.
pub const STAGE_RESULT_OVERHEAD: u64 = 5;

/// Appends the `MessagePack` header of an array of `len` elements to `payload`.
///
/// # Panics
///
/// Panics if `len` doesn't fit in a `MessagePack` array.
fn append_array_header(payload: &mut Vec<u8>, len: usize) {
    match u16::try_from(len) {
        Ok(len @ 0..16) => payload.push(0x90 | u8::try_from(len).expect("it is below 16")),
        Ok(len) => {
            payload.push(0xdc);
            payload.extend_from_slice(&len.to_be_bytes());
        }
        Err(_) => {
            payload.push(0xdd);
            let len = u32::try_from(len).expect("a `MessagePack` array has at most 2^32 elements");
            payload.extend_from_slice(&len.to_be_bytes());
        }
    }
}

/// Errors produced while (de)serializing or (un)packing [`SerializedTaskOutputs`].
#[derive(Debug, thiserror::Error)]
pub enum TaskOutputsError {
    /// A wire framing or unframing operation failed.
    #[error("wire framing failed: {0}")]
    Wire(#[from] WireError),

    /// A zstd compression or decompression operation failed.
    #[error("compression failed: {0}")]
    Compression(#[from] compression::Error),

    /// A raw buffer was empty and therefore carried no serialize-option byte.
    #[error("raw task outputs buffer is empty")]
    Empty,

    /// The leading serialize-option byte of a raw buffer did not map to a known option.
    #[error("unknown task outputs serialize option: {0}")]
    UnknownOption(u8),

    /// The bytes behind the task outputs were not a valid encoding of aggregator values.
    #[error("invalid aggregator values: {0}")]
    InvalidAggregatorValues(#[from] rmp_serde::decode::Error),
}

/// Selects how a [`Vec<TaskOutput>`] is encoded into a [`SerializedTaskOutputs`] payload.
///
/// The option is `u8`-convertible and is written as the first byte of the
/// [`SerializedTaskOutputs::to_raw`] buffer so the encoding can be recovered by
/// [`SerializedTaskOutputs::from_raw`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::FromRepr)]
#[repr(u8)]
pub enum TaskOutputsSerializeOption {
    /// Wire-format framing only.
    Wire = 0,

    /// Wire-format framing followed by whole-buffer zstd compression.
    ZstdWire = 1,
}

/// A serialized bundle of task outputs together with the encoding used to produce it.
///
/// The bundle for a job's commit task also carries the final values of the aggregators that the job
/// defines (see [`Self::serialize_with_aggregator_values`]).
///
/// Compression, if required, is performed in a single shot over the whole wire buffer; streaming
/// compression is not yet supported.
#[derive(Debug)]
pub struct SerializedTaskOutputs {
    option: TaskOutputsSerializeOption,
    payload: Vec<u8>,
}

impl SerializedTaskOutputs {
    /// Serializes `task_outputs` into the encoding selected by `option`.
    ///
    /// # Returns
    ///
    /// The serialized task outputs on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::serialize_parts`]'s errors.
    pub fn serialize(
        task_outputs: &[TaskOutput],
        option: TaskOutputsSerializeOption,
    ) -> Result<Self, TaskOutputsError> {
        Self::serialize_parts(task_outputs, &[], option)
    }

    /// Serializes `task_outputs` with a hardcoded size hint heuristic to determine whether to apply
    /// Zstd compression.
    ///
    /// The size hint is a hard coded value: if the total number of bytes of the given task output
    /// payload exceeds 1KiB, the task outputs will be serialized using
    /// [`TaskOutputsSerializeOption::ZstdWire`], otherwise [`TaskOutputsSerializeOption::Wire`].
    ///
    /// # Returns
    ///
    /// The serialized task outputs on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::serialize_with_aggregator_values`]'s errors.
    pub fn serialize_with_size_hint(task_outputs: &[TaskOutput]) -> Result<Self, TaskOutputsError> {
        Self::serialize_with_aggregator_values(task_outputs, &[])
    }

    /// Serializes `task_outputs` like [`Self::serialize_with_size_hint`], together with
    /// `aggregator_values`, which count toward the size hint.
    ///
    /// Without aggregator values, the result is the same as that of
    /// [`Self::serialize_with_size_hint`]. Deserializing the task outputs ignores the aggregator
    /// values. Use [`Self::deserialize_aggregator_values_from_raw`] to read them.
    ///
    /// # Returns
    ///
    /// The serialized task outputs with the aggregator values on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::serialize_parts`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the aggregator values fail to serialize, which writing to memory rules out.
    pub fn serialize_with_aggregator_values(
        task_outputs: &[TaskOutput],
        aggregator_values: &[(AggregatorId, AggregatorValue)],
    ) -> Result<Self, TaskOutputsError> {
        const COMPRESSION_THRESHOLD: usize = 1_024;
        let trailer = if aggregator_values.is_empty() {
            Vec::new()
        } else {
            rmp_serde::to_vec(aggregator_values).expect("aggregator values should serialize")
        };
        let total_size = task_outputs.iter().map(std::vec::Vec::len).sum::<usize>() + trailer.len();
        let option = if total_size > COMPRESSION_THRESHOLD {
            TaskOutputsSerializeOption::ZstdWire
        } else {
            TaskOutputsSerializeOption::Wire
        };
        Self::serialize_parts(task_outputs, &trailer, option)
    }

    /// Packs the bundle into a raw byte buffer for storage.
    ///
    /// The first byte is the [`TaskOutputsSerializeOption`] encoded as `u8`; the remaining bytes
    /// are the encoded payload.
    ///
    /// # Returns
    ///
    /// The raw byte buffer.
    #[must_use]
    pub fn to_raw(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(1 + self.payload.len());
        raw.push(self.option as u8);
        raw.extend_from_slice(&self.payload);
        raw
    }

    /// Unpacks a raw byte buffer produced by [`Self::to_raw`].
    ///
    /// # Returns
    ///
    /// The reconstructed bundle on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::split_raw`]'s errors.
    pub fn from_raw(raw_bytes: &[u8]) -> Result<Self, TaskOutputsError> {
        let (option, payload_bytes) = Self::split_raw(raw_bytes)?;
        Ok(Self {
            option,
            payload: payload_bytes.to_vec(),
        })
    }

    /// Deserializes the bundle back into individual task output payloads.
    ///
    /// # Returns
    ///
    /// A vector of output payloads on success, one per wire-format element.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`decode_zstd_bytes`]'s errors.
    /// * [`wire::unframe`]'s errors.
    pub fn deserialize(self) -> Result<Vec<TaskOutput>, TaskOutputsError> {
        let wire_bytes = match self.option {
            TaskOutputsSerializeOption::Wire => self.payload,
            TaskOutputsSerializeOption::ZstdWire => decode_zstd_bytes(&self.payload)?,
        };
        Ok(wire::unframe(&wire_bytes)?)
    }

    /// Unpacks a raw byte buffer produced by [`Self::to_raw`] and deserializes it back into
    /// individual task output payloads in one step.
    ///
    /// # Returns
    ///
    /// A vector of output payloads on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::split_raw`]'s errors.
    /// * [`decode_zstd_bytes`]'s errors.
    /// * [`wire::unframe`]'s errors.
    pub fn deserialize_from_raw(raw_bytes: &[u8]) -> Result<Vec<TaskOutput>, TaskOutputsError> {
        let (option, payload_bytes) = Self::split_raw(raw_bytes)?;
        let outputs = match option {
            // Unframe directly from the borrowed slice to avoid copying the payload.
            TaskOutputsSerializeOption::Wire => wire::unframe(payload_bytes)?,
            TaskOutputsSerializeOption::ZstdWire => {
                wire::unframe(&decode_zstd_bytes(payload_bytes)?)?
            }
        };
        Ok(outputs)
    }

    /// Unpacks a raw byte buffer produced by [`Self::to_raw`] and deserializes the aggregator
    /// values that the task outputs were serialized with.
    ///
    /// # Returns
    ///
    /// The aggregator values on success. They are empty if the task outputs were serialized without
    /// any.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::split_raw`]'s errors.
    /// * [`decode_zstd_bytes`]'s errors.
    /// * [`WireFrameBuilder::unframe_payload_slices`]'s errors.
    /// * [`rmp_serde::from_slice`]'s errors.
    pub fn deserialize_aggregator_values_from_raw(
        raw_bytes: &[u8],
    ) -> Result<Vec<(AggregatorId, AggregatorValue)>, TaskOutputsError> {
        let (option, payload_bytes) = Self::split_raw(raw_bytes)?;
        let wire_bytes = match option {
            TaskOutputsSerializeOption::Wire => Cow::Borrowed(payload_bytes),
            TaskOutputsSerializeOption::ZstdWire => Cow::Owned(decode_zstd_bytes(payload_bytes)?),
        };
        let (_, trailer) = WireFrameBuilder::unframe_payload_slices(&wire_bytes)?;
        if trailer.is_empty() {
            return Ok(Vec::new());
        }
        Ok(rmp_serde::from_slice(trailer)?)
    }

    /// Serializes `task_outputs` and `trailer`, the bytes to store behind them, into the encoding
    /// selected by `option`.
    ///
    /// # Returns
    ///
    /// The serialized task outputs with the trailer on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::append_payload`]'s errors.
    /// * [`encode_zstd_bytes`]'s errors.
    fn serialize_parts(
        task_outputs: &[TaskOutput],
        trailer: &[u8],
        option: TaskOutputsSerializeOption,
    ) -> Result<Self, TaskOutputsError> {
        let mut builder = WireFrameBuilder::new();
        for output in task_outputs {
            builder.append_payload(output)?;
        }
        let mut wire_bytes = builder.release();
        wire_bytes.extend_from_slice(trailer);

        let payload = match option {
            TaskOutputsSerializeOption::Wire => wire_bytes,
            TaskOutputsSerializeOption::ZstdWire => encode_zstd_bytes(&wire_bytes)?,
        };
        Ok(Self { option, payload })
    }

    /// Splits a raw byte buffer produced by [`Self::to_raw`] into its serialize option and a
    /// borrowed slice of the payload bytes that follow it.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The serialize option.
    /// * The slice of the payload bytes borrowed from the given `raw_bytes`.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`TaskOutputsError::Empty`] if `raw_bytes` is empty.
    /// * [`TaskOutputsError::UnknownOption`] if the leading option byte maps to no known option.
    fn split_raw(
        raw_bytes: &[u8],
    ) -> Result<(TaskOutputsSerializeOption, &[u8]), TaskOutputsError> {
        let (&option_byte, payload_bytes) =
            raw_bytes.split_first().ok_or(TaskOutputsError::Empty)?;
        let option = TaskOutputsSerializeOption::from_repr(option_byte)
            .ok_or(TaskOutputsError::UnknownOption(option_byte))?;
        Ok((option, payload_bytes))
    }
}

/// Streaming wire-format serializer for task inputs.
///
/// Appends [`TaskInput`] payloads one at a time into an internal buffer, writing each payload's
/// length prefix inline. The count header at the front of the buffer is patched by
/// [`Self::release`] once all inputs have been appended.
///
/// # Example (conceptual)
///
/// ```ignore
/// let mut inputs = TaskInputsSerializer::new();
/// inputs.append(TaskInput::ValuePayload(msgpack_bytes_0))?;
/// inputs.append(TaskInput::ValuePayload(msgpack_bytes_1))?;
/// let wire: Vec<u8> = inputs.release();
/// ```
pub struct TaskInputsSerializer {
    builder: WireFrameBuilder,
}

impl TaskInputsSerializer {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// Newly created serializer with an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            builder: WireFrameBuilder::new(),
        }
    }

    /// Appends a single task input to the wire buffer.
    ///
    /// The payload bytes inside the [`TaskInput::ValuePayload`] variant are written directly; no
    /// re-encoding takes place.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::append_payload`]'s errors.
    pub fn append(&mut self, input: TaskInput) -> Result<(), WireError> {
        let TaskInput::ValuePayload(bytes) = input;
        self.builder.append_payload(&bytes)
    }

    /// Serializes `value` into msgpack and appends it as a task input.
    ///
    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the value to serialize, which may be unsized.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::append_serialize`]'s errors.
    pub fn append_serialize<ValueType: Serialize + ?Sized>(
        &mut self,
        value: &ValueType,
    ) -> Result<(), WireError> {
        self.builder.append_serialize(value)
    }

    /// Finalizes the count header and returns the completed wire-format buffer.
    ///
    /// # Returns
    ///
    /// Completed wire-format buffer.
    #[must_use]
    pub fn release(self) -> Vec<u8> {
        self.builder.release()
    }

    /// Deserializes a wire-format byte stream directly into a struct of type `TargetType`.
    ///
    /// This is the deserialization counterpart to [`Self::append`] + [`Self::release`]. Each field
    /// of `TargetType` positionally consumes one wire-format payload, which is then deserialized
    /// from msgpack via a zero-copy borrowed slice into `data`.
    ///
    /// # Type Parameters
    ///
    /// * `'deserializer_lifetime` - The lifetime of the wire buffer `data`.
    /// * `TargetType` - The struct to produce. Must implement [`serde::Deserialize`].
    ///
    /// # Returns
    ///
    /// The deserialized struct on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`StreamDeserializer::new`]'s errors.
    /// * [`serde::Deserialize::deserialize`]'s errors.
    pub fn deserialize<
        'deserializer_lifetime,
        TargetType: serde::Deserialize<'deserializer_lifetime>,
    >(
        data: &'deserializer_lifetime [u8],
    ) -> Result<TargetType, WireError> {
        let mut deserializer = StreamDeserializer::new(data)?;
        TargetType::deserialize(&mut deserializer)
    }
}

impl Default for TaskInputsSerializer {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming wire-format serializer and deserializer for task outputs.
///
/// On the serialization side, pre-encoded msgpack payloads (one per tuple element) are appended via
/// [`Self::append`], and the final wire buffer is obtained from [`Self::release`].
///
/// On the deserialization side, [`Self::deserialize`] extracts each payload as an opaque `Vec<u8>`
/// without decoding the msgpack contents.
pub struct TaskOutputsSerializer {
    builder: WireFrameBuilder,
}

impl TaskOutputsSerializer {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// Newly created serializer with an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            builder: WireFrameBuilder::new(),
        }
    }

    /// Finalizes the count header and returns the completed wire-format buffer.
    ///
    /// # Returns
    ///
    /// Completed wire-format buffer.
    #[must_use]
    pub fn release(self) -> Vec<u8> {
        self.builder.release()
    }

    /// Serializes a tuple by decomposing it into individual elements, encoding each element as
    /// msgpack, and framing them in the wire format.
    ///
    /// # Type Parameters
    ///
    /// * `TupleType` - The tuple type to serialize. Must implement [`serde::Serialize`].
    ///
    /// # Returns
    ///
    /// The wire-format byte stream on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`wire::serialize_tuple`]'s errors.
    pub fn from_tuple<TupleType: serde::Serialize>(
        value: &TupleType,
    ) -> Result<Vec<u8>, WireError> {
        wire::serialize_tuple(value)
    }

    /// Deserializes a wire-format byte stream into a vector of [`TaskOutput`] values.
    ///
    /// Each payload is extracted as an opaque `Vec<u8>`. The msgpack contents are **not** decoded
    /// here since the storage layer only stores the raw bytes.
    ///
    /// # Returns
    ///
    /// A vector of output payloads on success, one per wire-format element.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`wire::unframe`]'s errors.
    pub fn deserialize(data: &[u8]) -> Result<Vec<TaskOutput>, WireError> {
        wire::unframe(data)
    }

    /// Serializes `value` into msgpack and appends the encoded bytes directly to the wire buffer.
    ///
    /// The msgpack encoding is written in-place: a placeholder length prefix is reserved, the value
    /// is serialized into the buffer, and the prefix is back-patched with the actual payload size.
    /// This avoids allocating an intermediate `Vec<u8>` per element.
    ///
    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the value to serialize, which may be unsized.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`WireFrameBuilder::append_serialize`]'s errors.
    #[cfg(test)]
    fn append<ValueType: serde::Serialize + ?Sized>(
        &mut self,
        value: &ValueType,
    ) -> Result<(), WireError> {
        self.builder.append_serialize(value)
    }
}

impl Default for TaskOutputsSerializer {
    fn default() -> Self {
        Self::new()
    }
}

/// The execution context for a task instance.
#[derive(Debug, Serialize, Deserialize)]
pub struct ExecutionContext {
    pub task_instance_id: TaskInstanceId,
    pub tdl_context: TdlContext,
    pub timeout_policy: TimeoutPolicy,

    /// What the task instance reads:
    ///
    /// * For a task of the task graph, its inputs, as serialized by [`TaskInputsSerializer`].
    /// * For a commit task, the job's outputs and the final values of the aggregators that the job
    ///   defines, as a raw [`SerializedTaskOutputs`].
    /// * For a cleanup task, nothing.
    pub serialized_task_io: Vec<u8>,

    /// The number of aggregators that a task of the task graph can use, and 0 for a commit or
    /// cleanup task.
    pub num_aggregators: u32,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde::Deserialize;

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    struct Job {
        name: String,
        priority: i32,
        payload: Vec<i8>,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Single {
        value: i64,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Empty {}

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Inner {
        x: i64,
        y: i64,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Outer {
        label: String,
        point: Inner,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Params {
        greeting: String,
        count: i64,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct A {
        map: HashMap<i8, Vec<u8>>,
        list: Vec<i8>,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct B {
        a: A,
        value: i16,
        list_map: HashMap<i8, Vec<i8>>,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct EmptyInner {}

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct C {
        a: A,
        empty: EmptyInner,
        b: i16,
    }

    /// msgpack-encodes a single value as a payload.
    ///
    /// # Type Parameters
    ///
    /// * `ValueType` - The type of the value to encode.
    fn encode<ValueType: serde::Serialize>(value: &ValueType) -> Vec<u8> {
        rmp_serde::to_vec(value).expect("msgpack encoding failed")
    }

    #[test]
    fn wire_frame_byte_layout() -> anyhow::Result<()> {
        const FIRST_PAYLOAD: u8 = 42;
        const SECOND_PAYLOAD: &str = "hi";

        let mut outputs = TaskOutputsSerializer::new();
        outputs.append(&FIRST_PAYLOAD)?;
        outputs.append(&SECOND_PAYLOAD)?;
        let wire = outputs.release();

        let encoded_first = encode(&FIRST_PAYLOAD);
        let encoded_second = encode(&SECOND_PAYLOAD);

        let mut expected = Vec::new();
        expected.extend_from_slice(&2u32.to_le_bytes());
        expected.extend_from_slice(&u32::try_from(encoded_first.len())?.to_le_bytes());
        expected.extend_from_slice(&encoded_first);
        expected.extend_from_slice(&u32::try_from(encoded_second.len())?.to_le_bytes());
        expected.extend_from_slice(&encoded_second);
        assert_eq!(wire, expected);
        Ok(())
    }

    #[test]
    fn task_inputs_streaming_round_trip() -> anyhow::Result<()> {
        let mut inputs = TaskInputsSerializer::new();
        inputs.append(TaskInput::ValuePayload(encode(&"hello".to_owned())))?;
        inputs.append(TaskInput::ValuePayload(encode(&42u32)))?;
        let wire = inputs.release();

        let params: Params = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(params.greeting, "hello");
        assert_eq!(params.count, 42);
        Ok(())
    }

    #[test]
    fn task_inputs_empty() -> anyhow::Result<()> {
        let wire = TaskInputsSerializer::new().release();
        assert_eq!(wire, 0u32.to_le_bytes());

        let value: Empty = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(value, Empty {});
        Ok(())
    }

    #[test]
    fn task_inputs_nested_struct() -> anyhow::Result<()> {
        const LABEL: &str = "origin";
        const POINT: Inner = Inner { x: -10, y: 42 };

        let mut inputs = TaskInputsSerializer::new();
        inputs.append(TaskInput::ValuePayload(encode(&LABEL.to_owned())))?;
        inputs.append(TaskInput::ValuePayload(encode(&POINT)))?;
        let wire = inputs.release();

        let outer: Outer = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(
            outer,
            Outer {
                label: LABEL.to_owned(),
                point: POINT,
            }
        );
        Ok(())
    }

    #[test]
    fn task_inputs_deserialize_length_mismatch() {
        let mut inputs = TaskInputsSerializer::new();
        inputs
            .append(TaskInput::ValuePayload(encode(&"only-one".to_owned())))
            .expect("append failed");
        let wire = inputs.release();

        let err =
            TaskInputsSerializer::deserialize::<Job>(&wire).expect_err("expected length mismatch");
        match err {
            WireError::LengthMismatch {
                type_name,
                expected,
                actual,
            } => {
                assert_eq!(type_name, "Job");
                assert_eq!(expected, 3);
                assert_eq!(actual, 1);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn task_inputs_deserialize_field_error() {
        let mut inputs = TaskInputsSerializer::new();
        inputs
            .append(TaskInput::ValuePayload(encode(&"name".to_owned())))
            .expect("append failed");
        // 0xC1 is a reserved/invalid msgpack byte.
        inputs
            .append(TaskInput::ValuePayload(vec![0xc1u8]))
            .expect("append failed");
        inputs
            .append(TaskInput::ValuePayload(encode(&vec![0u8])))
            .expect("append failed");
        let wire = inputs.release();

        let err = TaskInputsSerializer::deserialize::<Job>(&wire)
            .expect_err("expected field deserialization error");
        match err {
            WireError::FieldDeserialization {
                type_name,
                field,
                position,
                ..
            } => {
                assert_eq!(type_name, "Job");
                assert_eq!(field, "priority");
                assert_eq!(position, 1);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn task_inputs_deserialize_truncated_header() {
        let err =
            TaskInputsSerializer::deserialize::<Job>(&[0x01]).expect_err("expected invalid format");
        assert!(matches!(err, WireError::InvalidFormat(_)));
    }

    #[test]
    fn task_inputs_deserialize_truncated_field() {
        // Header declares 1 payload of 100 bytes but supplies only 2 bytes of data.
        let mut wire = Vec::new();
        wire.extend_from_slice(&1u32.to_le_bytes());
        wire.extend_from_slice(&100u32.to_le_bytes());
        wire.extend_from_slice(&[0u8, 1]);

        let err = TaskInputsSerializer::deserialize::<Single>(&wire)
            .expect_err("expected invalid format");
        assert!(matches!(err, WireError::InvalidFormat(_)));
    }

    #[test]
    fn task_outputs_streaming_round_trip() -> anyhow::Result<()> {
        const RESULT: &str = "result";
        const VALUE: i64 = 99;

        let mut outputs = TaskOutputsSerializer::new();
        outputs.append(&RESULT.to_owned())?;
        outputs.append(&VALUE)?;
        let wire = outputs.release();

        let decoded: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(decoded.len(), 2);
        // Each payload is the msgpack encoding of the original value.
        assert_eq!(decoded[0], encode(&RESULT.to_owned()));
        assert_eq!(decoded[1], encode(&VALUE));
        Ok(())
    }

    #[test]
    fn task_outputs_empty() -> anyhow::Result<()> {
        let wire = TaskOutputsSerializer::new().release();
        assert_eq!(wire, 0u32.to_le_bytes());

        let decoded: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(decoded, [] as [std::vec::Vec<u8>; 0]);
        Ok(())
    }

    #[test]
    fn task_outputs_deserialize_truncated() {
        let err = TaskOutputsSerializer::deserialize(&[0x01]).expect_err("expected invalid format");
        assert!(matches!(err, WireError::InvalidFormat(_)));
    }

    #[test]
    fn compound_type_round_trip() -> anyhow::Result<()> {
        let original = B {
            a: A {
                map: HashMap::from([(1i8, vec![0xabu8, 0xcd]), (-3i8, vec![])]),
                list: vec![10, 20, -1],
            },
            value: 1234,
            list_map: HashMap::from([(0i8, vec![1, 2, 3]), (5i8, vec![])]),
        };

        // Serialize each field of B as a separate TaskInput.
        let mut inputs = TaskInputsSerializer::new();
        inputs.append(TaskInput::ValuePayload(encode(&original.a)))?;
        inputs.append(TaskInput::ValuePayload(encode(&original.value)))?;
        inputs.append(TaskInput::ValuePayload(encode(&original.list_map)))?;
        let wire = inputs.release();

        let decoded: B = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(decoded, original);
        Ok(())
    }

    #[test]
    fn compound_type_with_empty_inner_round_trip() -> anyhow::Result<()> {
        let original = C {
            a: A {
                map: HashMap::from([(42i8, vec![0xffu8])]),
                list: vec![-128, 0, 127],
            },
            empty: EmptyInner {},
            b: -1,
        };

        let mut inputs = TaskInputsSerializer::new();
        inputs.append(TaskInput::ValuePayload(encode(&original.a)))?;
        inputs.append(TaskInput::ValuePayload(encode(&original.empty)))?;
        inputs.append(TaskInput::ValuePayload(encode(&original.b)))?;
        let wire = inputs.release();

        let decoded: C = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(decoded, original);
        Ok(())
    }

    #[test]
    fn compound_type_output_round_trip() -> anyhow::Result<()> {
        let original = B {
            a: A {
                map: HashMap::from([(0i8, vec![1u8, 2, 3])]),
                list: vec![],
            },
            value: 0,
            list_map: HashMap::new(),
        };

        // Simulate proc-macro: serialize each tuple element directly into TaskOutputs.
        let mut outputs = TaskOutputsSerializer::new();
        outputs.append(&original.a)?;
        outputs.append(&original.value)?;
        outputs.append(&original.list_map)?;
        let wire = outputs.release();

        // Storage-layer side: unframe into Vec<TaskOutput>.
        let payloads: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(payloads.len(), 3);

        // Verify each payload decodes to the expected value.
        let decoded_a: A = rmp_serde::from_slice(&payloads[0])?;
        let decoded_value: i16 = rmp_serde::from_slice(&payloads[1])?;
        let decoded_list_map: HashMap<i8, Vec<i8>> = rmp_serde::from_slice(&payloads[2])?;
        assert_eq!(decoded_a, original.a);
        assert_eq!(decoded_value, original.value);
        assert_eq!(decoded_list_map, original.list_map);
        Ok(())
    }

    #[test]
    fn empty_params_round_trip() -> anyhow::Result<()> {
        // A task with only TaskContext and no user-supplied inputs produces an empty wire frame.
        let wire = TaskInputsSerializer::new().release();
        let decoded: Empty = TaskInputsSerializer::deserialize(&wire)?;
        assert_eq!(decoded, Empty {});
        Ok(())
    }

    #[test]
    fn serialize_from_tuple_multi_element() -> anyhow::Result<()> {
        const FIRST: i32 = 7;
        const SECOND: &str = "hello";
        const THIRD: i64 = -42;

        let wire = TaskOutputsSerializer::from_tuple(&(FIRST, SECOND.to_owned(), THIRD))?;
        let payloads: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(payloads.len(), 3);
        let decoded_first: i32 = rmp_serde::from_slice(&payloads[0])?;
        let decoded_second: String = rmp_serde::from_slice(&payloads[1])?;
        let decoded_third: i64 = rmp_serde::from_slice(&payloads[2])?;
        assert_eq!(decoded_first, FIRST);
        assert_eq!(decoded_second, SECOND);
        assert_eq!(decoded_third, THIRD);
        Ok(())
    }

    #[test]
    fn serialize_from_tuple_single_element() -> anyhow::Result<()> {
        const ONLY: i32 = 99;

        let wire = TaskOutputsSerializer::from_tuple(&(ONLY,))?;
        let payloads: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(payloads.len(), 1);
        let decoded: i32 = rmp_serde::from_slice(&payloads[0])?;
        assert_eq!(decoded, ONLY);
        Ok(())
    }

    #[test]
    fn serialize_from_empty_tuple() -> anyhow::Result<()> {
        let wire = TaskOutputsSerializer::from_tuple(&())?;
        let payloads: Vec<TaskOutput> = TaskOutputsSerializer::deserialize(&wire)?;
        assert_eq!(payloads, [] as [std::vec::Vec<u8>; 0]);
        Ok(())
    }

    #[test]
    fn serialize_from_rejects_non_tuple() {
        let err = TaskOutputsSerializer::from_tuple(&42i32)
            .expect_err("expected non-tuple to be rejected");
        assert!(matches!(err, WireError::Custom(_)));
    }

    #[test]
    fn serialize_option_u8_round_trip() {
        for option in [
            TaskOutputsSerializeOption::Wire,
            TaskOutputsSerializeOption::ZstdWire,
        ] {
            assert_eq!(
                TaskOutputsSerializeOption::from_repr(option as u8),
                Some(option)
            );
        }
    }

    #[test]
    fn serialize_option_unknown_byte_rejected() {
        let err = SerializedTaskOutputs::from_raw(&[42u8])
            .expect_err("expected unknown option byte to be rejected");
        assert!(matches!(err, TaskOutputsError::UnknownOption(42)));
    }

    #[test]
    fn serialized_task_outputs_round_trip() -> anyhow::Result<()> {
        let datasets: [Vec<TaskOutput>; 3] = [
            Vec::new(),
            vec![vec![7u8; 4096], vec![0u8; 4096]],
            vec![encode(&"result"), encode(&99i64)],
        ];

        for option in [
            TaskOutputsSerializeOption::Wire,
            TaskOutputsSerializeOption::ZstdWire,
        ] {
            for outputs in &datasets {
                let raw = SerializedTaskOutputs::serialize(outputs, option)?.to_raw();
                assert_eq!(raw[0], option as u8);
                assert_eq!(
                    SerializedTaskOutputs::from_raw(&raw)?.deserialize()?,
                    *outputs
                );
                assert_eq!(SerializedTaskOutputs::deserialize_from_raw(&raw)?, *outputs);
            }
        }

        Ok(())
    }

    #[test]
    fn aggregator_values_are_read_back_without_changing_the_outputs() -> anyhow::Result<()> {
        let aggregator_values = [
            (AggregatorId::new(2), AggregatorValue::Null),
            (AggregatorId::new(3), AggregatorValue::Int64(-7)),
            (AggregatorId::new(4), AggregatorValue::Float64(0.5)),
            (AggregatorId::new(5), AggregatorValue::Overflow),
        ];

        // The second dataset is large enough to be compressed.
        for outputs in [vec![encode(&99i64)], vec![vec![7u8; 4096], Vec::new()]] {
            for aggregator_values in [aggregator_values.as_slice(), &[]] {
                let raw = SerializedTaskOutputs::serialize_with_aggregator_values(
                    &outputs,
                    aggregator_values,
                )?
                .to_raw();
                assert_eq!(
                    SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&raw)?,
                    aggregator_values
                );
                assert_eq!(SerializedTaskOutputs::deserialize_from_raw(&raw)?, outputs);
                assert_eq!(
                    SerializedTaskOutputs::from_raw(&raw)?.deserialize()?,
                    outputs
                );
            }
        }
        Ok(())
    }

    #[test]
    fn aggregator_values_count_toward_the_compression_threshold() -> anyhow::Result<()> {
        let aggregator_values: Vec<_> = (0..1024)
            .map(|raw_id| (AggregatorId::new(raw_id), AggregatorValue::Null))
            .collect();
        let serialized =
            SerializedTaskOutputs::serialize_with_aggregator_values(&[], &aggregator_values)?;
        assert_eq!(serialized.option, TaskOutputsSerializeOption::ZstdWire);
        Ok(())
    }

    #[test]
    fn malformed_aggregator_values_are_rejected() -> anyhow::Result<()> {
        // 0xC1 is a reserved/invalid msgpack byte.
        const INVALID_MSGPACK: u8 = 0xc1;

        let mut raw =
            SerializedTaskOutputs::serialize(&[], TaskOutputsSerializeOption::Wire)?.to_raw();
        raw.push(INVALID_MSGPACK);
        let result = SerializedTaskOutputs::deserialize_aggregator_values_from_raw(&raw);
        assert!(
            matches!(result, Err(TaskOutputsError::InvalidAggregatorValues(_))),
            "unexpected result {result:?}"
        );
        Ok(())
    }

    #[test]
    fn serialized_task_outputs_from_empty_raw_rejected() {
        let err =
            SerializedTaskOutputs::from_raw(&[]).expect_err("expected empty buffer to be rejected");
        assert!(matches!(err, TaskOutputsError::Empty));
    }

    #[test]
    fn a_stage_result_decodes_into_a_list_of_the_siblings_results() -> anyhow::Result<()> {
        #[derive(Debug, Deserialize, PartialEq)]
        struct Groups {
            num_rows: u64,
            files: Vec<String>,
        }

        for num_siblings in [0_u64, 1, 15, 16, 1_023, 65_536] {
            let results: Vec<Vec<TaskOutput>> = (0..num_siblings)
                .map(|number| vec![encode(&number), encode(&vec![format!("file-{number}")])])
                .collect();
            let payload = serialize_stage_result(&results);
            let size: u64 = results.iter().map(|outputs| stage_result_size_of(outputs)).sum();
            assert!(payload.len() as u64 <= STAGE_RESULT_OVERHEAD + size);
            let decoded: Vec<Groups> = rmp_serde::from_slice(&payload)?;
            let expected: Vec<Groups> = (0..num_siblings)
                .map(|number| Groups {
                    num_rows: number,
                    files: vec![format!("file-{number}")],
                })
                .collect();
            assert_eq!(decoded, expected);
        }
        let results = vec![(0..20).map(|number| encode(&number)).collect(), Vec::new()];
        let decoded: Vec<Vec<i64>> = rmp_serde::from_slice(&serialize_stage_result(&results))?;
        assert_eq!(decoded, [(0..20).collect(), Vec::new()]);
        Ok(())
    }
}
