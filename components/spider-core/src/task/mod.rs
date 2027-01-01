mod aggregator;
pub mod aggregator_map;
mod aggregator_updates;
mod task_context;
mod task_graph;
mod type_descriptor;

pub use aggregator::AggregatorDescriptor;
pub use aggregator::AggregatorId;
pub use aggregator::AggregatorOperation;
pub use aggregator::AggregatorUpdateValue;
pub use aggregator::AggregatorValue;
pub use aggregator::AggregatorValueType;
pub use aggregator::MapResult;
pub use aggregator::PairOrder;
pub use aggregator_map::AggregatorMap;
pub use aggregator_map::AggregatorMapError;
pub use aggregator_map::AggregatorMapPage;
pub use aggregator_map::AggregatorMapQuery;
pub use aggregator_map::AggregatorMaps;
pub use aggregator_updates::AggregatorUpdates;
pub use aggregator_updates::AggregatorUpdatesError;
pub use task_context::TaskContext;
pub use task_graph::*;
use thiserror::Error;
pub use type_descriptor::*;

#[derive(Error, Debug)]
pub enum Error {
    #[error("`serde_json::Error`: {0}")]
    SerdeJsonError(#[from] serde_json::Error),

    #[error("`rmp_serde::encode::Error`: {0}")]
    RmpSerdeEncodeError(#[from] rmp_serde::encode::Error),

    #[error("`rmp_serde::decode::Error`: {0}")]
    RmpSerdeDecodeError(#[from] rmp_serde::decode::Error),

    #[error("`crate::compression::Error`: {0}")]
    CompressionError(#[from] crate::compression::Error),

    #[error("invalid struct name: {0}")]
    InvalidStructName(String),

    #[error("invalid task inputs: {0}")]
    InvalidTaskInputs(String),

    #[error("invalid task wait-for entry at position {position}: task {task_idx} doesn't exist")]
    InvalidTaskWaitFor {
        position: usize,
        task_idx: TaskIndex,
    },

    #[error("invalid task context: {0}")]
    InvalidTaskContext(String),

    #[error("invalid execution policy: {0}")]
    InvalidExecutionPolicy(String),

    #[error("invalid timeout policy: {0}")]
    InvalidTimeoutPolicy(String),

    #[error("invalid aggregator: {0}")]
    InvalidAggregator(String),

    #[error("invalid aggregator connection: {0}")]
    InvalidAggregatorConnection(String),

    #[error("the stage result must be the input after the task's values, and is no output")]
    InvalidStageResult,
}

/// Enum for all possible states of a task.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum TaskState {
    Pending,
    Ready,
    Running,
    Succeeded,
    Failed(String),
    Cancelled,
}

impl TaskState {
    /// # Returns
    ///
    /// Whether the state is a terminal state. Terminal states include:
    ///
    /// * [`TaskState::Succeeded`]
    /// * [`TaskState::Failed`]
    /// * [`TaskState::Cancelled`]
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed(..) | Self::Cancelled)
    }
}

/// Represents metadata associated with a task.
pub struct TaskMetadata {}
