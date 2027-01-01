use std::fmt::Display;
use std::sync::Arc;
use std::time::Duration;

use spider_core::job::JobState;
use spider_core::task::MapResult;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;

use crate::test_hooks::InjectedFault;

#[derive(thiserror::Error, Debug)]
pub enum DbError {
    #[error("resource group `{0:?}` does not exist")]
    ResourceGroupNotFound(ResourceGroupId),

    #[error("external resource group `{0}` does not exist")]
    ExternalResourceGroupNotFound(String),

    #[error("resource group `{0:?}` already exists")]
    ResourceGroupAlreadyExists(String),

    #[error("resource group `{0:?}` password is incorrect")]
    InvalidPassword(ResourceGroupId),

    #[error("job `{0:?}` does not exist")]
    JobNotFound(JobId),

    #[error("execution manager `{0:?}` is illegal")]
    IllegalExecutionManagerId(ExecutionManagerId),

    #[error("execution manager `{0:?}` is already dead")]
    ExecutionManagerAlreadyDead(ExecutionManagerId),

    #[error("job in state {current}, expect state {expected}")]
    UnexpectedJobState {
        current: JobState,
        expected: ExpectedStates,
    },

    #[error("storage session {current} is fenced off by the newer session {newer}")]
    Fenced {
        current: SessionId,
        newer: SessionId,
    },

    #[error("database corrupted: {0}")]
    CorruptedDbState(String),

    #[error("Task graph serialization failure: {0}")]
    TaskGraphSerializationFailure(#[source] Box<dyn std::error::Error + Send + Sync>),

    #[error("Task graph deserialization failure: {0}")]
    TaskGraphDeserializationFailure(#[source] Box<dyn std::error::Error + Send + Sync>),

    #[error("Value serialization failure: {0}")]
    ValueSerializationFailure(#[source] Box<dyn std::error::Error + Send + Sync>),

    #[error("Value deserialization failure: {0}")]
    ValueDeserializationFailure(#[source] Box<dyn std::error::Error + Send + Sync>),

    #[error("a child insertion's payload was rejected by the database: {0}")]
    PayloadRejected(#[source] sqlx::error::Error),

    #[error(
        "job outputs and aggregator state of {size} serialized bytes exceed the limit of {limit} \
         bytes"
    )]
    OutputsTooLarge {
        job_id: JobId,
        size: u64,
        limit: u64,
    },

    #[error("child job payload of {size} bytes exceeds the limit of {limit} bytes")]
    ChildTooLarge {
        parent_id: JobId,
        size: u64,
        limit: u64,
    },

    #[error("job error message of {size} bytes exceeds the limit of {limit} bytes")]
    ErrorMessageTooLarge {
        job_id: JobId,
        size: u64,
        limit: u64,
    },

    #[error("the map of aggregator {position} of those that job `{job_id}` defines isn't final")]
    AggregatorMapNotFinal { job_id: JobId, position: u16 },

    #[error(
        "a sum in the map of aggregator {position} of those that job `{job_id}` defines doesn't \
         fit in 64 bits"
    )]
    AggregatorMapOverflow { job_id: JobId, position: u16 },

    #[error(
        "aggregator {position} of those that job `{job_id}` defines leaves behind {result:?}, \
         which can't answer the request: {reason}"
    )]
    AggregatorMapUnanswerable {
        job_id: JobId,
        position: u16,
        result: MapResult,
        reason: &'static str,
    },

    #[error("{num_child_ids} child job IDs were given for {num_children} child insertions")]
    ChildIdCountMismatch {
        num_child_ids: usize,
        num_children: usize,
    },

    #[error("job ID range reservation failed: {0}")]
    JobIdReservationFailed(#[source] JobIdReservationError),

    #[error(transparent)]
    Sql(#[from] sqlx::error::Error),
}

impl DbError {
    pub fn task_graph_ser<SerializationError: serde::ser::Error + Send + Sync + 'static>(
        e: SerializationError,
    ) -> Self {
        Self::TaskGraphSerializationFailure(Box::new(e))
    }

    pub fn task_graph_de<DeserializationError: std::error::Error + Send + Sync + 'static>(
        e: DeserializationError,
    ) -> Self {
        Self::TaskGraphDeserializationFailure(Box::new(e))
    }

    pub fn value_ser<SerializationError: serde::ser::Error + Send + Sync + 'static>(
        e: SerializationError,
    ) -> Self {
        Self::ValueSerializationFailure(Box::new(e))
    }

    pub fn value_de<DeserializationError: serde::de::Error + Send + Sync + 'static>(
        e: DeserializationError,
    ) -> Self {
        Self::ValueDeserializationFailure(Box::new(e))
    }
}

impl From<JobIdReservationError> for DbError {
    /// Converts `error`, the failure of a job ID range reservation that an allocation waited for,
    /// into the error that the allocation returns: a fenced or corrupted database as itself, so
    /// that it stays fatal, and any other failure as [`DbError::JobIdReservationFailed`].
    fn from(error: JobIdReservationError) -> Self {
        if let JobIdReservationError::Db(db_error) = &error {
            match &**db_error {
                Self::Fenced { current, newer } => {
                    return Self::Fenced {
                        current: *current,
                        newer: *newer,
                    };
                }
                Self::CorruptedDbState(message) => {
                    return Self::CorruptedDbState(message.clone());
                }
                _ => {}
            }
        }
        Self::JobIdReservationFailed(error)
    }
}

/// The failure of a job ID range reservation that every job ID allocation waiting for the
/// reservation shares.
#[derive(thiserror::Error, Debug, Clone)]
pub enum JobIdReservationError {
    #[error(transparent)]
    Db(Arc<DbError>),

    #[error("the reservation timed out after {0:?}")]
    TimedOut(Duration),

    #[error("the reservation ended without a result")]
    Abandoned,

    #[error("a test hook injected {0:?} before the reservation")]
    InjectedFault(InjectedFault),
}

impl JobIdReservationError {
    /// # Returns
    ///
    /// Whether the reservation found its storage session fenced off or the database corrupted.
    #[must_use]
    pub(crate) fn is_fatal(&self) -> bool {
        matches!(
            self,
            Self::Db(error)
                if matches!(**error, DbError::Fenced { .. } | DbError::CorruptedDbState(_))
        )
    }
}

#[derive(Debug)]
pub struct ExpectedStates(pub Vec<JobState>);

impl Display for ExpectedStates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let states = self
            .0
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "{states}")
    }
}
