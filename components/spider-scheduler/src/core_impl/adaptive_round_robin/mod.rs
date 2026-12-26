//! Adaptive round-robin scheduler.
//!
//! The core is an event-driven loop that keeps a number of assignments queued that follows the
//! number of connected executors. The order across resource groups and jobs is decided when an
//! assignment is dequeued.

mod core;
mod dispatch_queue;
pub(super) mod job_table;
mod levels;
mod stats;

#[cfg(test)]
mod tests;

use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dispatch_queue::DispatchQueue;
use serde::Deserialize;
use spider_core::session::SessionTracker;
use spider_core::types::id::SessionId;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use self::core::AdaptiveRoundRobin;
use crate::core::SchedulerCore;
use crate::core::TaskAssignmentIdIssuer;
use crate::dispatch_queue::SharedDispatchQueueHandle;
use crate::error::SchedulerError;
use crate::fleet::CoreSignal;
use crate::fleet::FleetTracker;
use crate::inbound_link::InboundLink;
use crate::inbound_link::InboundTransport;
use crate::storage_client::SchedulerStorageClient;
use crate::types::TaskAssignment;

/// The configuration of the adaptive round-robin scheduler core.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdaptiveRoundRobinConfig {
    /// The minimum number of assignments to keep queued per connected executor. Values below 1.0
    /// are raised to 1.0.
    pub dispatch_queue_floor_factor: f64,

    /// The number of jobs per resource group that take turns. More do if these have too few tasks
    /// to fill the dispatch queue.
    pub active_job_list_capacity: NonZeroUsize,

    /// The number of regular tasks the scheduler buffers before it stops requesting more.
    pub ready_task_capacity: NonZeroUsize,

    /// The longest time (in milliseconds) that a poll waits on the storage side for an entry.
    pub storage_poll_timeout_ms: NonZeroU64,

    /// The time (in seconds) for which the scheduler remembers that a job is finalizing or
    /// terminated.
    pub finalizing_job_expiration_timeout_sec: u64,

    /// How ready tasks are read from the storage service.
    pub inbound_transport: InboundTransport,

    /// The time (in milliseconds) between two lines of statistics in the log, or 0 for none.
    pub stats_interval_ms: u64,

    /// Switches that turn single mechanisms off for experiments.
    pub ablation: AblationConfig,
}

impl AdaptiveRoundRobinConfig {
    /// Creates a ready-to-run scheduler core from the configuration.
    ///
    /// # Type Parameters
    ///
    /// * `SchedulerStorageClientType` - The storage client used to poll the inbound queue.
    ///
    /// # Returns
    ///
    /// A newly created adaptive round-robin scheduler core, owning a freshly created dispatch
    /// queue.
    #[must_use]
    pub fn make_core<SchedulerStorageClientType: SchedulerStorageClient + 'static>(
        self,
    ) -> AdaptiveRoundRobinCore<SchedulerStorageClientType> {
        let session_tracker = SessionTracker::new(SessionId::default());
        let signal = CoreSignal::default();
        AdaptiveRoundRobinCore {
            config: self,
            dispatch_queue: DispatchQueue::new(session_tracker.clone(), signal.clone()),
            fleet_tracker: FleetTracker::new(signal),
            session_tracker,
            _marker: std::marker::PhantomData,
        }
    }
}

impl Default for AdaptiveRoundRobinConfig {
    fn default() -> Self {
        Self {
            dispatch_queue_floor_factor: 1.5,
            active_job_list_capacity: NonZeroUsize::new(256)
                .expect("default value must be positive"),
            ready_task_capacity: NonZeroUsize::new(1_048_576)
                .expect("default value must be positive"),
            storage_poll_timeout_ms: NonZeroU64::new(1000).expect("default value must be positive"),
            finalizing_job_expiration_timeout_sec: 300,
            inbound_transport: InboundTransport::default(),
            stats_interval_ms: 0,
            ablation: AblationConfig::default(),
        }
    }
}

/// Switches that each turn off one mechanism of the adaptive round-robin scheduler core.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
pub struct AblationConfig {
    /// Whether events wake the core. If not, the core runs once per `tick_interval_ms`.
    pub event_driven_refill: bool,

    /// The time (in milliseconds) between two runs of a core that is not woken by events.
    pub tick_interval_ms: NonZeroU64,

    /// The size of the dispatch queue, replacing the one derived from the number of executors.
    pub fixed_queue_capacity: Option<NonZeroUsize>,

    /// Whether the order of jobs is decided when an assignment is dequeued rather than when it is
    /// queued.
    pub reorderable_queue: bool,

    /// Whether assignments are set aside for executors pinned to a resource group.
    pub reserve_for_pinned: bool,

    /// Whether the terminations reported by the storage service are applied.
    pub propagate_termination: bool,

    /// Whether the dispatch queue is made deeper if it is emptied faster than the core refills it.
    pub adaptive_headroom: bool,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            event_driven_refill: true,
            tick_interval_ms: NonZeroU64::new(5).expect("default value must be positive"),
            fixed_queue_capacity: None,
            reorderable_queue: true,
            reserve_for_pinned: true,
            propagate_termination: true,
            adaptive_headroom: true,
        }
    }
}

/// The adaptive round-robin implementation of [`SchedulerCore`], created from
/// [`AdaptiveRoundRobinConfig::make_core`].
///
/// # Type Parameters
///
/// * `SchedulerStorageClientType` - The storage client used to poll the inbound queue.
pub struct AdaptiveRoundRobinCore<SchedulerStorageClientType: SchedulerStorageClient + 'static> {
    config: AdaptiveRoundRobinConfig,
    dispatch_queue: DispatchQueue,
    fleet_tracker: FleetTracker,
    session_tracker: SessionTracker,
    _marker: std::marker::PhantomData<SchedulerStorageClientType>,
}

#[async_trait]
impl<SchedulerStorageClientType: SchedulerStorageClient + 'static> SchedulerCore
    for AdaptiveRoundRobinCore<SchedulerStorageClientType>
{
    type StorageClient = SchedulerStorageClientType;

    fn get_dispatch_queue_handle(&self) -> SharedDispatchQueueHandle {
        Arc::new(self.dispatch_queue.clone())
    }

    fn get_fleet_tracker(&self) -> FleetTracker {
        self.fleet_tracker.clone()
    }

    async fn run(
        self: Box<Self>,
        storage_client: Self::StorageClient,
        reschedule_queue_reader: tokio::sync::mpsc::UnboundedReceiver<TaskAssignment>,
        id_issuer: TaskAssignmentIdIssuer,
        cancellation_token: CancellationToken,
    ) -> Result<(), SchedulerError> {
        let Self {
            config,
            dispatch_queue,
            fleet_tracker,
            session_tracker,
            ..
        } = *self;
        tracing::info!(
            config = ? config,
            init_session_id = session_tracker.current(),
            "Adaptive round-robin scheduler started."
        );

        let (inbound_sender, inbound_receiver) =
            tokio::sync::mpsc::channel(INBOUND_CHANNEL_CAPACITY);
        let transport = config.inbound_transport;
        let poll_timeout = Duration::from_millis(config.storage_poll_timeout_ms.get());
        let ready_task_capacity = config.ready_task_capacity.get();
        let core = AdaptiveRoundRobin::new(
            config,
            dispatch_queue,
            fleet_tracker,
            session_tracker,
            id_issuer,
        );
        let inbound_link = InboundLink {
            storage_client,
            transport,
            poll_timeout,
            ready_task_capacity,
            num_buffered: core.shared_num_buffered(),
            num_polls: core.shared_num_polls(),
            sender: inbound_sender,
        };

        // Dropping the set aborts the link, whichever way the core exits.
        let mut inbound_link_tasks = JoinSet::new();
        inbound_link_tasks.spawn(inbound_link.run());
        core.run(
            inbound_receiver,
            reschedule_queue_reader,
            cancellation_token,
            Some(FALLBACK_TICK),
        )
        .await
        .inspect_err(|error| {
            tracing::error!(
                error = % error,
                "Adaptive round-robin scheduler exits on error."
            );
        })
    }
}

/// The time after which an idle core runs even though nothing woke it.
const FALLBACK_TICK: Duration = Duration::from_millis(100);

/// The number of inbound updates that may wait for the core.
const INBOUND_CHANNEL_CAPACITY: usize = 2;
