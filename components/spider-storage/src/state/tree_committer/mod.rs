//! The committer of a job tree.
//!
//! Each tree has one committer, a coroutine that is the only writer of its jobs' states. It owns:
//!
//! * The tree's event receivers.
//! * The tree's structure.
//! * The control blocks of the tree's non-terminal jobs.
//!
//! The committer takes its received events in rounds of at most
//! [`MAX_EVENTS_PER_ROUND`](crate::limits::MAX_EVENTS_PER_ROUND) events, every cancel first, then
//! the terminal failures, then the other events, and runs each *round* in the following steps:
//!
//! 1. Plans the events against the tree's structure.
//! 2. Allocates the IDs of the children that the plan registers, then writes the plan, with those
//!    children, to the database in one transaction. With early publication, the children are cached
//!    as provisional and their ready tasks are published once the transaction is open, before the
//!    plan is written.
//! 3. Applies the plan to the cached jobs and the structure, adds the registered children to the
//!    tree and the job cache (with early publication, marks them committed), enqueues newly
//!    terminal jobs for cache GC, and announces the failed and cancelled ones to the inbound queue.
//! 4. Replies to the planned events. The events that the plan defers go back to the front of the
//!    pending queue for the next round.
//! 5. Publishes the ready work.
//!
//! The committer of a tree whose root a job submission creates first runs the root's *creation
//! round*, before it takes any event: it caches the root as provisional, publishes the root's ready
//! tasks with early publication, inserts the root and marks it committed, then replies to the
//! submission and, without early publication, publishes the root's ready tasks.
//!
//! The committer exits once its tree is quiescent or the service shuts down. Any other exit, from
//! an error or a panic, shuts the service down fatally.

mod planned_round;
mod round;
mod run;
#[cfg(test)]
mod test_utils;
#[cfg(test)]
mod tests;

pub(super) use run::RootCreation;
pub use run::spawn_committer;
pub(super) use run::spawn_recovered_committer;
pub(super) use run::spawn_root_creation;
use spider_utils::shutdown::ShutdownHandle;

use crate::db::InternalJobOrchestration;
use crate::inbound_queue::InboundQueueSender;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocator;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::TestHooks;

/// Everything a tree's committer uses besides its tree.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `DbConnectorType` - The type of the DB-layer connector.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
pub struct CommitterEnv<
    InboundQueueSenderType: InboundQueueSender,
    DbConnectorType: InternalJobOrchestration,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector,
> {
    pub db: DbConnectorType,
    pub job_cache: JobCache<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    pub job_cache_gc_handle: JobCacheGcHandle,
    pub job_id_allocator: JobIdAllocator<DbConnectorType>,
    pub job_creation: JobCreationConfig,
    pub inbound_queue_sender: InboundQueueSenderType,
    pub shutdown_handle: ShutdownHandle,
    pub hooks: TestHooks,
}
