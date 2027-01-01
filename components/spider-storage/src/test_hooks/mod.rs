//! Deterministic fault and pause injection points for tests of the storage service.
//!
//! Hooks are per [`crate::state::Runtime`] instance: every [`TestHooks`] value is independent, so
//! tests that run in one process never see each other's hooks. Without the `test-hooks` feature,
//! [`TestHooks`] is a zero-sized type whose hook points never fire.
//!
//! # Glossary
//!
//! | Term           | Meaning                                                                    |
//! |----------------|----------------------------------------------------------------------------|
//! | Hook point     | A named place in the storage code where a test can act.                    |
//! | Hit            | One pass of the code over a hook point.                                    |
//! | Context        | What a hit is about: its jobs and its task instance.                       |
//! | Filter         | Which hits at a hook point to act on, chosen by their context.             |
//! | Count          | How many of the filtered hits to act on: once, n times, or always.         |
//! | Action         | What to do to a hit that passes the filter and the count.                  |
//! | Hook           | A hook point with a filter, a count and an action.                         |
//! | Arm            | Activates a hook, so that it starts acting on hits.                        |
//! | Fire           | An armed hook acting on a hit at its point that passes filter and count.   |
//! | Pause          | An action: blocks the hit until the test lets it go on or shutdown starts. |
//! | Release        | Lets a paused hit go on.                                                   |
//! | Disarm         | Deactivates an armed hook and releases its paused hits.                    |
//! | Reached        | Waits until an armed hook has fired a given number of times.               |
//! | Injected fault | The error a hit returns, e.g., when shutdown ends its pause.               |
//!
//! When the code hits a hook point, every hook armed at that point checks the hit in this order:
//!
//! 1. Filter: the hook skips the hit unless the hit's context passes its filter.
//! 2. Count: the hook skips the hit if it has already fired its count of times; otherwise, the hit
//!    uses up one.
//! 3. Action: the hook fires and runs its action on the hit.
//!
//! A hit that the filter skips doesn't use up the count. A hook whose count is used up stays armed
//! but never fires again.

use spider_core::types::id::JobId;
use spider_core::types::id::TaskInstanceId;

#[cfg(feature = "test-hooks")]
mod armed;
#[cfg(not(feature = "test-hooks"))]
mod disarmed;
#[cfg(feature = "test-hooks")]
mod faults;

#[cfg(feature = "test-hooks")]
pub use armed::ArmedHook;
#[cfg(feature = "test-hooks")]
pub use armed::HookAction;
#[cfg(feature = "test-hooks")]
pub use armed::HookCount;
#[cfg(feature = "test-hooks")]
pub use armed::HookFilter;
#[cfg(feature = "test-hooks")]
pub use armed::InjectedFault;
#[cfg(feature = "test-hooks")]
pub use armed::TestHooks;
#[cfg(not(feature = "test-hooks"))]
pub use disarmed::InjectedFault;
#[cfg(not(feature = "test-hooks"))]
pub use disarmed::TestHooks;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use disarmed::step;
#[cfg(feature = "test-hooks")]
pub(crate) use faults::step;

/// A point in the storage service where a hook can fire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookPoint {
    /// In a job registration, after the job is inserted into the database, before its control
    /// block, which is cached as provisional since before the insertion, becomes visible.
    RegisterJobAfterInsert,

    /// In a task success report with children, after the report is admitted under the lock of its
    /// job's child job quota, before its children are checked against the job's limits and built.
    TaskSuccessBeforeChildrenBuild,

    /// In a task success, after the task control block has succeeded, before the job's count of
    /// incomplete tasks is decremented.
    TaskSuccessAfterTcbFlip,

    /// In a task success that completes the job's last task, or once the maps of a job's tasks are
    /// stored, after the job's read guard is dropped, before the job's outputs are committed. In
    /// the second case, the context has no task instance.
    TaskSuccessBeforeOutputsCommit,

    /// In a task success, after the outputs are written, before the first successor's lock.
    TaskSuccessBeforeSuccessorLock,

    /// In a task failure with no retry left, after the job's read guard is dropped, before the
    /// job's failure is submitted to its tree.
    TaskFailureBeforeSubmit,

    /// In an instance creation, after the task registered the instance, before the instance is sent
    /// to the task instance pool.
    CreateInstanceBeforePoolSend,

    /// In a job's event submit, after the event is sent to the tree's committer, before its reply
    /// is awaited.
    JobEventAfterSubmit,

    /// In a tree's committer, before it moves the events queued in its receivers into its pending
    /// queue for its next round.
    CommitterBeforeReceive,

    /// In a round of a tree's committer, after the round's database write, before its apply.
    CommitterRoundAfterDbWrite,

    /// In a round of a tree's committer that starts a continuation which waited for its siblings,
    /// after the round's apply and answers, before the continuation's ready tasks are published.
    CommitterBeforeContinuationPublish,

    /// Before the stage result is read from the database for the first task instance that needs it.
    StageResultBeforeRead,

    /// In a round of a tree's committer, before it computes from stored pairs what a map leaves
    /// behind.
    CommitterBeforeMapOutcome,

    /// In a task success of a job with aggregators of maps, after the task and the sums of its maps
    /// have counted and the job's read guard is dropped, before the maps are applied.
    TaskSuccessBeforeMapsApply,

    /// At the step of the map aggregator with this name. Injected faults have no effect there, and
    /// steps in code that can't wait never hit.
    MapAggregator(&'static str),

    /// In a round of a tree's committer that registers children with early publication, after the
    /// children's initial ready tasks are published, while the round's database transaction may
    /// still be opening: nothing is guaranteed about the database.
    CommitterRoundAfterEarlyPublication,

    /// In a round of a tree's committer that writes to the database, after the round's database
    /// transaction is open and its fence check has passed, before anything is written. For a round
    /// that writes one row in one autocommit statement, right before that statement.
    CommitterRoundBeforeDbWrite,

    /// In the creation round of a submitted root job with early publication, after the root's ready
    /// tasks are published, while a first attempt's insert may still be unanswered: nothing is
    /// guaranteed about the database.
    CommitterCreateRootAfterEarlyPublication,

    /// In the creation round of a submitted root job, before the root's pending creation is started,
    /// while the root is cached and, with early publication, its ready tasks are published.
    CommitterCreateRootBeforeStart,

    /// In the creation round of a submitted root job whose creation transaction was opened before
    /// the round (not a first attempt with early publication), after the transaction is open and
    /// its fence check has passed, before the root's row is inserted into the database.
    CommitterCreateRootBeforeInsert,

    /// In the creation round of a submitted root job, after the statement or the transaction that
    /// inserts the root's row has committed, before the root becomes visible.
    CommitterCreateRootAfterInsert,

    /// In the job ID allocator, before a reservation of a job ID range in the database.
    JobIdAllocatorBeforeReserve,

    /// In the apply of a tree's transition to a cached job, after the job's write lock is found
    /// held, before the apply waits for it.
    TreeStateApplyLockContended,

    /// In a wait for the end of a cached job, after the job's state is read and isn't terminal,
    /// before the wait for the next change.
    JobWaitAfterStateRead,
}

/// What a hit of a hook point is about. A filter matches the fields that it sets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookContext {
    pub job_ids: Vec<JobId>,
    pub task_instance_id: Option<TaskInstanceId>,
}

impl HookContext {
    /// # Returns
    ///
    /// The context of the single job `job_id`.
    #[must_use]
    pub fn job(job_id: JobId) -> Self {
        Self {
            job_ids: vec![job_id],
            ..Self::default()
        }
    }
}
