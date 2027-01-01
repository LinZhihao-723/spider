use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};

use parking_lot::{Mutex, RwLock};
use tokio::sync::{Notify, OwnedSemaphorePermit};
use tokio_util::sync::CancellationToken;

use crate::store::JobMaps;

/// The job that owns a map, and the number of the map among those of the job.
pub type MapId = (u64, u16);

/// The part of a job that caches, channel and writer know.
pub struct JobCore {
    pub id: u64,
    cancelled: AtomicBool,
    pub token: CancellationToken,
    pub wrote_early: AtomicBool,
    /// Whether its pairs must not reach the database yet. It changes to `false` under the lock of
    /// the channel's queues.
    pub(crate) held: AtomicBool,
    /// Set when one of its reports had to wait for the writer.
    slowed: AtomicBool,
    /// Slots that its tasks have.
    pub slots: AtomicUsize,
    /// Moving average of the share of keys in a report that had no entry, weight 1/4, as `f32`.
    new_keys: AtomicU32,
    /// The same, but it starts at 0, so a job counts as sparse only after some reports.
    sparse: AtomicU32,
    /// Wakes those who ask for memory when `is_limited` changes.
    pub limits: Notify,
    /// Batches that aren't stored yet, and one more for the rest at the end.
    pub unstored: AtomicUsize,
}

impl JobCore {
    #[must_use]
    pub fn new(id: u64) -> Arc<Self> {
        Self::below(id, &CancellationToken::new())
    }

    /// Like [`Self::new`], but the job's token also ends with `parent`.
    #[must_use]
    pub fn below(id: u64, parent: &CancellationToken) -> Arc<Self> {
        Arc::new(Self {
            id,
            cancelled: AtomicBool::new(false),
            token: parent.child_token(),
            wrote_early: AtomicBool::new(false),
            held: AtomicBool::new(false),
            slowed: AtomicBool::new(false),
            slots: AtomicUsize::new(0),
            new_keys: AtomicU32::new(1f32.to_bits()),
            sparse: AtomicU32::new(0f32.to_bits()),
            limits: Notify::new(),
            unstored: AtomicUsize::new(1),
        })
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(SeqCst)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, SeqCst);
        self.token.cancel();
    }

    /// Whether everything that the job contributed is stored now.
    pub fn stored(&self, n: usize) -> bool {
        self.unstored.fetch_sub(n, SeqCst) == n
    }

    pub fn is_slowed(&self) -> bool {
        self.slowed.load(SeqCst)
    }

    pub fn slow_down(&self) {
        if !self.is_slowed() {
            self.slowed.store(true, SeqCst);
            self.limits.notify_waiters();
        }
    }

    /// Whether large reports of the job may only use a part of the memory, one at a time: most of
    /// its keys are new, or they make it wait for the writer and are more than an eighth.
    pub fn is_limited(&self) -> bool {
        let new = f32::from_bits(self.new_keys.load(SeqCst));
        new > 0.5 || new > 0.125 && self.is_slowed()
    }

    /// Whether most of its keys are new, so that its rows count more often against the limit.
    pub fn is_sparse(&self) -> bool {
        f32::from_bits(self.sparse.load(Relaxed)) > 0.5
    }

    /// Takes note of a report with `new` keys that had no entry, out of `all`.
    pub fn saw(&self, all: usize, new: usize) {
        if all == 0 {
            return;
        }
        let next = |old: f32| 0.75 * old + 0.25 * (new as f32 / all as f32);
        let old = f32::from_bits(self.sparse.load(Relaxed));
        if (next(old) - old).abs() > 1e-3 {
            self.sparse.store(next(old).to_bits(), Relaxed);
        }
        let old = f32::from_bits(self.new_keys.load(Relaxed));
        let now = next(old);
        if (now - old).abs() > 1e-3 {
            let before = self.is_limited();
            self.new_keys.store(now.to_bits(), SeqCst);
            self.tell(before);
        }
    }

    fn tell(&self, before: bool) {
        if self.is_limited() != before {
            self.limits.notify_waiters();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Old rows are being deleted.
    Waiting,
    Running,
    BlockingOnChildren,
    Succeeded,
    Failed,
    Cancelled,
}

impl State {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Waiting | Self::Running => "Running",
            Self::BlockingOnChildren => "BlockingOnChildren",
            Self::Succeeded => "Succeeded",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
        }
    }
    #[must_use]
    pub fn is_over(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// What a job is made of. `payload` stands for its task graph and inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobSpec {
    pub tasks: u32,
    pub maps: u16,
    pub payload: u64,
}

/// Memory for a large report.
pub struct Grant {
    pub bytes: usize,
    pub permits: Vec<OwnedSemaphorePermit>,
}

/// The right of a task of a slowed job to run.
pub struct Slot {
    core: Arc<JobCore>,
    _permit: OwnedSemaphorePermit,
}

impl Slot {
    #[must_use]
    pub fn new(core: Arc<JobCore>, permit: OwnedSemaphorePermit) -> Self {
        core.slots.fetch_add(1, SeqCst);
        Self { core, _permit: permit }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.core.slots.fetch_sub(1, SeqCst);
    }
}

pub struct Instance {
    pub id: u32,
    pub slot: Option<Slot>,
    pub grant: Option<Grant>,
    /// A report of this instance has been received and uses the grant.
    pub busy: bool,
}

#[derive(Default)]
pub struct Task {
    pub done: Option<u32>,
    pub last_instance: u32,
    pub instances: Vec<Instance>,
}

pub struct Tree {
    pub root: u64,
    /// Stands for the tree's committer: one state change at a time.
    pub commit: tokio::sync::Mutex<()>,
    pub stopped: AtomicBool,
    pub jobs: Mutex<Vec<Arc<Job>>>,
}

impl Tree {
    #[must_use]
    pub fn new(root: u64) -> Arc<Self> {
        Arc::new(Self {
            root,
            commit: tokio::sync::Mutex::default(),
            stopped: AtomicBool::new(false),
            jobs: Mutex::default(),
        })
    }
}

/// A stand-in for Spider's job control block.
pub struct Job {
    pub id: u64,
    pub spec: JobSpec,
    pub parent: Option<Arc<Job>>,
    pub tree: Arc<Tree>,
    pub shared: Arc<JobMaps>,
    /// The job's lock: reports take the read side when they count.
    pub live: RwLock<State>,
    pub tasks: Box<[Mutex<Task>]>,
    pub children: Mutex<Vec<(u32, JobSpec)>>,
    pub open_children: AtomicUsize,
    pub maps_to_clean: AtomicUsize,
}

impl std::ops::Deref for Job {
    type Target = JobMaps;

    fn deref(&self) -> &JobMaps {
        &self.shared
    }
}

impl Job {
    pub fn is_slowed(&self) -> bool {
        self.core.is_slowed()
    }
    pub fn state(&self) -> State {
        *self.live.read()
    }
}
