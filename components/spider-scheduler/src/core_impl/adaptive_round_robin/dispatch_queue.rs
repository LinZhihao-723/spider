//! The dispatch queue of the adaptive round-robin scheduler, shared by the core, which is its only
//! publisher, and by every task request.

use std::sync::Arc;
use std::sync::PoisonError;
use std::sync::RwLock;
use std::sync::RwLockReadGuard;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::atomic::fence;
use std::time::Duration;

use async_trait::async_trait;
use crossbeam_queue::SegQueue;
use dashmap::DashMap;
use spider_core::session::SessionTracker;
use spider_core::types::id::ResourceGroupId;
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::dispatch_queue::DispatchQueueHandle;
use crate::error::SchedulerError;
use crate::fleet::CoreSignal;
use crate::types::TaskAssignment;

/// The queued assignments of one job.
#[derive(Debug, Default)]
pub(super) struct JobLane {
    pub(super) queue: SegQueue<TaskAssignment>,
    pub(super) is_closed: AtomicBool,
    pub(super) refill_below: AtomicUsize,
}

/// The queued assignments of one resource group.
///
/// An assignment may only be popped by the holder of a claim, which is either one permit of
/// `reserved` or one unit of `num_shared`.
#[derive(Debug)]
pub(super) struct GroupQueue {
    pub(super) finalizations: SegQueue<TaskAssignment>,
    pub(super) lanes: RwLock<Vec<Arc<JobLane>>>,
    pub(super) reserved: Semaphore,
    pub(super) num_shared: AtomicUsize,
    pub(super) num_pinned_waiting: AtomicUsize,
    pub(super) reserved_refill_below: AtomicUsize,
    num_ahead: AtomicUsize,
    job_rotor: AtomicUsize,
}

impl GroupQueue {
    fn new() -> Self {
        Self {
            finalizations: SegQueue::new(),
            lanes: RwLock::new(Vec::new()),
            reserved: Semaphore::new(0),
            num_shared: AtomicUsize::new(0),
            num_pinned_waiting: AtomicUsize::new(0),
            reserved_refill_below: AtomicUsize::new(0),
            num_ahead: AtomicUsize::new(0),
            job_rotor: AtomicUsize::new(0),
        }
    }

    /// # Returns
    ///
    /// The number of queued assignments, including those whose claim is already held.
    pub(super) fn num_items(&self) -> usize {
        self.finalizations.len()
            + read(&self.lanes)
                .iter()
                .map(|lane| lane.queue.len())
                .sum::<usize>()
    }

    /// # Returns
    ///
    /// The number of claims not held by a request.
    pub(super) fn num_claims(&self) -> usize {
        self.reserved.available_permits() + self.num_shared.load(Ordering::SeqCst)
    }

    /// # Returns
    ///
    /// The only lane of a group whose jobs share one, which is created if it does not exist.
    pub(super) fn single_lane(&self) -> Arc<JobLane> {
        let mut lanes = self.lanes.write().unwrap_or_else(PoisonError::into_inner);
        if lanes.is_empty() {
            lanes.push(Arc::default());
        }
        Arc::clone(&lanes[0])
    }

    pub(super) fn set_lanes(&self, lanes: Vec<Arc<JobLane>>) {
        let mut guard = self.lanes.write().unwrap_or_else(PoisonError::into_inner);
        let replaced = std::mem::replace(&mut *guard, lanes);
        drop(guard);
        drop(replaced);
    }
}

/// The dispatch queue of all resource groups.
#[derive(Clone, Debug)]
pub(super) struct DispatchQueue {
    inner: Arc<DispatchQueueInner>,
}

impl DispatchQueue {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created empty dispatch queue, which raises `signal` when it needs the core.
    pub(super) fn new(session_tracker: SessionTracker, signal: CoreSignal) -> Self {
        Self {
            inner: Arc::new(DispatchQueueInner {
                session_tracker,
                signal,
                table: DashMap::new(),
                groups: RwLock::new(Vec::new()),
                group_rotor: AtomicUsize::new(0),
                hints: Semaphore::new(0),
                num_living_hints: AtomicUsize::new(0),
                num_shared: AtomicUsize::new(0),
                shared_refill_below: AtomicUsize::new(0),
                num_general_waiting: AtomicUsize::new(0),
                num_ahead: AtomicUsize::new(0),
                num_dead_skipped: AtomicU64::new(0),
                num_empty_scans: AtomicU64::new(0),
                #[cfg(test)]
                after_pop: std::sync::OnceLock::new(),
            }),
        }
    }

    pub(super) fn signal(&self) -> &CoreSignal {
        &self.inner.signal
    }

    /// # Returns
    ///
    /// The queue of a resource group, which is created if it does not exist.
    pub(super) fn group(&self, rg_id: ResourceGroupId) -> Arc<GroupQueue> {
        if let Some(group) = self.inner.table.get(&rg_id) {
            return Arc::clone(&group);
        }
        Arc::clone(
            &self
                .inner
                .table
                .entry(rg_id)
                .or_insert_with(|| Arc::new(GroupQueue::new())),
        )
    }

    /// Replaces the groups that general requests rotate over.
    pub(super) fn set_groups(&self, groups: Vec<Arc<GroupQueue>>) {
        *self
            .inner
            .groups
            .write()
            .unwrap_or_else(PoisonError::into_inner) = groups;
    }

    pub(super) fn num_shared(&self) -> usize {
        self.inner.num_shared.load(Ordering::SeqCst)
    }

    pub(super) fn num_general_waiting(&self) -> usize {
        self.inner.num_general_waiting.load(Ordering::SeqCst)
    }

    pub(super) fn set_shared_refill_below(&self, level: usize) {
        self.inner
            .shared_refill_below
            .store(level, Ordering::SeqCst);
    }

    /// Adds shared claims for assignments that are already in the group's queue.
    pub(super) fn add_shared(&self, group: &GroupQueue, num_claims: usize) {
        if num_claims == 0 {
            return;
        }
        // The total is raised first so that a request taking one of the new claims can never lower
        // it below zero.
        self.inner
            .num_shared
            .fetch_add(num_claims, Ordering::SeqCst);
        group.num_shared.fetch_add(num_claims, Ordering::SeqCst);
    }

    /// # Returns
    ///
    /// The number of shared claims taken from the group, which is at most `max_claims`.
    pub(super) fn take_shared(&self, group: &GroupQueue, max_claims: usize) -> usize {
        let mut num_taken = 0;
        while num_taken < max_claims && try_take(&group.num_shared) {
            self.inner.num_shared.fetch_sub(1, Ordering::SeqCst);
            num_taken += 1;
        }
        num_taken
    }

    /// Turns the claims reserved in the group into shared ones until at most `max_reserved` are
    /// left.
    pub(super) fn share_reserved_above(&self, group: &GroupQueue, max_reserved: usize) {
        let num_excess = group
            .reserved
            .available_permits()
            .saturating_sub(max_reserved);
        if num_excess > 0 {
            self.add_shared(group, group.reserved.forget_permits(num_excess));
        }
    }

    /// Issues hints until there is at least one per shared claim.
    pub(super) fn cover_shared_with_hints(&self) {
        // The claims must be sampled before the hints: a hint spent in between is then replaced.
        let num_shared = self.num_shared();
        fence(Ordering::SeqCst);
        let num_missing =
            num_shared.saturating_sub(self.inner.num_living_hints.load(Ordering::SeqCst));
        if num_missing > 0 {
            self.inner
                .num_living_hints
                .fetch_add(num_missing, Ordering::SeqCst);
            self.inner.hints.add_permits(num_missing);
        }
    }

    /// Removes everything queued in `groups`, which must be all the groups the core has published
    /// into since the last reset. The session tracker has to be advanced before this call.
    pub(super) fn reset<'group, Groups: IntoIterator<Item = &'group GroupQueue>>(
        &self,
        groups: Groups,
    ) {
        self.set_groups(Vec::new());
        self.inner.table.retain(|_, group| {
            group.reserved.close();
            false
        });
        for group in groups {
            self.take_shared(group, usize::MAX);
        }
        let num_forgotten = self.inner.hints.forget_permits(usize::MAX);
        self.inner
            .num_living_hints
            .fetch_sub(num_forgotten, Ordering::SeqCst);
    }

    pub(super) fn num_dead_skipped(&self) -> u64 {
        self.inner.num_dead_skipped.load(Ordering::Relaxed)
    }

    pub(super) fn num_empty_scans(&self) -> u64 {
        self.inner.num_empty_scans.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn num_living_hints(&self) -> usize {
        self.inner.num_living_hints.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(super) fn num_available_hints(&self) -> usize {
        self.inner.hints.available_permits()
    }

    #[cfg(test)]
    pub(super) fn set_after_pop_hook(&self, hook: Box<dyn Fn() + Send + Sync>) {
        assert!(
            self.inner
                .after_pop
                .set(AfterPopHook { callback: hook })
                .is_ok()
        );
    }
}

#[async_trait]
impl DispatchQueueHandle for DispatchQueue {
    async fn dequeue(
        &self,
        resource_group_id: Option<ResourceGroupId>,
        wait_time: Duration,
    ) -> Result<Option<TaskAssignment>, SchedulerError> {
        let deadline =
            (!wait_time.is_zero()).then(|| Instant::now() + wait_time.min(MAX_WAIT_TIME));
        Ok(match resource_group_id {
            Some(rg_id) => self.dequeue_pinned(rg_id, deadline).await,
            None => self.inner.dequeue_general(deadline).await,
        })
    }

    async fn dequeue_ahead(
        &self,
        resource_group_id: Option<ResourceGroupId>,
        num_executors: usize,
    ) -> Result<Option<TaskAssignment>, SchedulerError> {
        Ok(match resource_group_id {
            Some(rg_id) => self.dequeue_ahead_pinned(rg_id, num_executors),
            None => self.dequeue_ahead_general(num_executors),
        })
    }
}

impl DispatchQueue {
    fn dequeue_ahead_general(&self, num_executors: usize) -> Option<TaskAssignment> {
        let inner = &self.inner;
        let _guard = WaitGuard::new(&inner.num_ahead);
        let num_needed = num_executors + inner.num_ahead.load(Ordering::SeqCst);
        if self.num_shared() < num_needed {
            return None;
        }
        let group = inner.take_shared_of_any(&read(&inner.groups))?;
        let Some((assignment, is_dead)) = inner.pop_from_lanes(&group, &read(&group.lanes)) else {
            self.add_shared(&group, 1);
            self.cover_shared_with_hints();
            return None;
        };
        inner.check_live(assignment, is_dead)
    }

    fn dequeue_ahead_pinned(
        &self,
        rg_id: ResourceGroupId,
        num_executors: usize,
    ) -> Option<TaskAssignment> {
        let group = self.group(rg_id);
        let _guard = WaitGuard::new(&group.num_ahead);
        let num_needed = num_executors + group.num_ahead.load(Ordering::SeqCst);
        if group.reserved.available_permits() < num_needed {
            return None;
        }
        group.reserved.try_acquire().ok()?.forget();
        fence(Ordering::SeqCst);
        if group.reserved.available_permits() < group.reserved_refill_below.load(Ordering::SeqCst) {
            self.inner.signal.raise();
        }
        let Some((assignment, is_dead)) = self.inner.pop_from_lanes(&group, &read(&group.lanes))
        else {
            group.reserved.add_permits(1);
            return None;
        };
        self.inner.check_live(assignment, is_dead)
    }

    async fn dequeue_pinned(
        &self,
        rg_id: ResourceGroupId,
        deadline: Option<Instant>,
    ) -> Option<TaskAssignment> {
        loop {
            let group = self.group(rg_id);
            if let Ok(permit) = group.reserved.try_acquire() {
                permit.forget();
            } else if try_take(&group.num_shared) {
                self.inner.after_shared_take();
            } else {
                let deadline = deadline?;
                let mut unclaimed = UnclaimedGuard {
                    signal: Some(&self.inner.signal),
                };
                let _guard = WaitGuard::new(&group.num_pinned_waiting);
                self.inner.signal.raise_if_work();
                tokio::time::timeout_at(deadline, group.reserved.acquire())
                    .await
                    .ok()?
                    .ok()?
                    .forget();
                unclaimed.signal = None;
            }

            fence(Ordering::SeqCst);
            if group.reserved.available_permits()
                < group.reserved_refill_below.load(Ordering::SeqCst)
            {
                self.inner.signal.raise();
            }
            if let Some(assignment) = self.inner.pop_live(&group) {
                return Some(assignment);
            }
        }
    }
}

/// The longest time a request may wait.
const MAX_WAIT_TIME: Duration = Duration::from_hours(24);

/// The number of rounds a claim holder rescans its group before it yields its thread.
const NUM_ROUNDS_PER_YIELD: usize = 64;

#[derive(Debug)]
struct DispatchQueueInner {
    session_tracker: SessionTracker,
    signal: CoreSignal,
    table: DashMap<ResourceGroupId, Arc<GroupQueue>>,
    groups: RwLock<Vec<Arc<GroupQueue>>>,
    group_rotor: AtomicUsize,
    hints: Semaphore,
    num_living_hints: AtomicUsize,
    num_shared: AtomicUsize,
    shared_refill_below: AtomicUsize,
    num_general_waiting: AtomicUsize,
    num_ahead: AtomicUsize,
    num_dead_skipped: AtomicU64,
    num_empty_scans: AtomicU64,
    #[cfg(test)]
    after_pop: std::sync::OnceLock<AfterPopHook>,
}

impl DispatchQueueInner {
    async fn dequeue_general(&self, deadline: Option<Instant>) -> Option<TaskAssignment> {
        loop {
            if let Ok(permit) = self.hints.try_acquire() {
                permit.forget();
            } else {
                let deadline = deadline?;
                let _guard = WaitGuard::new(&self.num_general_waiting);
                self.signal.raise_if_work();
                tokio::time::timeout_at(deadline, self.hints.acquire())
                    .await
                    .ok()?
                    .ok()?
                    .forget();
            }

            self.num_living_hints.fetch_sub(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            let taken = self.take_any(&read(&self.groups));
            if let Some(assignment) = taken {
                return Some(assignment);
            }
        }
    }

    /// Takes one shared claim of any of the groups and pops the assignment it stands for.
    ///
    /// # Returns
    ///
    /// * The popped assignment.
    /// * `None` if no group has a shared claim, or if the popped assignment is dead.
    fn take_any(&self, groups: &[Arc<GroupQueue>]) -> Option<TaskAssignment> {
        self.take_shared_of_any(groups)
            .and_then(|group| self.pop_live(&group))
    }

    fn take_shared_of_any(&self, groups: &[Arc<GroupQueue>]) -> Option<Arc<GroupQueue>> {
        let num_groups = groups.len();
        for round in 0..2 * num_groups {
            let index = if round < num_groups {
                self.group_rotor.fetch_add(1, Ordering::Relaxed) % num_groups
            } else {
                round - num_groups
            };
            if try_take(&groups[index].num_shared) {
                self.after_shared_take();
                return Some(Arc::clone(&groups[index]));
            }
        }
        self.num_empty_scans.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn after_shared_take(&self) {
        let num_left = self.num_shared.fetch_sub(1, Ordering::SeqCst) - 1;
        fence(Ordering::SeqCst);
        if num_left < self.shared_refill_below.load(Ordering::SeqCst) {
            self.signal.raise();
        }
    }

    /// Pops one assignment for a claim the caller holds.
    ///
    /// # Returns
    ///
    /// * The popped assignment.
    /// * `None` if the popped assignment belongs to a closed job or to a stale session.
    fn pop_live(&self, group: &GroupQueue) -> Option<TaskAssignment> {
        let (assignment, is_dead) = self.pop_item(group);
        self.check_live(assignment, is_dead)
    }

    fn check_live(&self, assignment: TaskAssignment, is_dead: bool) -> Option<TaskAssignment> {
        if is_dead || assignment.session_id != self.session_tracker.current() {
            self.num_dead_skipped.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(assignment)
    }

    /// Pops one assignment for a claim the caller holds, which guarantees that there is one.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The popped assignment.
    /// * Whether the job of the assignment is closed.
    fn pop_item(&self, group: &GroupQueue) -> (TaskAssignment, bool) {
        let mut num_rounds: usize = 0;
        loop {
            if let Some(assignment) = group.finalizations.pop() {
                return (assignment, false);
            }
            let popped = self.pop_from_lanes(group, &read(&group.lanes));
            if let Some(popped) = popped {
                return popped;
            }
            num_rounds += 1;
            if num_rounds.is_multiple_of(NUM_ROUNDS_PER_YIELD) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    fn pop_from_lanes(
        &self,
        group: &GroupQueue,
        lanes: &[Arc<JobLane>],
    ) -> Option<(TaskAssignment, bool)> {
        let num_lanes = lanes.len();
        for round in 0..2 * num_lanes {
            let index = if round < num_lanes {
                group.job_rotor.fetch_add(1, Ordering::Relaxed) % num_lanes
            } else {
                round - num_lanes
            };
            let lane = &lanes[index];
            if let Some(assignment) = lane.queue.pop() {
                #[cfg(test)]
                if let Some(hook) = self.after_pop.get() {
                    (hook.callback)();
                }
                let refill_below = lane.refill_below.load(Ordering::SeqCst);
                if refill_below > 0 && lane.queue.len() < refill_below {
                    self.signal.raise();
                }
                return Some((assignment, lane.is_closed.load(Ordering::Acquire)));
            }
        }
        None
    }
}

/// Counts a waiting request for as long as it lives.
struct WaitGuard<'counter> {
    num_waiting: &'counter AtomicUsize,
}

impl<'counter> WaitGuard<'counter> {
    fn new(num_waiting: &'counter AtomicUsize) -> Self {
        num_waiting.fetch_add(1, Ordering::SeqCst);
        Self { num_waiting }
    }
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        self.num_waiting.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Wakes the core if a pinned request ends without a claim, since a claim that it was already
/// assigned returns to the reserve, where no general request finds it.
struct UnclaimedGuard<'signal> {
    signal: Option<&'signal CoreSignal>,
}

impl Drop for UnclaimedGuard<'_> {
    fn drop(&mut self) {
        if let Some(signal) = self.signal {
            signal.raise_if_work();
        }
    }
}

#[cfg(test)]
struct AfterPopHook {
    callback: Box<dyn Fn() + Send + Sync>,
}

#[cfg(test)]
impl std::fmt::Debug for AfterPopHook {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("AfterPopHook")
    }
}

fn read<ValueType>(lock: &RwLock<ValueType>) -> RwLockReadGuard<'_, ValueType> {
    lock.read().unwrap_or_else(PoisonError::into_inner)
}

/// # Returns
///
/// Whether `counter` was above zero and has been lowered by one.
fn try_take(counter: &AtomicUsize) -> bool {
    let mut current = counter.load(Ordering::SeqCst);
    while current > 0 {
        match counter.compare_exchange_weak(
            current,
            current - 1,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
    false
}
