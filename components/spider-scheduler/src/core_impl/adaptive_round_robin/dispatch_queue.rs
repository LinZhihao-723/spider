//! The dispatch queue of the adaptive round-robin scheduler, shared by the core, which is its only
//! publisher, and by every task request.

use std::pin::pin;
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
use tokio::sync::Notify;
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

    /// The value of [`GroupQueue::job_clock`] up to which the job's control tasks have taken its
    /// turns.
    turns_taken_until: AtomicUsize,
}

/// The queued assignments of one resource group.
///
/// An assignment may only be popped by the holder of a claim, which is either one permit of
/// `reserved` or one unit of `num_shared`, or one unit of `num_control` for a control task.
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
    control_lanes: RwLock<Vec<Arc<JobLane>>>,
    num_control: AtomicUsize,
    control_arrival: Notify,
    control_job_rotor: AtomicUsize,

    /// The number of the group's next turns among general requests that control tasks have taken.
    num_turns_taken: AtomicUsize,

    /// The number of the next turns of the group's regular tasks that control tasks have taken.
    num_regular_turns_taken: AtomicUsize,

    /// The number of turns that each job of the group has had, in units of which
    /// [`NUM_UNITS_PER_TURN`] are one turn.
    job_clock: AtomicUsize,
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
            control_lanes: RwLock::new(Vec::new()),
            num_control: AtomicUsize::new(0),
            control_arrival: Notify::new(),
            control_job_rotor: AtomicUsize::new(0),
            num_turns_taken: AtomicUsize::new(0),
            num_regular_turns_taken: AtomicUsize::new(0),
            job_clock: AtomicUsize::new(0),
        }
    }

    /// # Returns
    ///
    /// The number of queued assignments that aren't control tasks, including those whose claim is
    /// already held.
    pub(super) fn num_items(&self) -> usize {
        self.finalizations.len()
            + read(&self.lanes)
                .iter()
                .map(|lane| lane.queue.len())
                .sum::<usize>()
    }

    /// # Returns
    ///
    /// The number of claims not held by a request, without those of control tasks.
    pub(super) fn num_claims(&self) -> usize {
        self.reserved.available_permits() + self.num_shared.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(super) fn num_control_items(&self) -> usize {
        read(&self.control_lanes)
            .iter()
            .map(|lane| lane.queue.len())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn num_control_lanes(&self) -> usize {
        read(&self.control_lanes).len()
    }

    pub(super) fn num_control(&self) -> usize {
        self.num_control.load(Ordering::SeqCst)
    }

    /// # Returns
    ///
    /// Whether the job of a control lane has taken turns that it has not had yet, and whose number
    /// still matters since the group has regular tasks.
    pub(super) fn is_ahead(&self, lane: &JobLane) -> bool {
        self.num_claims() > 0 && self.num_units_ahead(lane) > 0
    }

    fn num_units_ahead(&self, lane: &JobLane) -> usize {
        lane.turns_taken_until
            .load(Ordering::SeqCst)
            .saturating_sub(self.job_clock.load(Ordering::SeqCst))
    }

    fn has_turn(&self, lane: &JobLane) -> bool {
        self.num_units_ahead(lane) <= (MAX_TURNS_TAKEN - 1) * NUM_UNITS_PER_TURN
    }

    fn has_turn_for_control(&self) -> bool {
        self.num_claims() == 0
            || (self.num_regular_turns_taken.load(Ordering::SeqCst) < MAX_TURNS_TAKEN
                && read(&self.control_lanes)
                    .iter()
                    .any(|lane| !lane.queue.is_empty() && self.has_turn(lane)))
    }

    fn has_general_turn_for_control(&self) -> bool {
        self.num_turns_taken.load(Ordering::SeqCst) < MAX_TURNS_TAKEN && self.has_turn_for_control()
    }

    fn take_turn(&self, lane: &JobLane) {
        self.num_regular_turns_taken.fetch_add(1, Ordering::SeqCst);
        let clock = self.job_clock.load(Ordering::SeqCst);
        update(&lane.turns_taken_until, |until| {
            until.max(clock) + NUM_UNITS_PER_TURN
        });
    }

    fn count_regular_task(&self) {
        try_take(&self.num_regular_turns_taken);
        let num_jobs = read(&self.lanes).len().max(1);
        self.job_clock
            .fetch_add(NUM_UNITS_PER_TURN.div_ceil(num_jobs), Ordering::SeqCst);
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
        replace(&self.lanes, lanes);
    }

    pub(super) fn set_control_lanes(&self, lanes: Vec<Arc<JobLane>>) {
        replace(&self.control_lanes, lanes);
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
                num_control: AtomicUsize::new(0),
                num_control_waiting: AtomicUsize::new(0),
                control_arrival: Notify::new(),
                control_group_rotor: AtomicUsize::new(0),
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

    /// Adds claims for control tasks that are already in the group's control lanes, and wakes the
    /// requests that wait for control tasks. The group must be among those that general requests
    /// rotate over.
    pub(super) fn add_control(&self, group: &GroupQueue, num_claims: usize) {
        self.inner
            .num_control
            .fetch_add(num_claims, Ordering::SeqCst);
        group.num_control.fetch_add(num_claims, Ordering::SeqCst);
        for _ in 0..num_claims {
            self.inner.control_arrival.notify_one();
            group.control_arrival.notify_one();
        }
    }

    /// # Returns
    ///
    /// The number of claims for control tasks taken from the group, which is at most `max_claims`.
    pub(super) fn take_control(&self, group: &GroupQueue, max_claims: usize) -> usize {
        (0..max_claims)
            .take_while(|_| self.inner.try_take_control(group))
            .count()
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

    /// Issues hints until there is at least one per shared claim, and per claim for a control task
    /// that no waiting control-only request will take.
    pub(super) fn cover_claims_with_hints(&self) {
        self.inner.cover_claims_with_hints();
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
            self.take_control(group, usize::MAX);
            group.control_arrival.notify_waiters();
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
    pub(super) fn num_control_waiting(&self) -> usize {
        self.inner.num_control_waiting.load(Ordering::SeqCst)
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

    async fn dequeue_control(
        &self,
        resource_group_id: Option<ResourceGroupId>,
        wait_time: Duration,
    ) -> Result<Option<TaskAssignment>, SchedulerError> {
        let deadline =
            (!wait_time.is_zero()).then(|| Instant::now() + wait_time.min(MAX_WAIT_TIME));
        Ok(match resource_group_id {
            Some(rg_id) => self.dequeue_control_pinned(rg_id, deadline).await,
            None => self.inner.dequeue_control_general(deadline).await,
        })
    }
}

impl DispatchQueue {
    fn dequeue_ahead_general(&self, num_executors: usize) -> Option<TaskAssignment> {
        let inner = &self.inner;
        if inner.has_control_to_serve(&read(&inner.groups)) {
            return None;
        }
        let _guard = WaitGuard::new(&inner.num_ahead);
        let num_needed = num_executors + inner.num_ahead.load(Ordering::SeqCst);
        if self.num_shared() < num_needed {
            return None;
        }
        let group = inner.take_shared_of_any(&read(&inner.groups))?;
        let Some((assignment, is_dead)) =
            inner.pop_from_lanes(&read(&group.lanes), &group.job_rotor)
        else {
            self.add_shared(&group, 1);
            self.cover_claims_with_hints();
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
        if group.num_control() > 0 && group.has_turn_for_control() {
            return None;
        }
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
        let popped = self
            .inner
            .pop_from_lanes(&read(&group.lanes), &group.job_rotor);
        let Some((assignment, is_dead)) = popped else {
            group.reserved.add_permits(1);
            return None;
        };
        group.count_regular_task();
        self.inner.check_live(assignment, is_dead)
    }

    async fn dequeue_pinned(
        &self,
        rg_id: ResourceGroupId,
        deadline: Option<Instant>,
    ) -> Option<TaskAssignment> {
        loop {
            let group = self.group(rg_id);
            let has_regular = group.num_claims() > 0;
            if group.has_turn_for_control() && self.inner.try_take_control(&group) {
                if let Some(assignment) = self.inner.pop_live_control(&group, has_regular) {
                    return Some(assignment);
                }
                continue;
            }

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
                let mut control_arrival = pin!(group.control_arrival.notified());
                control_arrival.as_mut().enable();
                if group.num_control() > 0 {
                    continue;
                }
                tokio::select! {
                    biased;
                    acquired = tokio::time::timeout_at(deadline, group.reserved.acquire()) => {
                        acquired.ok()?.ok()?.forget();
                    }
                    () = control_arrival => continue,
                }
                unclaimed.signal = None;
            }
            group.count_regular_task();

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

    async fn dequeue_control_pinned(
        &self,
        rg_id: ResourceGroupId,
        deadline: Option<Instant>,
    ) -> Option<TaskAssignment> {
        loop {
            let group = self.group(rg_id);
            let mut arrival = pin!(group.control_arrival.notified());
            arrival.as_mut().enable();
            if self.inner.try_take_control(&group) {
                if let Some(assignment) = self.inner.pop_live_control(&group, false) {
                    return Some(assignment);
                }
            } else if !group.reserved.is_closed() {
                tokio::time::timeout_at(deadline?, arrival).await.ok()?;
            }
        }
    }
}

/// The longest time a request may wait.
const MAX_WAIT_TIME: Duration = Duration::from_hours(24);

/// The number of turns that control tasks can take in advance from other groups, from other jobs of
/// their group, and from its regular tasks.
pub(super) const MAX_TURNS_TAKEN: usize = 8;

const NUM_UNITS_PER_TURN: usize = 1 << 16;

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
    num_control: AtomicUsize,

    /// The number of waiting requests that take the control tasks of any group and nothing else.
    num_control_waiting: AtomicUsize,

    control_arrival: Notify,
    control_group_rotor: AtomicUsize,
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

    async fn dequeue_control_general(&self, deadline: Option<Instant>) -> Option<TaskAssignment> {
        let take = || self.take_control_of_any(&read(&self.groups), false);
        loop {
            let mut taken = take();
            if taken.is_none() {
                let deadline = deadline?;
                let _guard = ControlWaitGuard::new(self);
                let mut arrival = pin!(self.control_arrival.notified());
                arrival.as_mut().enable();
                taken = take();
                if taken.is_none() {
                    tokio::time::timeout_at(deadline, arrival).await.ok()?;
                    taken = take();
                }
            }
            if let Some(group) = taken
                && let Some(assignment) = self.pop_live_control(&group, false)
            {
                return Some(assignment);
            }
        }
    }

    /// Takes one claim of any of the groups and pops the assignment it stands for. A control task
    /// goes first, for which its group, its job, and the regular tasks of its group give up one of
    /// their next turns. If one of them has already given up [`MAX_TURNS_TAKEN`], the control task
    /// has to wait for its turn.
    ///
    /// # Returns
    ///
    /// * The popped assignment.
    /// * `None` if no group has a claim, or if the popped assignment is dead.
    fn take_any(&self, groups: &[Arc<GroupQueue>]) -> Option<TaskAssignment> {
        if let Some(group) = self.take_control_of_any(groups, true) {
            if self.num_shared.load(Ordering::SeqCst) > 0 {
                group.num_turns_taken.fetch_add(1, Ordering::SeqCst);
            }
            self.cover_claims_with_hints();
            return self.pop_live_control(&group, group.num_claims() > 0);
        }
        if let Some(group) = self.take_shared_of_any(groups) {
            return self.pop_live(&group);
        }
        self.take_control_of_any(groups, false)
            .and_then(|group| self.pop_live_control(&group, false))
    }

    fn cover_claims_with_hints(&self) {
        // The claims must be sampled before the hints: a hint spent in between is then replaced.
        let num_control = self.num_control.load(Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let num_claims = self.num_shared.load(Ordering::SeqCst)
            + num_control.saturating_sub(self.num_control_waiting.load(Ordering::SeqCst));
        fence(Ordering::SeqCst);
        let num_missing = num_claims.saturating_sub(self.num_living_hints.load(Ordering::SeqCst));
        if num_missing > 0 {
            self.num_living_hints
                .fetch_add(num_missing, Ordering::SeqCst);
            self.hints.add_permits(num_missing);
        }
    }

    fn has_control_to_serve(&self, groups: &[Arc<GroupQueue>]) -> bool {
        self.num_control_waiting.load(Ordering::SeqCst) < self.num_control.load(Ordering::SeqCst)
            && groups
                .iter()
                .any(|group| group.num_control() > 0 && group.has_general_turn_for_control())
    }

    fn take_shared_of_any(&self, groups: &[Arc<GroupQueue>]) -> Option<Arc<GroupQueue>> {
        let group = take_turns(&self.group_rotor, groups, |group, is_in_turn| {
            if is_in_turn && try_take(&group.num_turns_taken) {
                return None;
            }
            try_take(&group.num_shared).then(|| Arc::clone(group))
        });
        if let Some(group) = &group {
            group.count_regular_task();
            self.after_shared_take();
        } else {
            self.num_empty_scans.fetch_add(1, Ordering::Relaxed);
        }
        group
    }

    fn take_control_of_any(
        &self,
        groups: &[Arc<GroupQueue>],
        needs_turn: bool,
    ) -> Option<Arc<GroupQueue>> {
        if self.num_control.load(Ordering::SeqCst) == 0 {
            return None;
        }
        take_turns(&self.control_group_rotor, groups, |group, _| {
            if needs_turn && !group.has_general_turn_for_control() {
                return None;
            }
            self.try_take_control(group).then(|| Arc::clone(group))
        })
    }

    fn try_take_control(&self, group: &GroupQueue) -> bool {
        let is_taken = try_take(&group.num_control);
        if is_taken {
            self.num_control.fetch_sub(1, Ordering::SeqCst);
        }
        is_taken
    }

    /// Like [`Self::pop_live`], for the claim of a control task, which takes a turn of its job if
    /// `takes_turn`.
    fn pop_live_control(&self, group: &GroupQueue, takes_turn: bool) -> Option<TaskAssignment> {
        let (assignment, is_dead) = retry_until_some(|| {
            let lanes = read(&group.control_lanes);
            take_turns(&group.control_job_rotor, &lanes, |lane, is_in_turn| {
                if takes_turn && is_in_turn && !group.has_turn(lane) {
                    return None;
                }
                let popped = self.pop_from_lane(lane)?;
                if takes_turn {
                    group.take_turn(lane);
                }
                Some(popped)
            })
        });
        self.check_live(assignment, is_dead)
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
        retry_until_some(|| {
            group
                .finalizations
                .pop()
                .map(|assignment| (assignment, false))
                .or_else(|| self.pop_from_lanes(&read(&group.lanes), &group.job_rotor))
        })
    }

    fn pop_from_lanes(
        &self,
        lanes: &[Arc<JobLane>],
        rotor: &AtomicUsize,
    ) -> Option<(TaskAssignment, bool)> {
        take_turns(rotor, lanes, |lane, _| self.pop_from_lane(lane))
    }

    fn pop_from_lane(&self, lane: &JobLane) -> Option<(TaskAssignment, bool)> {
        let assignment = lane.queue.pop()?;
        #[cfg(test)]
        if let Some(hook) = self.after_pop.get() {
            (hook.callback)();
        }
        let refill_below = lane.refill_below.load(Ordering::SeqCst);
        if refill_below > 0 && lane.queue.len() < refill_below {
            self.signal.raise();
        }
        Some((assignment, lane.is_closed.load(Ordering::Acquire)))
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

/// Counts a waiting control-only request for as long as it lives, and wakes the core if the request
/// ends while there are control tasks, since general requests may have got no hint for them.
struct ControlWaitGuard<'queue> {
    queue: &'queue DispatchQueueInner,
}

impl<'queue> ControlWaitGuard<'queue> {
    fn new(queue: &'queue DispatchQueueInner) -> Self {
        queue.num_control_waiting.fetch_add(1, Ordering::SeqCst);
        Self { queue }
    }
}

impl Drop for ControlWaitGuard<'_> {
    fn drop(&mut self) {
        self.queue
            .num_control_waiting
            .fetch_sub(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if self.queue.num_control.load(Ordering::SeqCst) > 0 {
            self.queue.signal.raise();
        }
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

/// Calls `take` with the entries whose turn it is by `rotor` and whether it is their turn, until it
/// returns something. If a whole round returned nothing, each entry is tried once more in order.
fn take_turns<EntryType, TakenType>(
    rotor: &AtomicUsize,
    entries: &[EntryType],
    take: impl Fn(&EntryType, bool) -> Option<TakenType>,
) -> Option<TakenType> {
    let num_entries = entries.len();
    (0..num_entries)
        .find_map(|_| {
            let index = rotor.fetch_add(1, Ordering::Relaxed) % num_entries;
            take(&entries[index], true)
        })
        .or_else(|| entries.iter().find_map(|entry| take(entry, false)))
}

fn retry_until_some<ValueType>(attempt: impl Fn() -> Option<ValueType>) -> ValueType {
    let mut num_rounds: usize = 0;
    loop {
        if let Some(value) = attempt() {
            return value;
        }
        num_rounds += 1;
        if num_rounds.is_multiple_of(NUM_ROUNDS_PER_YIELD) {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

fn replace<ValueType>(lock: &RwLock<ValueType>, value: ValueType) {
    let mut guard = lock.write().unwrap_or_else(PoisonError::into_inner);
    let replaced = std::mem::replace(&mut *guard, value);
    drop(guard);
    drop(replaced);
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

fn update(counter: &AtomicUsize, new_value_of: impl Fn(usize) -> usize) {
    let mut current = counter.load(Ordering::SeqCst);
    while let Err(actual) = counter.compare_exchange_weak(
        current,
        new_value_of(current),
        Ordering::SeqCst,
        Ordering::SeqCst,
    ) {
        current = actual;
    }
}
