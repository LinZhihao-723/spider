//! The core loop of the adaptive round-robin scheduler. See the parent module's documentation for
//! the scheduling policy.

use std::cmp::Ordering as CmpOrdering;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use slotmap::SlotMap;
use spider_core::session::SessionTracker;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SessionId;
use spider_core::types::id::TaskId;
use tokio::select;
use tokio::sync::mpsc;
use tokio::task::coop::consume_budget;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::AdaptiveRoundRobinConfig;
use super::dispatch_queue::DispatchQueue;
use super::dispatch_queue::JobLane;
use super::job_table::Group;
use super::job_table::Job;
use super::job_table::JobKey;
use super::job_table::JobMap;
use super::job_table::Phase;
use super::job_table::Tombstones;
use super::levels::Headroom;
use super::levels::Level;
use super::stats::Gauges;
use super::stats::Stats;
use super::stats::Totals;
use crate::core::TaskAssignmentIdIssuer;
use crate::error::SchedulerError;
use crate::fleet::FleetSnapshot;
use crate::fleet::FleetTracker;
use crate::types::InboundUpdate;
use crate::types::TaskAssignment;

/// Something that changes what the core has to schedule.
#[derive(Debug)]
pub(super) enum Event {
    Inbound(InboundUpdate),
    Rescheduled(Vec<TaskAssignment>),
}

/// The adaptive round-robin scheduler core created from an [`AdaptiveRoundRobinConfig`].
///
/// # Note
///
/// Some member variables are marked `pub(super)` to allow the test module to inspect the internal
/// states.
pub(super) struct AdaptiveRoundRobin {
    config: AdaptiveRoundRobinConfig,
    pub(super) queue: DispatchQueue,
    fleet_tracker: FleetTracker,
    session_tracker: SessionTracker,
    id_issuer: TaskAssignmentIdIssuer,
    pub(super) jobs: SlotMap<JobKey, Job>,
    job_keys: JobMap<JobKey>,
    pub(super) groups: Vec<Group>,
    group_indices: HashMap<ResourceGroupId, usize>,

    /// The indices of the groups with buffered tasks, queued assignments, or claims.
    listed: Vec<usize>,

    is_list_changed: bool,
    tombstones: Tombstones,
    fleet: FleetLevels,
    shared_headroom: Headroom,

    /// The number of shared claims the last refill ensured, or `None` if it ensured none.
    expected_shared_floor: Option<usize>,

    num_buffered: usize,
    shared_num_buffered: Arc<AtomicUsize>,
    shared_num_polls: Arc<AtomicU64>,
    rotation: usize,
    next_refill_at: Instant,
    pub(super) stats: Stats,
}

impl AdaptiveRoundRobin {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created core with no buffered task.
    pub(super) fn new(
        config: AdaptiveRoundRobinConfig,
        queue: DispatchQueue,
        fleet_tracker: FleetTracker,
        session_tracker: SessionTracker,
        id_issuer: TaskAssignmentIdIssuer,
    ) -> Self {
        let stats = Stats::new(config.stats_interval_ms);
        let jobs =
            SlotMap::with_capacity_and_key(config.ready_task_capacity.get().min(MAX_RESERVED_JOBS));
        Self {
            config,
            queue,
            fleet_tracker,
            session_tracker,
            id_issuer,
            jobs,
            job_keys: JobMap::default(),
            groups: Vec::new(),
            group_indices: HashMap::new(),
            listed: Vec::new(),
            is_list_changed: false,
            tombstones: Tombstones::default(),
            fleet: FleetLevels::default(),
            shared_headroom: Headroom::default(),
            expected_shared_floor: None,
            num_buffered: 0,
            shared_num_buffered: Arc::default(),
            shared_num_polls: Arc::default(),
            rotation: 0,
            next_refill_at: Instant::now(),
            stats,
        }
    }

    /// # Returns
    ///
    /// The number of buffered regular tasks, updated by the core as it runs.
    pub(super) fn shared_num_buffered(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.shared_num_buffered)
    }

    /// # Returns
    ///
    /// The number of storage polls, to be updated by whoever sends them.
    pub(super) fn shared_num_polls(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.shared_num_polls)
    }

    /// Runs the scheduling loop until the cancellation token is triggered.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::run_on_events`]'s errors.
    /// * [`Self::run_on_ticks`]'s errors.
    pub(super) async fn run(
        self,
        inbound_receiver: mpsc::Receiver<Result<InboundUpdate, SchedulerError>>,
        reschedule_queue_reader: mpsc::UnboundedReceiver<TaskAssignment>,
        cancellation_token: CancellationToken,
        fallback_tick: Option<Duration>,
    ) -> Result<(), SchedulerError> {
        if self.config.ablation.event_driven_refill {
            self.run_on_events(
                inbound_receiver,
                reschedule_queue_reader,
                cancellation_token,
                fallback_tick,
            )
            .await
        } else {
            self.run_on_ticks(
                inbound_receiver,
                reschedule_queue_reader,
                cancellation_token,
            )
            .await
        }
    }

    /// Applies the given events and refills the dispatch queue.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::apply`]'s errors.
    pub(super) fn pass(&mut self, events: Vec<Event>) -> Result<(), SchedulerError> {
        self.observe_depth();
        if !events.is_empty() {
            // Applying a large batch must not let the queue run dry.
            self.refill();
            for event in events {
                self.apply(event)?;
            }
        }
        self.refill();
        self.tombstones.expire(Duration::from_secs(
            self.config.finalizing_job_expiration_timeout_sec,
        ));

        self.stats.num_passes += 1;
        if self.stats.is_due() {
            self.report_stats();
        }
        Ok(())
    }

    /// Stops scheduling the regular tasks of a job.
    pub(super) fn close_job(&mut self, job_id: JobId, phase: Phase) {
        self.tombstones.raise(job_id, phase);
        let Some(key) = self.job_keys.shard_mut(job_id).remove(&job_id) else {
            return;
        };
        let job = &mut self.jobs[key];
        let group = &mut self.groups[job.group_index];
        let num_dropped = job.drop_buffered();
        group.num_buffered -= num_dropped;
        group.is_floor_expected = false;
        self.expected_shared_floor = None;
        self.num_buffered -= num_dropped;
        if !self.config.ablation.reorderable_queue {
            return;
        }

        job.lane.is_closed.store(true, Ordering::SeqCst);
        job.lane.refill_below.store(0, Ordering::SeqCst);
        // Take back what is queued as an ordinary consumer of this one lane would: one claim per
        // assignment. Whatever has no free claim left is dropped by the request that holds it.
        loop {
            let is_shared = self.queue.take_shared(&group.queue, 1) == 1;
            if !is_shared && group.queue.reserved.forget_permits(1) == 0 {
                break;
            }
            if job.lane.queue.pop().is_none() {
                if is_shared {
                    self.queue.add_shared(&group.queue, 1);
                } else {
                    group.queue.reserved.add_permits(1);
                }
                break;
            }
        }
    }

    /// Runs one pass per event, wakeup, or `fallback_tick`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::pass`]'s errors.
    /// * [`received_update`]'s errors.
    async fn run_on_events(
        mut self,
        mut inbound_receiver: mpsc::Receiver<Result<InboundUpdate, SchedulerError>>,
        mut reschedule_queue_reader: mpsc::UnboundedReceiver<TaskAssignment>,
        cancellation_token: CancellationToken,
        fallback_tick: Option<Duration>,
    ) -> Result<(), SchedulerError> {
        let signal = self.queue.signal().clone();
        let idle_timeout = match (fallback_tick, self.stats.interval()) {
            (Some(tick), Some(interval)) => Some(tick.min(interval)),
            (tick, _) => tick,
        };
        let mut is_reschedule_queue_open = true;
        let mut events = Vec::new();
        loop {
            self.pass(std::mem::take(&mut events))?;
            consume_budget().await;
            let mut assignments = Vec::new();
            select! {
                biased;
                () = cancellation_token.cancelled() => {
                    tracing::info!("Adaptive round-robin scheduler cancelled. Shutting down.");
                    return Ok(());
                }
                received = inbound_receiver.recv() => {
                    events.push(Event::Inbound(received_update(received)?));
                }
                received = reschedule_queue_reader.recv(), if is_reschedule_queue_open => {
                    is_reschedule_queue_open = received.is_some();
                    assignments.extend(received);
                }
                () = signal.notified() => {}
                () = sleep_or_wait_forever(idle_timeout) => {}
            }
            // A steady stream of updates must not hold up what has to be rescheduled.
            drain_reschedule_queue(&mut reschedule_queue_reader, &mut assignments);
            if !assignments.is_empty() {
                events.push(Event::Rescheduled(assignments));
            }
        }
    }

    /// Runs one pass per tick, which applies all the events received since the last one.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::pass`]'s errors.
    /// * [`received_update`]'s errors.
    async fn run_on_ticks(
        mut self,
        mut inbound_receiver: mpsc::Receiver<Result<InboundUpdate, SchedulerError>>,
        mut reschedule_queue_reader: mpsc::UnboundedReceiver<TaskAssignment>,
        cancellation_token: CancellationToken,
    ) -> Result<(), SchedulerError> {
        let mut ticks = tokio::time::interval(Duration::from_millis(
            self.config.ablation.tick_interval_ms.get(),
        ));
        ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            select! {
                biased;
                () = cancellation_token.cancelled() => {
                    tracing::info!("Adaptive round-robin scheduler cancelled. Shutting down.");
                    return Ok(());
                }
                _ = ticks.tick() => {}
            }
            let mut events = Vec::new();
            loop {
                match inbound_receiver.try_recv() {
                    Ok(received) => {
                        events.push(Event::Inbound(received_update(Some(received))?));
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        received_update(None)?;
                    }
                }
            }
            let mut assignments = Vec::new();
            drain_reschedule_queue(&mut reschedule_queue_reader, &mut assignments);
            if !assignments.is_empty() {
                events.push(Event::Rescheduled(assignments));
            }
            self.pass(events)?;
        }
    }

    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::apply_inbound_update`]'s errors.
    fn apply(&mut self, event: Event) -> Result<(), SchedulerError> {
        match event {
            Event::Inbound(update) => self.apply_inbound_update(update),
            Event::Rescheduled(assignments) => {
                self.apply_rescheduled_assignments(assignments);
                Ok(())
            }
        }
    }

    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::apply_session_bump`]'s errors.
    fn apply_inbound_update(&mut self, update: InboundUpdate) -> Result<(), SchedulerError> {
        match update.session_id.cmp(&self.session_tracker.current()) {
            CmpOrdering::Less => return Ok(()),
            CmpOrdering::Equal => {}
            CmpOrdering::Greater => self.apply_session_bump(update.session_id)?,
        }

        if self.config.ablation.propagate_termination {
            for job_id in update.terminated_job_ids {
                self.close_job(job_id, Phase::Terminated);
                self.refill_if_signalled();
            }
        }

        let mut finalizations = update.finalizations;
        finalizations.sort_by_key(|entry| Phase::of_task(entry.task_id));
        let mut applied = HashSet::new();
        for entry in finalizations {
            if applied.insert((entry.job_id, entry.task_id)) {
                self.finalize_job(entry.resource_group_id, entry.job_id, entry.task_id);
                self.refill_if_signalled();
            }
        }

        for batch in update.ready {
            self.buffer_tasks(batch.resource_group_id, batch.job_id, &batch.task_indices);
            self.refill_if_signalled();
        }
        Ok(())
    }

    fn apply_rescheduled_assignments(&mut self, assignments: Vec<TaskAssignment>) {
        for assignment in assignments {
            if assignment.session_id != self.session_tracker.current() {
                continue;
            }
            match assignment.task_id {
                TaskId::Index(task_index) => self.buffer_tasks(
                    assignment.resource_group_id,
                    assignment.job_id,
                    &[task_index],
                ),
                TaskId::Commit | TaskId::Cleanup => self.finalize_job(
                    assignment.resource_group_id,
                    assignment.job_id,
                    assignment.task_id,
                ),
            }
            self.refill_if_signalled();
        }
    }

    /// Discards everything buffered or queued in a session older than `new_session_id`.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`SchedulerError::InvalidSessionId`] if `new_session_id` does not advance the tracked
    ///   session.
    fn apply_session_bump(&mut self, new_session_id: SessionId) -> Result<(), SchedulerError> {
        let previous_session_id = self.session_tracker.current();
        if !self.session_tracker.try_advance(new_session_id) {
            tracing::error!(
                from = previous_session_id,
                to = new_session_id,
                "Storage reported a session no newer than the tracked one."
            );
            return Err(SchedulerError::InvalidSessionId(new_session_id));
        }
        tracing::info!(
            from = previous_session_id,
            to = new_session_id,
            num_resource_groups = self.groups.len(),
            num_jobs = self.jobs.len(),
            "Storage session bumped. Flushing the core."
        );

        self.queue
            .reset(self.groups.iter().map(|group| &*group.queue));
        self.jobs.clear();
        self.job_keys.clear();
        self.groups.clear();
        self.group_indices.clear();
        self.listed.clear();
        self.is_list_changed = false;
        self.tombstones.clear();
        self.num_buffered = 0;
        self.expected_shared_floor = None;
        Ok(())
    }

    /// Closes a job whose commit or cleanup task is ready and queues that task.
    fn finalize_job(&mut self, rg_id: ResourceGroupId, job_id: JobId, task_id: TaskId) {
        let Some(phase) = Phase::of_task(task_id) else {
            return;
        };
        if Some(phase) < self.tombstones.hit(job_id) {
            return;
        }
        self.close_job(job_id, phase);

        let group_index = self.get_or_create_group(rg_id);
        self.list_group(group_index);
        let group = &self.groups[group_index];
        group.queue.finalizations.push(TaskAssignment {
            id: self.id_issuer.next(),
            resource_group_id: rg_id,
            job_id,
            task_id,
            session_id: self.session_tracker.current(),
        });
        self.queue.add_shared(&group.queue, 1);
        self.stats.num_published += 1;
    }

    fn buffer_tasks(&mut self, rg_id: ResourceGroupId, job_id: JobId, task_indices: &[TaskIndex]) {
        if self.tombstones.hit(job_id).is_some() {
            return;
        }
        let key = if let Some(key) = self.job_keys.shard(job_id).get(&job_id) {
            *key
        } else {
            let group_index = self.get_or_create_group(rg_id);
            let group = &mut self.groups[group_index];
            let lane = if self.config.ablation.reorderable_queue {
                Arc::default()
            } else {
                group.queue.single_lane()
            };
            let key = self.jobs.insert(Job::new(job_id, group_index, lane));
            group.pending.push_back(key);
            self.job_keys.shard_mut(job_id).insert(job_id, key);
            key
        };

        let job = &mut self.jobs[key];
        let group_index = job.group_index;
        let num_added = job.buffer(task_indices);
        self.groups[group_index].num_buffered += num_added;
        self.num_buffered += num_added;
        self.list_group(group_index);
    }

    fn get_or_create_group(&mut self, rg_id: ResourceGroupId) -> usize {
        if let Some(group_index) = self.group_indices.get(&rg_id) {
            return *group_index;
        }
        let group_index = self.groups.len();
        self.groups.push(Group::new(
            rg_id,
            self.queue.group(rg_id),
            self.fleet.pinned_level(rg_id),
        ));
        self.group_indices.insert(rg_id, group_index);
        group_index
    }

    fn list_group(&mut self, group_index: usize) {
        let group = &mut self.groups[group_index];
        if !group.is_listed {
            group.is_listed = true;
            group.is_floor_expected = false;
            self.listed.push(group_index);
            self.is_list_changed = true;
        }
    }

    fn refill_if_signalled(&mut self) {
        if !self.queue.signal().is_armed() && self.next_refill_at <= Instant::now() {
            self.observe_depth();
            self.refill();
        }
    }

    /// Fills the dispatch queue up to its target and arms the signal that starts the next refill.
    fn refill(&mut self) {
        let started_at = Instant::now();
        self.promote_jobs();
        self.sync_listed_groups();
        let mut is_fleet_changed = false;
        loop {
            let version = self.fleet_tracker.version();
            if self.fleet.version != Some(version) {
                is_fleet_changed = true;
                self.update_fleet_levels(version);
            }
            self.write_refill_levels();
            self.queue.signal().set_has_work(!self.listed.is_empty());
            // Everything sampled below is sampled after arming, so that a change that is missed
            // here wakes the core again.
            self.queue.signal().arm();
            if self.fleet_tracker.version() == version {
                break;
            }
        }
        self.sample_margin(is_fleet_changed);

        let num_general_waiting = self.queue.num_general_waiting();
        self.rebalance_claims();
        // Moving claims changes how much the shared part has to make up for.
        self.write_shared_refill_level();
        self.publish_backlog(num_general_waiting);
        self.release_dry_reserves();
        if self.num_buffered == 0 {
            self.release_reserved(num_general_waiting);
        }
        self.queue.cover_shared_with_hints();
        // A request that took a claim before the level was raised has not compared with it.
        if self.queue.num_shared() < self.write_shared_refill_level() {
            self.queue.signal().raise();
        }

        self.retire_jobs_and_groups();
        self.sync_listed_groups();
        self.queue.signal().set_has_work(!self.listed.is_empty());
        self.expect_floors();
        self.shared_num_buffered
            .store(self.num_buffered, Ordering::Relaxed);
        self.next_refill_at = Instant::now() + started_at.elapsed().max(MIN_REFILL_INTERVAL);
    }

    /// Compares how far the queue has been emptied since the last pass with the levels it was filled
    /// to.
    fn observe_depth(&mut self) {
        let ablation = &self.config.ablation;
        if !ablation.adaptive_headroom
            || ablation.fixed_queue_capacity.is_some()
            || self.num_buffered == 0
        {
            return;
        }
        self.shared_headroom
            .observe(self.fleet.shared_level, self.queue.num_shared());
        for group_index in &self.listed {
            let group = &mut self.groups[*group_index];
            if group.num_buffered > 0 {
                let num_reserved = group.num_reserved();
                group.headroom.observe(group.level, num_reserved);
            }
        }
    }

    const fn shared_level(&self) -> Level {
        self.shared_headroom.raise(self.fleet.shared_level)
    }

    /// Moves pending jobs into the rotation of their group while there is room, but only a few at a
    /// time if there are many groups. Jobs beyond that are only promoted by [`Self::publish`].
    fn promote_jobs(&mut self) {
        let capacity = self.config.active_job_list_capacity.get();
        let group_share = capacity.div_ceil(self.num_backlogged_groups().max(1));
        for group_index in &self.listed {
            let group = &mut self.groups[*group_index];
            if group.pending.is_empty() {
                continue;
            }
            let mut num_backlogged = group
                .active
                .iter()
                .filter(|key| self.jobs[**key].num_buffered() > 0)
                .count();
            let num_lanes = group.active.len();
            let max_promoted = if num_lanes - num_backlogged < group_share {
                group_share
            } else {
                0
            };
            while num_backlogged < capacity
                && group.active.len() - num_lanes < max_promoted
                && group.promote_next(&mut self.jobs).is_some()
            {
                num_backlogged += 1;
            }
            if self.config.ablation.reorderable_queue && group.active.len() != num_lanes {
                sync_lanes(&self.jobs, group);
            }
        }
    }

    fn sync_listed_groups(&mut self) {
        if std::mem::take(&mut self.is_list_changed) {
            self.queue.set_groups(
                self.listed
                    .iter()
                    .map(|group_index| Arc::clone(&self.groups[*group_index].queue))
                    .collect(),
            );
        }
    }

    fn update_fleet_levels(&mut self, version: usize) {
        self.fleet = FleetLevels::new(version, &self.fleet_tracker, &self.config);
        for group in &mut self.groups {
            group.level = self.fleet.pinned_level(group.rg_id);
        }
    }

    /// Updates the depths below which a request wakes the core, along with each lane's share.
    fn write_refill_levels(&mut self) {
        let num_backlogged = self.num_backlogged_groups();
        let shared_share = self.shared_level().target.div_ceil(num_backlogged.max(1));
        for group_index in &self.listed {
            let group = &mut self.groups[*group_index];
            group.queue.reserved_refill_below.store(
                if group.num_buffered > 0 {
                    group.raised_level().trigger
                } else {
                    0
                },
                Ordering::SeqCst,
            );
            if !self.config.ablation.reorderable_queue {
                continue;
            }

            let num_active = group
                .active
                .iter()
                .filter(|key| self.jobs[**key].num_buffered() > 0)
                .count();
            group.lane_share = if num_active == 0 {
                0
            } else {
                (group.raised_level().target.saturating_add(shared_share))
                    .div_ceil(num_active)
                    .max(MIN_LANE_DEPTH)
            };
            for key in &group.active {
                let job = &self.jobs[*key];
                let refill_below = if job.num_buffered() > 0 {
                    group.lane_share.div_ceil(2)
                } else {
                    0
                };
                job.lane.refill_below.store(refill_below, Ordering::SeqCst);
            }
        }
        self.write_shared_refill_level();
    }

    /// # Returns
    ///
    /// The written level.
    fn write_shared_refill_level(&self) -> usize {
        let level = if self.num_buffered == 0 {
            0
        } else {
            self.shared_level()
                .trigger
                .saturating_add(self.pinned_shortfall(|level| level.trigger))
        };
        self.queue.set_shared_refill_below(level);
        level
    }

    /// # Returns
    ///
    /// The part of the given level of all pinned executors that their own groups cannot fill, and
    /// that is therefore queued for general executors instead.
    fn pinned_shortfall<Member: Fn(&Level) -> usize>(&self, member: Member) -> usize {
        if self.fleet.num_general == 0 {
            return 0;
        }
        let num_filled: usize = self
            .listed
            .iter()
            .map(|group_index| {
                let group = &self.groups[*group_index];
                member(&group.level).min(group.num_reserved() + group.num_buffered)
            })
            .sum();
        member(&self.fleet.pinned_total).saturating_sub(num_filled)
    }

    /// Moves claims between the reserved and the shared part of each group.
    fn rebalance_claims(&mut self) {
        for group_index in &self.listed {
            let group = &mut self.groups[*group_index];
            let num_waiting = group.queue.num_pinned_waiting.load(Ordering::SeqCst);
            let max_reserved = group.raised_level().target.saturating_add(num_waiting);
            group.wanted_reserved = if group.num_buffered > 0 {
                max_reserved
            } else {
                num_waiting
            };

            let num_missing = group.wanted_reserved.saturating_sub(group.num_reserved());
            let num_moved = self.queue.take_shared(&group.queue, num_missing);
            if num_moved > 0 {
                group.queue.reserved.add_permits(num_moved);
            }
            self.queue.share_reserved_above(&group.queue, max_reserved);
        }
    }

    /// Gives general executors what is set aside in groups with nothing buffered, except for the
    /// requests that already wait for it.
    fn release_dry_reserves(&self) {
        if self.fleet.num_general == 0 {
            return;
        }
        for group_index in &self.listed {
            let group = &self.groups[*group_index];
            if group.num_buffered == 0 {
                let num_waiting = group.queue.num_pinned_waiting.load(Ordering::SeqCst);
                self.queue.share_reserved_above(&group.queue, num_waiting);
            }
        }
    }

    fn publish_backlog(&mut self, num_general_waiting: usize) {
        let mut backlogged: Vec<usize> = self
            .listed
            .iter()
            .copied()
            .filter(|group_index| self.groups[*group_index].num_buffered > 0)
            .collect();
        if backlogged.is_empty() {
            return;
        }
        backlogged.sort_unstable();
        let num_backlogged = backlogged.len();
        backlogged.rotate_left(self.rotation % num_backlogged);
        self.rotation = self.rotation.wrapping_add(1);

        let shared_target = self
            .shared_level()
            .target
            .saturating_add(num_general_waiting)
            .saturating_add(self.pinned_shortfall(|level| level.target));
        for group_index in &backlogged {
            let group = &self.groups[*group_index];
            let num_reserved = group.wanted_reserved.saturating_sub(group.num_reserved());
            let num_shared = shared_target
                .div_ceil(num_backlogged)
                .saturating_sub(group.num_shared());
            self.publish(
                *group_index,
                group.lane_share,
                num_reserved.saturating_add(num_shared),
                num_reserved,
            );
        }
        for group_index in &backlogged {
            let num_missing = shared_target.saturating_sub(self.queue.num_shared());
            if num_missing == 0 {
                break;
            }
            self.publish(*group_index, 0, num_missing, 0);
        }
    }

    /// Queues buffered tasks of a group: first up to `lane_share` per job, then one per job in turn
    /// until `min_tasks` are queued, for which pending jobs are promoted if the active ones run dry.
    fn publish(
        &mut self,
        group_index: usize,
        lane_share: usize,
        min_tasks: usize,
        max_reserved: usize,
    ) {
        let group = &mut self.groups[group_index];
        let rg_id = group.rg_id;
        let session_id = self.session_tracker.current();
        let queue_next = |job: &mut Job| -> bool {
            let Some(task_index) = job.pop_buffered() else {
                return false;
            };
            job.lane.queue.push(TaskAssignment {
                id: self.id_issuer.next(),
                resource_group_id: rg_id,
                job_id: job.id,
                task_id: TaskId::Index(task_index),
                session_id,
            });
            true
        };

        let mut backlogged = Vec::with_capacity(group.active.len());
        let mut num_published = 0;
        for key in &group.active {
            let job = &mut self.jobs[*key];
            if job.num_buffered() == 0 {
                continue;
            }
            for _ in job.lane.queue.len()..lane_share {
                if !queue_next(job) {
                    break;
                }
                num_published += 1;
            }
            if job.num_buffered() > 0 {
                backlogged.push(*key);
            }
        }

        let num_lanes = group.active.len();
        let mut next_job = group.next_job;
        while num_published < min_tasks {
            if backlogged.is_empty() {
                let Some(key) = group.promote_next(&mut self.jobs) else {
                    break;
                };
                backlogged.push(key);
            }
            next_job %= backlogged.len();
            let job = &mut self.jobs[backlogged[next_job]];
            if queue_next(job) {
                num_published += 1;
            }
            if job.num_buffered() == 0 {
                backlogged.remove(next_job);
            } else {
                next_job += 1;
            }
        }

        if self.config.ablation.reorderable_queue && group.active.len() != num_lanes {
            sync_lanes(&self.jobs, group);
        }
        group.next_job = next_job;
        group.num_buffered -= num_published;
        self.num_buffered -= num_published;
        self.stats.num_published += u64::try_from(num_published).unwrap_or(u64::MAX);

        // A claim may only be added once its assignment is queued.
        let num_reserved = num_published.min(max_reserved);
        if num_reserved > 0 {
            group.queue.reserved.add_permits(num_reserved);
        }
        self.queue
            .add_shared(&group.queue, num_published - num_reserved);
        self.queue.cover_shared_with_hints();
    }

    /// Gives general requests what is set aside for pinned ones, as far as they wait for it.
    fn release_reserved(&self, num_general_waiting: usize) {
        for group_index in &self.listed {
            let num_missing = num_general_waiting.saturating_sub(self.queue.num_shared());
            if num_missing == 0 {
                break;
            }
            let group = &self.groups[*group_index];
            let num_released = group.queue.reserved.forget_permits(num_missing);
            self.queue.add_shared(&group.queue, num_released);
        }
    }

    /// Removes jobs and groups that have nothing left, and resets the levels of those that have
    /// nothing buffered.
    fn retire_jobs_and_groups(&mut self) {
        let num_listed = self.listed.len();
        let Self {
            jobs,
            job_keys,
            groups,
            listed,
            config,
            ..
        } = self;
        listed.retain(|group_index| {
            let group = &mut groups[*group_index];
            let num_active = group.active.len();
            group.active.retain(|key| {
                let job = &jobs[*key];
                if job.num_buffered() > 0 {
                    return true;
                }
                if config.ablation.reorderable_queue {
                    job.lane.refill_below.store(0, Ordering::SeqCst);
                    if !job.lane.queue.is_empty() {
                        return true;
                    }
                }
                let job_keys = job_keys.shard_mut(job.id);
                if job_keys.get(&job.id) == Some(key) {
                    job_keys.remove(&job.id);
                }
                jobs.remove(*key);
                false
            });
            if config.ablation.reorderable_queue && group.active.len() != num_active {
                sync_lanes(jobs, group);
            }

            if group.num_buffered > 0 {
                return true;
            }
            group.queue.reserved_refill_below.store(0, Ordering::SeqCst);
            group.is_listed = group.queue.num_claims() > 0 || group.queue.num_items() > 0;
            group.is_listed
        });
        self.is_list_changed |= self.listed.len() != num_listed;
        if self.num_buffered == 0 {
            self.queue.set_shared_refill_below(0);
        }
    }

    fn num_backlogged_groups(&self) -> usize {
        self.listed
            .iter()
            .filter(|group_index| self.groups[**group_index].num_buffered > 0)
            .count()
    }

    fn depth(&self) -> usize {
        self.queue.num_shared()
            + self
                .listed
                .iter()
                .map(|group_index| self.groups[*group_index].num_reserved())
                .sum::<usize>()
    }

    /// Records the depths that the next refill must not find undercut. Only what still has buffered
    /// tasks was filled to its target.
    fn expect_floors(&mut self) {
        self.expected_shared_floor = (self.num_buffered > 0 && self.fleet.num_general > 0)
            .then(|| self.fleet.shared_level.floor + self.pinned_shortfall(|level| level.floor));
        for group_index in &self.listed {
            let group = &mut self.groups[*group_index];
            group.is_floor_expected = group.num_buffered > 0 && group.level.floor > 0;
        }
    }

    /// Samples the lowest margin of the shared part and of every reserve over its floor.
    fn sample_margin(&mut self, is_fleet_changed: bool) {
        if self.num_buffered == 0 {
            return;
        }
        let reserve_margins = self
            .listed
            .iter()
            .map(|group_index| &self.groups[*group_index])
            .filter(|group| group.is_floor_expected)
            .map(|group| margin_of(group.num_reserved(), group.level.floor));
        let min_margin = self
            .expected_shared_floor
            .map(|floor| margin_of(self.queue.num_shared(), floor))
            .into_iter()
            .chain(reserve_margins)
            .min()
            .filter(|_| !is_fleet_changed);
        self.stats.margin.sample(min_margin);
    }

    fn report_stats(&mut self) {
        let totals = Totals {
            wakeups: self.queue.signal().num_wakeups(),
            dead_skipped: self.queue.num_dead_skipped(),
            empty_scans: self.queue.num_empty_scans(),
            polls: self.shared_num_polls.load(Ordering::Relaxed),
        };
        let gauges = Gauges {
            num_general_executors: self.fleet.num_general,
            num_pinned_executors: self.fleet.num_pinned,
            floor: self.fleet.floor(),
            depth: self.depth(),
        };
        self.stats.report(totals, gauges);
    }
}

/// The smallest number of assignments a job with enough buffered tasks keeps queued.
const MIN_LANE_DEPTH: usize = 2;

const MIN_REFILL_INTERVAL: Duration = Duration::from_micros(200);

const MAX_RESERVED_JOBS: usize = 1_048_576;

/// The number of rescheduled assignments applied by one pass.
const MAX_RESCHEDULED_PER_PASS: usize = 8_192;

/// The queue levels derived from the connected fleet.
#[derive(Debug, Default)]
struct FleetLevels {
    version: Option<usize>,

    /// The number of executors that count as general, which includes the pinned ones if nothing is
    /// reserved for them.
    num_general: usize,

    num_pinned: usize,
    shared_level: Level,
    pinned_levels: HashMap<ResourceGroupId, Level>,
    pinned_total: Level,
}

impl FleetLevels {
    fn new(version: usize, tracker: &FleetTracker, config: &AdaptiveRoundRobinConfig) -> Self {
        let FleetSnapshot {
            mut num_general,
            mut num_pinned,
        } = tracker.snapshot();
        let ablation = &config.ablation;
        if !ablation.reserve_for_pinned || ablation.fixed_queue_capacity.is_some() {
            num_general += num_pinned.drain().map(|(_, count)| count).sum::<usize>();
        }
        let pinned_levels: HashMap<ResourceGroupId, Level> = num_pinned
            .iter()
            .map(|(rg_id, count)| {
                (
                    *rg_id,
                    Level::new(*count, config.dispatch_queue_floor_factor),
                )
            })
            .collect();
        Self {
            version: Some(version),
            num_general,
            num_pinned: num_pinned.values().sum(),
            shared_level: ablation.fixed_queue_capacity.map_or_else(
                || Level::new(num_general, config.dispatch_queue_floor_factor),
                |capacity| Level::fixed(capacity.get()),
            ),
            pinned_total: pinned_levels
                .values()
                .copied()
                .fold(Level::default(), Level::plus),
            pinned_levels,
        }
    }

    fn pinned_level(&self, rg_id: ResourceGroupId) -> Level {
        self.pinned_levels.get(&rg_id).copied().unwrap_or_default()
    }

    const fn floor(&self) -> usize {
        self.shared_level.plus(self.pinned_total).floor
    }
}

/// Replaces the lanes of a group by those of its active jobs.
fn sync_lanes(jobs: &SlotMap<JobKey, Job>, group: &Group) {
    let lanes: Vec<Arc<JobLane>> = group
        .active
        .iter()
        .map(|key| Arc::clone(&jobs[*key].lane))
        .collect();
    group.queue.set_lanes(lanes);
}

fn margin_of(depth: usize, floor: usize) -> i64 {
    let to_i64 = |value: usize| -> i64 { i64::try_from(value).unwrap_or(i64::MAX) };
    to_i64(depth) - to_i64(floor)
}

fn drain_reschedule_queue(
    reschedule_queue_reader: &mut mpsc::UnboundedReceiver<TaskAssignment>,
    assignments: &mut Vec<TaskAssignment>,
) {
    while assignments.len() < MAX_RESCHEDULED_PER_PASS
        && let Ok(assignment) = reschedule_queue_reader.try_recv()
    {
        assignments.push(assignment);
    }
}

/// # Returns
///
/// The update received from the inbound link on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`SchedulerError::Internal`] if the inbound link is gone.
///
/// ## Forwarded from values
///
/// * The error the inbound link stopped on.
fn received_update(
    received: Option<Result<InboundUpdate, SchedulerError>>,
) -> Result<InboundUpdate, SchedulerError> {
    received.unwrap_or_else(|| {
        Err(SchedulerError::Internal(
            "the inbound link stopped unexpectedly".to_owned(),
        ))
    })
}

async fn sleep_or_wait_forever(duration: Option<Duration>) {
    match duration {
        Some(duration) => tokio::time::sleep(duration).await,
        None => std::future::pending().await,
    }
}
