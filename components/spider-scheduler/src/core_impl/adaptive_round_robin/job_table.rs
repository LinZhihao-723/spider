//! The jobs and resource groups buffered by the adaptive round-robin scheduler core.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use slotmap::SlotMap;
use slotmap::new_key_type;
use spider_core::task::TaskIndex;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::TaskId;

use super::dispatch_queue::GroupQueue;
use super::dispatch_queue::JobLane;
use super::levels::Headroom;
use super::levels::Level;

new_key_type! {
    /// The key of a job in the job table.
    pub(super) struct JobKey;
}

/// A job with buffered or queued tasks.
#[derive(Debug)]
pub(super) struct Job {
    pub(super) id: JobId,
    pub(super) group_index: usize,
    pub(super) lane: Arc<JobLane>,
    tasks: VecDeque<TaskIndex>,
    buffered: TaskIndexSet,
}

impl Job {
    pub(super) fn new(id: JobId, group_index: usize, lane: Arc<JobLane>) -> Self {
        Self {
            id,
            group_index,
            lane,
            tasks: VecDeque::new(),
            buffered: TaskIndexSet::default(),
        }
    }

    pub(super) const fn num_buffered(&self) -> usize {
        self.tasks.len()
    }

    /// # Returns
    ///
    /// The number of tasks added, which excludes those already buffered.
    pub(super) fn buffer(&mut self, task_indices: &[TaskIndex]) -> usize {
        let num_buffered = self.tasks.len();
        for task_index in task_indices {
            if self.buffered.insert(*task_index) {
                self.tasks.push_back(*task_index);
            }
        }
        self.tasks.len() - num_buffered
    }

    pub(super) fn pop_buffered(&mut self) -> Option<TaskIndex> {
        let task_index = self.tasks.pop_front()?;
        self.buffered.remove(task_index);
        Some(task_index)
    }

    /// # Returns
    ///
    /// The number of buffered tasks dropped.
    pub(super) fn drop_buffered(&mut self) -> usize {
        self.buffered = TaskIndexSet::default();
        std::mem::take(&mut self.tasks).len()
    }
}

/// A resource group and its jobs.
#[derive(Debug)]
pub(super) struct Group {
    pub(super) rg_id: ResourceGroupId,
    pub(super) queue: Arc<GroupQueue>,
    pub(super) level: Level,
    pub(super) headroom: Headroom,
    pub(super) active: Vec<JobKey>,
    pub(super) pending: VecDeque<JobKey>,
    pub(super) num_buffered: usize,
    pub(super) is_listed: bool,

    /// Whether the last refill filled the reserved part.
    pub(super) is_floor_expected: bool,

    pub(super) lane_share: usize,
    pub(super) wanted_reserved: usize,
    pub(super) next_job: usize,
}

impl Group {
    pub(super) fn new(rg_id: ResourceGroupId, queue: Arc<GroupQueue>, level: Level) -> Self {
        Self {
            rg_id,
            queue,
            level,
            headroom: Headroom::default(),
            active: Vec::new(),
            pending: VecDeque::new(),
            num_buffered: 0,
            is_listed: false,
            is_floor_expected: false,
            lane_share: 0,
            wanted_reserved: 0,
            next_job: 0,
        }
    }

    /// Makes the next pending job active, and removes the jobs before it, which were closed while
    /// they were pending.
    ///
    /// # Returns
    ///
    /// The job made active, or `None` if no job with buffered tasks is pending.
    pub(super) fn promote_next(&mut self, jobs: &mut SlotMap<JobKey, Job>) -> Option<JobKey> {
        while let Some(key) = self.pending.pop_front() {
            if jobs[key].num_buffered() > 0 {
                self.active.push(key);
                return Some(key);
            }
            jobs.remove(key);
        }
        None
    }

    /// # Returns
    ///
    /// The level at which the reserved part is kept.
    pub(super) const fn raised_level(&self) -> Level {
        self.headroom.raise(self.level)
    }

    pub(super) fn num_reserved(&self) -> usize {
        self.queue.reserved.available_permits()
    }

    pub(super) fn num_shared(&self) -> usize {
        self.queue.num_shared.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
pub(super) struct JobMap<ValueType> {
    shards: Vec<HashMap<JobId, ValueType>>,
}

impl<ValueType> JobMap<ValueType> {
    pub(super) fn shard(&self, job_id: JobId) -> &HashMap<JobId, ValueType> {
        &self.shards[Self::shard_index(job_id)]
    }

    pub(super) fn shard_mut(&mut self, job_id: JobId) -> &mut HashMap<JobId, ValueType> {
        &mut self.shards[Self::shard_index(job_id)]
    }

    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    #[allow(clippy::cast_possible_truncation)]
    const fn shard_index(job_id: JobId) -> usize {
        job_id.get() as usize % NUM_JOB_MAP_SHARDS
    }
}

impl<ValueType> Default for JobMap<ValueType> {
    fn default() -> Self {
        Self {
            shards: std::iter::repeat_with(HashMap::new)
                .take(NUM_JOB_MAP_SHARDS)
                .collect(),
        }
    }
}

/// How far a job has gone past its regular tasks. Later phases compare greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::core_impl) enum Phase {
    CommitReady,
    CleanupReady,
    Terminated,
}

impl Phase {
    /// # Returns
    ///
    /// The phase a job is in once `task_id` is ready, or `None` for a regular task.
    pub(in crate::core_impl) const fn of_task(task_id: TaskId) -> Option<Self> {
        match task_id {
            TaskId::Index(_) => None,
            TaskId::Commit => Some(Self::CommitReady),
            TaskId::Cleanup => Some(Self::CleanupReady),
        }
    }
}

/// The phases of the jobs whose regular tasks must no longer be dispatched.
#[derive(Debug, Default)]
pub(in crate::core_impl) struct Tombstones {
    phases: JobMap<(Phase, Instant)>,
    expiry_queue: VecDeque<(JobId, Instant)>,
}

impl Tombstones {
    /// Raises the phase of a job to at least `phase`.
    pub(in crate::core_impl) fn raise(&mut self, job_id: JobId, phase: Phase) {
        let now = Instant::now();
        self.phases
            .shard_mut(job_id)
            .entry(job_id)
            .and_modify(|(current, last_hit)| {
                *current = phase.max(*current);
                *last_hit = now;
            })
            .or_insert_with(|| {
                self.expiry_queue.push_back((job_id, now));
                (phase, now)
            });
    }

    /// Looks up the phase of a job, which postpones the expiry of its tombstone.
    pub(in crate::core_impl) fn hit(&mut self, job_id: JobId) -> Option<Phase> {
        self.phases
            .shard_mut(job_id)
            .get_mut(&job_id)
            .map(|(phase, last_hit)| {
                *last_hit = Instant::now();
                *phase
            })
    }

    pub(in crate::core_impl) fn expire(&mut self, timeout: Duration) {
        while let Some((job_id, checked_at)) = self.expiry_queue.front().copied()
            && timeout <= checked_at.elapsed()
        {
            self.expiry_queue.pop_front();
            let Some((_, last_hit)) = self.phases.shard(job_id).get(&job_id).copied() else {
                continue;
            };
            if timeout <= last_hit.elapsed() {
                self.phases.shard_mut(job_id).remove(&job_id);
            } else {
                self.expiry_queue.push_back((job_id, last_hit));
            }
        }
    }

    pub(in crate::core_impl) fn clear(&mut self) {
        self.phases.clear();
        self.expiry_queue.clear();
    }
}

/// A set of task indices stored as bitmap words, so that growing it moves few entries even if it
/// holds a very large job.
#[derive(Debug, Default)]
pub(in crate::core_impl) struct TaskIndexSet {
    words: HashMap<usize, u64>,
}

impl TaskIndexSet {
    const NUM_BITS_PER_WORD: usize = 64;

    /// # Returns
    ///
    /// Whether the index was added, which is not the case if the set already contains it.
    pub(in crate::core_impl) fn insert(&mut self, task_index: TaskIndex) -> bool {
        let word = self
            .words
            .entry(task_index / Self::NUM_BITS_PER_WORD)
            .or_default();
        let bit = 1 << (task_index % Self::NUM_BITS_PER_WORD);
        let is_new = *word & bit == 0;
        *word |= bit;
        is_new
    }

    pub(in crate::core_impl) fn remove(&mut self, task_index: TaskIndex) {
        if let Entry::Occupied(mut word) = self.words.entry(task_index / Self::NUM_BITS_PER_WORD) {
            *word.get_mut() &= !(1 << (task_index % Self::NUM_BITS_PER_WORD));
            if *word.get() == 0 {
                word.remove();
            }
        }
    }
}

const NUM_JOB_MAP_SHARDS: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;

    const JOB_A: JobId = JobId::from(1);
    const JOB_B: JobId = JobId::from(2);

    #[test]
    fn task_index_set_tells_new_indices_from_known_ones() {
        const INDICES: [TaskIndex; 7] = [0, 63, 64, 65, 1_000_000, 1 << 40, TaskIndex::MAX];
        let mut set = TaskIndexSet::default();
        for _ in 0..2 {
            assert!(INDICES.iter().all(|task_index| set.insert(*task_index)));
            assert!(!INDICES.iter().any(|task_index| set.insert(*task_index)));
            set.remove(1);
            set.remove(64);
            assert!(!set.insert(65));
            assert!(set.insert(64));
            for task_index in INDICES {
                set.remove(task_index);
            }
            assert!(set.words.is_empty());
        }
    }

    #[test]
    fn phase_only_rises() {
        let mut tombstones = Tombstones::default();
        assert_eq!(tombstones.hit(JOB_A), None);
        tombstones.raise(JOB_A, Phase::CleanupReady);
        tombstones.raise(JOB_A, Phase::CommitReady);
        assert_eq!(tombstones.hit(JOB_A), Some(Phase::CleanupReady));
        tombstones.raise(JOB_A, Phase::Terminated);
        assert_eq!(tombstones.hit(JOB_A), Some(Phase::Terminated));
    }

    #[test]
    fn hit_postpones_the_expiry() {
        const TIMEOUT: Duration = Duration::from_millis(100);
        let mut tombstones = Tombstones::default();
        tombstones.raise(JOB_A, Phase::Terminated);
        tombstones.raise(JOB_B, Phase::Terminated);
        std::thread::sleep(TIMEOUT / 2);
        assert_eq!(tombstones.hit(JOB_A), Some(Phase::Terminated));
        std::thread::sleep(TIMEOUT * 6 / 10);
        tombstones.expire(TIMEOUT);
        assert!(tombstones.phases.shard(JOB_A).contains_key(&JOB_A));
        assert!(!tombstones.phases.shard(JOB_B).contains_key(&JOB_B));
        std::thread::sleep(TIMEOUT);
        tombstones.expire(TIMEOUT);
        assert!(tombstones.phases.shard(JOB_A).is_empty());
        assert!(tombstones.expiry_queue.is_empty());
    }
}
