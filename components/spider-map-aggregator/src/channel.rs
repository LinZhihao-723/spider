use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

use crate::cache::{Cache, Drain};
use crate::config::{Config, PLACE};
use crate::job::JobCore;
use crate::region::Buf;

/// Rows that left a cache before the end of their job. It occupies one place of the channel.
pub struct Batch {
    pub cache: Arc<Cache>,
    data: Buf<u8>,
    rows: usize,
    read: usize,
    _place: OwnedSemaphorePermit,
    _own: OwnedSemaphorePermit,
}

impl Batch {
    pub fn push(&mut self, k: &[u8], n: i64) -> bool {
        if self.data.len() + 10 + k.len() > PLACE {
            return false;
        }
        self.data.extend_from_slice(&(k.len() as u16).to_le_bytes());
        self.data.extend_from_slice(&n.to_le_bytes());
        self.data.extend_from_slice(k);
        self.rows += 1;
        true
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn next(&mut self) -> Option<(&[u8], i64)> {
        if self.read == self.data.len() {
            return None;
        }
        let (k, n) = crate::map::pair(&self.data, self.read as u32);
        self.read += 10 + k.len();
        Some((k, n))
    }
    pub fn is_done(&self) -> bool {
        self.read == self.data.len()
    }
}

/// What was left in the caches of a job at its end.
pub struct Ended {
    pub core: Arc<JobCore>,
    pub maps: VecDeque<Drain>,
}

impl Ended {
    pub fn left(&self) -> usize {
        self.maps.iter().map(Drain::left).sum()
    }
}

#[derive(Default)]
struct BackJob {
    batches: VecDeque<Batch>,
    ended: Option<Ended>,
}

#[derive(Default)]
struct Queues {
    front: VecDeque<Ended>,
    /// Rows that are left in `front`.
    front_rows: usize,
    /// Jobs that wrote early take turns. A job whose unit the writer has isn't in here, but in
    /// `back`.
    turns: VecDeque<u64>,
    back: HashMap<u64, BackJob>,
    /// Ended jobs that never wrote early and are held. Held jobs that wrote early are in `back`, but
    /// not in `turns`.
    held: HashMap<u64, Ended>,
    fronts_in_a_row: usize,
    back_from: Option<Instant>,
}

pub enum Unit {
    Batch(Batch),
    Ended(Ended),
}

impl Unit {
    fn job(&self) -> u64 {
        match self {
            Self::Batch(b) => b.cache.core.id,
            Self::Ended(e) => e.core.id,
        }
    }
}

impl BackJob {
    fn put(&mut self, u: Unit) {
        match u {
            Unit::Batch(b) => self.batches.push_front(b),
            Unit::Ended(e) => self.ended = Some(e),
        }
    }
}

/// What the writer did with the unit of a job.
pub struct Used {
    pub job: u64,
    pub rest: Option<Unit>,
    /// Otherwise the job goes on in the next transaction.
    pub turn_is_over: bool,
}

pub enum Work {
    /// Rows of ended jobs that never wrote early.
    Front(Vec<Ended>),
    /// The next thing of each job that wrote early, one after the other.
    Back(Vec<Unit>),
    Nothing,
}

/// The way to the writer: places for batches, and two queues.
pub struct Channel {
    places: Arc<Semaphore>,
    queues: Mutex<Queues>,
    /// For the first writer, and for the others.
    notify: Notify,
    more: Notify,
    full: usize,
}

impl Channel {
    #[must_use]
    pub fn new(c: &Config) -> Self {
        Self {
            places: Arc::new(Semaphore::new((c.channel_bytes / PLACE).max(1))),
            queues: Mutex::default(),
            notify: Notify::new(),
            more: Notify::new(),
            full: c.most_rows(),
        }
    }

    fn batch(cache: &Arc<Cache>, own: OwnedSemaphorePermit, place: OwnedSemaphorePermit) -> Batch {
        Batch {
            cache: cache.clone(),
            data: Buf::new(cache.region(), PLACE),
            rows: 0,
            read: 0,
            _place: place,
            _own: own,
        }
    }

    pub fn try_reserve(&self, cache: &Arc<Cache>) -> Option<Batch> {
        let own = cache.unwritten.clone().try_acquire_owned().ok()?;
        let place = self.places.clone().try_acquire_owned().ok()?;
        Some(Self::batch(cache, own, place))
    }

    /// Waits for a place. `None` if the job is cancelled.
    pub async fn reserve(&self, cache: &Arc<Cache>) -> Option<Batch> {
        let wait = async {
            let own = cache.unwritten.clone().acquire_owned().await.ok()?;
            let place = self.places.clone().acquire_owned().await.ok()?;
            Some(Self::batch(cache, own, place))
        };
        tokio::select! {
            biased;
            () = cache.core.token.cancelled() => None,
            b = wait => b,
        }
    }

    pub fn free_places(&self) -> usize {
        self.places.available_permits()
    }

    /// Sends a batch into the place that it holds.
    pub fn send(&self, b: Batch) {
        let core = b.cache.core.clone();
        core.unstored.fetch_add(1, SeqCst);
        core.wrote_early.store(true, SeqCst);
        b.cache.wrote_early.store(true, SeqCst);
        self.back(core.id, &core, |j| j.batches.push_back(b));
    }

    pub fn end(&self, e: Ended) {
        let core = e.core.clone();
        if core.wrote_early.load(SeqCst) {
            self.back(core.id, &core, |j| j.ended = Some(e));
            return;
        }
        let mut q = self.queues.lock();
        if core.is_cancelled() {
            return;
        }
        if core.held.load(SeqCst) {
            q.held.insert(core.id, e);
            return;
        }
        q.front_rows += e.left();
        q.front.push_back(e);
        self.wake(q);
    }

    /// Hands on what [`Self::back`] and [`Self::end`] kept for a held job, and from now on
    /// everything at once.
    pub fn release(&self, core: &JobCore) {
        let mut q = self.queues.lock();
        if !core.held.swap(false, SeqCst) {
            return;
        }
        if q.back.contains_key(&core.id) {
            q.turns.push_back(core.id);
        }
        if let Some(e) = q.held.remove(&core.id) {
            q.front_rows += e.left();
            q.front.push_back(e);
        }
        self.wake(q);
    }

    /// Wakes the first writer, and another one if there is enough for it.
    fn wake(&self, q: parking_lot::MutexGuard<'_, Queues>) {
        let more = q.front_rows >= self.full;
        drop(q);
        self.notify.notify_one();
        if more {
            self.more.notify_one();
        }
    }

    fn back(&self, id: u64, core: &JobCore, f: impl FnOnce(&mut BackJob)) {
        let mut guard = self.queues.lock();
        // A cancel sets the flag first and then removes the job from the queues.
        if core.is_cancelled() {
            return;
        }
        let q = &mut *guard;
        let is_held = core.held.load(SeqCst);
        let j = q.back.entry(id).or_insert_with(|| {
            if !is_held {
                q.turns.push_back(id);
            }
            BackJob::default()
        });
        f(j);
        drop(guard);
        self.notify.notify_one();
    }

    /// Drops what waits for a job, after its flag was set.
    pub fn remove(&self, id: u64) {
        let mut q = self.queues.lock();
        let a = (q.back.remove(&id), q.held.remove(&id));
        q.turns.retain(|x| *x != id);
        let mut b = Vec::new();
        let mut i = 0;
        while i < q.front.len() {
            if q.front[i].core.id == id {
                let e = q.front.remove(i).unwrap();
                q.front_rows -= e.left();
                b.push(e);
            } else {
                i += 1;
            }
        }
        drop(q);
        drop((a, b));
    }

    /// Ended jobs for one transaction. Every job has at least one row.
    fn take_front(&self, mut q: parking_lot::MutexGuard<'_, Queues>, c: &Config) -> Work {
        let (mut jobs, mut rows) = (Vec::new(), 0);
        while rows < self.full {
            let Some(e) = q.front.pop_front() else { break };
            q.front_rows -= e.left();
            rows += e.left().min(c.rows_per_turn);
            jobs.push(e);
        }
        let more = q.front_rows >= self.full;
        drop(q);
        if more {
            self.more.notify_one();
        }
        Work::Front(jobs)
    }

    /// Waits for work of the first writer, at most until `idle`.
    pub async fn next(&self, c: &Config, idle: Duration) -> Work {
        let deadline = Instant::now() + idle;
        loop {
            let notified = self.notify.notified();
            let until = {
                let mut q = self.queues.lock();
                let now = Instant::now();
                let ready = !q.turns.is_empty() && q.back_from.is_none_or(|t| t <= now);
                if !q.front.is_empty() && !(ready && q.fronts_in_a_row >= 4) {
                    q.fronts_in_a_row += 1;
                    return self.take_front(q, c);
                }
                if ready {
                    q.fronts_in_a_row = 0;
                    let mut units = Vec::new();
                    // A turn has at least one row. A job with several batches gets several turns.
                    // `put_back` returns the jobs to the queue.
                    while units.len() < 64 {
                        let Some(id) = q.turns.pop_front() else { break };
                        let j = q.back.get_mut(&id).unwrap();
                        let u = j.batches.pop_front().map(Unit::Batch);
                        units.extend(u.or_else(|| j.ended.take().map(Unit::Ended)));
                    }
                    return Work::Back(units);
                }
                if q.turns.is_empty() { deadline } else { q.back_from.unwrap().min(deadline) }
            };
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep_until(until) => {
                    if until >= deadline {
                        return Work::Nothing;
                    }
                }
            }
        }
    }

    /// Waits for work of another writer, at most until `idle`.
    pub async fn next_front(&self, c: &Config, idle: Duration) -> Work {
        let deadline = Instant::now() + idle;
        loop {
            let notified = self.more.notified();
            {
                let q = self.queues.lock();
                if q.front_rows >= self.full {
                    return self.take_front(q, c);
                }
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return Work::Nothing;
            }
        }
    }

    /// Ends the turns of `Work::Back`. Jobs whose units weren't touched stay in front.
    pub fn put_back(&self, used: Vec<Used>, untouched: Vec<Unit>) {
        let mut cancelled = Vec::new();
        let mut guard = self.queues.lock();
        let q = &mut *guard;
        for u in untouched.into_iter().rev() {
            let id = u.job();
            if let Some(j) = q.back.get_mut(&id) {
                j.put(u);
                q.turns.push_front(id);
            } else {
                cancelled.push(u);
            }
        }
        for u in used {
            let Some(j) = q.back.get_mut(&u.job) else {
                cancelled.extend(u.rest);
                continue;
            };
            if let Some(r) = u.rest {
                j.put(r);
            }
            if j.batches.is_empty() && j.ended.is_none() {
                q.back.remove(&u.job);
            } else if u.turn_is_over {
                q.turns.push_back(u.job);
            } else {
                q.turns.push_front(u.job);
            }
        }
        drop(guard);
        drop(cancelled);
        self.notify.notify_one();
    }

    /// Gives back ended jobs that have rows left. Those that weren't touched stay in front.
    pub fn put_back_front(&self, used: Vec<Ended>, untouched: Vec<Ended>) {
        let mut cancelled = Vec::new();
        let mut q = self.queues.lock();
        for (e, first) in
            untouched.into_iter().rev().map(|e| (e, true)).chain(used.into_iter().map(|e| (e, false)))
        {
            if e.core.is_cancelled() {
                cancelled.push(e);
                continue;
            }
            q.front_rows += e.left();
            if first {
                q.front.push_front(e);
            } else {
                q.front.push_back(e);
            }
        }
        self.wake(q);
        drop(cancelled);
    }

    /// The back queue rests until `t`, for the limit of rows per second.
    pub fn rest_until(&self, t: Instant) {
        self.queues.lock().back_from = Some(t);
    }

    pub fn is_empty(&self) -> bool {
        let q = self.queues.lock();
        q.front.is_empty() && q.back.is_empty() && q.held.is_empty()
    }
}
