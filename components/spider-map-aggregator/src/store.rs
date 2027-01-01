use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::SeqCst,
};
use std::sync::{Arc, OnceLock, Weak};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, RwLock};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio::task::JoinError;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::cache::{Cache, CacheKey, Drain, MapWork, Step};
use crate::channel::{Batch, Channel, Ended};
use crate::config::{Broken, Config};
use crate::db::{self, DbError};
use crate::deleter::{Cleaner, Deleter, Purge};
use crate::job::{JobCore, MapId};
use crate::map::{DecodedMap, decode_in};
use crate::metrics::{Metrics, add};
use crate::pool::Pool;
use crate::quota::{Quota, Taken};
use crate::region::{Buf, Region};
use crate::result::{MapResult, Outcome, compute};
use crate::writer::{Event, Writer};

const TRIM: Duration = Duration::from_millis(100);
/// How long a cache counts as one that needs memory, at least.
const ROUND: Duration = Duration::from_secs(1);
/// The bytes in caches above which the end of a job has a thread of its own.
const MUCH: usize = 256 << 10;

/// Memory is counted in units of 64 bytes, since a semaphore has 32 bits. Reports count twice.
fn units(bytes: usize) -> u32 {
    (2 * bytes).div_ceil(64) as u32
}

type Caches = Box<[Option<Arc<Cache>>]>;

/// What a job contributes to maps. Nobody waits while holding a lock of it.
pub struct JobMaps {
    pub core: Arc<JobCore>,
    /// The job's own maps, then those of its parent, and so on.
    pub maps: Vec<MapId>,
    /// One for each of `maps` that got pairs. `None` once the job doesn't run any more, so that
    /// their memory is free even if the job stays known.
    caches: RwLock<Option<Caches>>,
    /// For each of `maps`, what it leaves behind if nobody else adds to it.
    results: Vec<MapResult>,
    keeps_pairs: AtomicBool,
    outcomes: Mutex<Vec<(MapId, Outcome)>>,
    /// Tasks that haven't counted, and reports that aren't applied.
    pub open: AtomicU64,
    /// For a job that is limited.
    pub one_grant: Arc<Semaphore>,
    /// For its reports that wait for a part of `large`, so that they leave room for other jobs.
    waiting: Semaphore,
}

impl JobMaps {
    /// To be called before the last task is applied if other jobs will add to the maps of this one.
    /// Then all pairs are stored, whatever the results are.
    pub fn keep_pairs(&self) {
        self.keeps_pairs.store(true, SeqCst);
    }

    /// What maps left behind whose pairs were never stored. The pairs of all others are. Complete
    /// once the job is stored, and until [`Self::forget_outcomes`].
    pub fn outcomes(&self) -> Vec<(MapId, Outcome)> {
        self.outcomes.lock().clone()
    }

    /// To be called once the database has the outcomes, or if nobody needs them any more.
    pub fn forget_outcomes(&self) {
        *self.outcomes.lock() = Vec::new();
    }

    /// The memory of its caches.
    pub fn cache_bytes(&self) -> usize {
        self.caches.read().iter().flatten().flatten().map(|c| c.bytes()).sum()
    }

    fn take_caches(&self) -> impl Iterator<Item = Arc<Cache>> + use<> {
        let caches = self.caches.write().take();
        caches.into_iter().flatten().flatten()
    }
}

/// Why a report can't be prepared.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("no memory for the report at the moment")]
    Busy,
    #[error("{0}")]
    Rejected(String),
    #[error("the job was cancelled")]
    Cancelled,
    #[error("the store has stopped")]
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RaiseError {
    #[error("the sum of the absolute values reaches 2^63")]
    Overflow,
    #[error("the job doesn't take pairs any more")]
    Over,
}

/// What a report occupies: a part of the small quota, or of the memory for large ones.
pub(crate) struct Memory {
    _small: Option<Taken>,
    large: Vec<OwnedSemaphorePermit>,
}

impl Memory {
    pub fn large(large: Vec<OwnedSemaphorePermit>) -> Self {
        Self { _small: None, large }
    }
}

/// A decoded report that doesn't count yet.
pub struct Prepared {
    store: Arc<MapStore>,
    job: Arc<JobMaps>,
    frame: Buf<u8>,
    maps: Vec<DecodedMap>,
    memory: Memory,
}

/// A report whose sums count. Without [`Self::apply`], they are taken back when it is dropped.
#[must_use]
pub struct Raised(Option<Report>);

struct Report {
    store: Arc<MapStore>,
    job: Arc<JobMaps>,
    frame: Buf<u8>,
    maps: Vec<MapWork>,
    totals: Vec<u64>,
    next: usize,
    started: bool,
    memory: Memory,
}

/// The memory for maps, and the way of their pairs into the database.
pub struct MapStore {
    pub config: Arc<Config>,
    pub session: u64,
    pub pool: Arc<Pool>,
    pub channel: Arc<Channel>,
    pub metrics: Arc<Metrics>,
    small: Quota,
    large: Arc<Semaphore>,
    /// The part of `large` for jobs that are limited, and its size.
    limited: Arc<Semaphore>,
    most_limited: u32,
    /// For reports that wait for a part of `large`.
    waiting: Semaphore,
    pub(crate) stop: CancellationToken,
    tasks: TaskTracker,
    pub(crate) cleaner: Arc<Cleaner>,
    requests: mpsc::UnboundedSender<oneshot::Sender<usize>>,
    /// Until old rows are deleted.
    asked: Mutex<Option<mpsc::UnboundedReceiver<oneshot::Sender<usize>>>>,
    events: mpsc::UnboundedSender<Event>,
    fatal: OnceLock<String>,
    /// The jobs that may have caches.
    jobs: Mutex<Vec<Weak<JobMaps>>>,
}

/// Stops the store if the code that owns it panics.
struct Unwound(Arc<MapStore>);

impl Drop for Unwound {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail(&DbError::Corrupt("the map aggregator panicked".into()));
        }
    }
}

impl MapStore {
    /// Starts the writers of a session that holds the fence. The store ends with `shutdown`.
    ///
    /// # Errors
    ///
    /// Forwards the errors of the database.
    pub async fn start(
        mut config: Config,
        session: u64,
        fence_id: u64,
        shutdown: CancellationToken,
    ) -> Result<(Arc<Self>, mpsc::UnboundedReceiver<Event>), DbError> {
        config.fence_id = fence_id;
        let config = Arc::new(config);
        db::start_batches(&config, session).await?;
        let (events, inbox) = mpsc::unbounded_channel();
        let (requests, asked) = mpsc::unbounded_channel();
        let large = config.large_report_bytes / 64;
        let bytes = config.cache_bytes + config.channel_bytes + config.large_report_bytes;
        let region = Region::new(bytes);
        let s = Arc::new(Self {
            session,
            pool: Pool::in_region(config.cache_bytes, config.caches_at_once, region),
            channel: Arc::new(Channel::new(&config)),
            metrics: Arc::new(Metrics::default()),
            small: Quota::new(config.small_report_bytes, 2 * config.inline_bytes),
            large: Arc::new(Semaphore::new(large)),
            limited: Arc::new(Semaphore::new(large / 2)),
            most_limited: (large / 2) as u32,
            waiting: Semaphore::new(config.waiting_report_bytes / 64),
            stop: shutdown.child_token(),
            tasks: TaskTracker::new(),
            cleaner: Arc::default(),
            requests,
            asked: Mutex::new(Some(asked)),
            events,
            fatal: OnceLock::new(),
            jobs: Mutex::default(),
            config,
        });
        for number in 0..s.config.writers {
            let writer = Writer::new(
                s.config.clone(),
                s.channel.clone(),
                s.metrics.clone(),
                s.events.clone(),
                s.stop.clone(),
                s.cleaner.clone(),
                session,
                number,
            );
            s.spawn(writer.run());
        }
        let x = s.clone();
        s.spawn(async move {
            let mut every = tokio::time::interval(TRIM);
            every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            while x.stop.run_until_cancelled(every.tick()).await.is_some() {
                x.pool.region().trim();
            }
            Ok(())
        });
        let x = s.clone();
        s.spawn(async move {
            let mut every = tokio::time::interval(TRIM);
            every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut round = Instant::now();
            while x.stop.run_until_cancelled(every.tick()).await.is_some() {
                x.jobs.lock().retain(|j| j.strong_count() > 0);
                loop {
                    if round.elapsed() > ROUND {
                        x.pool.next_round();
                        round = Instant::now();
                    }
                    if x.stop.run_until_cancelled(x.give_back()).await != Some(true) {
                        break;
                    }
                }
            }
            Ok(())
        });
        Ok((s, inbox))
    }

    fn spawn(self: &Arc<Self>, f: impl Future<Output = Result<(), DbError>> + Send + 'static) {
        let unwound = Unwound(self.clone());
        self.tasks.spawn(async move {
            if let Err(e) = f.await {
                unwound.0.fail(&e);
            }
        });
    }

    /// Stops the store because of `e`. The owner gets [`Event::Fatal`].
    pub fn fail(&self, e: &DbError) {
        if !matches!(e, DbError::Stopped) && self.fatal.set(e.to_string()).is_ok() {
            let _ = self.events.send(Event::Fatal(e.to_string()));
        }
        self.stop.cancel();
    }

    pub fn fatal(&self) -> Option<&String> {
        self.fatal.get()
    }

    /// Stops the store and waits until nothing of it runs any more. What isn't stored is lost.
    pub async fn stop(&self) {
        self.stop.cancel();
        self.tasks.close();
        self.tasks.wait().await;
    }

    // ---- old rows

    /// Deletes what running jobs wrote before, and cleans from then on. Their tasks may only start
    /// after it. To be called once.
    ///
    /// # Errors
    ///
    /// * [`DbError::Stopped`] if the store stops before all is deleted.
    /// * [`DbError::Corrupt`] if it was called before.
    /// * Forwards the errors of the database.
    pub async fn purge(self: &Arc<Self>) -> Result<(), DbError> {
        let r = self.stop.run_until_cancelled(self.try_purge()).await;
        let r = r.unwrap_or(Err(DbError::Stopped));
        if let Err(e) = &r {
            self.fail(e);
        }
        r
    }

    async fn try_purge(self: &Arc<Self>) -> Result<(), DbError> {
        let mut deleter = self.deleter()?;
        let found = if self.config.is(Broken::OldRowsKept) {
            Vec::new()
        } else {
            db::rows_of_running_jobs(&self.config).await?
        };
        self.config.step("start:searched").await;
        let purge = found.into_iter().map(|(map, who)| Purge { map, who }).collect();
        if self.config.is(Broken::TasksBeforeDelete) {
            self.delete_and_clean(deleter, purge, |_| ());
            return Ok(());
        }
        deleter.purge(purge, |_| ()).await?;
        self.config.step("start:purged").await;
        self.delete_and_clean(deleter, Vec::new(), |_| ());
        Ok(())
    }

    /// Like [`Self::purge`], but the caller knows the rows and doesn't wait for them.
    pub(crate) fn purge_beside(
        self: &Arc<Self>,
        purge: Vec<Purge>,
        done: impl FnMut(Purge) + Send + 'static,
    ) -> Result<(), DbError> {
        self.delete_and_clean(self.deleter()?, purge, done);
        Ok(())
    }

    fn deleter(self: &Arc<Self>) -> Result<Deleter, DbError> {
        let asked = self.asked.lock().take();
        let asked = asked.ok_or_else(|| DbError::Corrupt("old rows are deleted twice".into()))?;
        Ok(Deleter::new(self.clone(), asked))
    }

    fn delete_and_clean(
        self: &Arc<Self>,
        mut deleter: Deleter,
        purge: Vec<Purge>,
        done: impl FnMut(Purge) + Send + 'static,
    ) {
        let stop = self.stop.clone();
        let all = async move {
            deleter.purge(purge, done).await?;
            deleter.run().await
        };
        self.spawn(async move {
            stop.run_until_cancelled(all).await.unwrap_or(Err(DbError::Stopped))
        });
    }

    /// To be called after the database knows that a job was cancelled or has failed, and after
    /// [`Self::cancel`].
    pub fn notify_cleaner(&self) {
        self.cleaner.look([None]);
    }

    /// Like [`Self::notify_cleaner`], if only the tree of the job `id` can have pairs that nobody
    /// needs any more.
    pub fn clean_tree_of(&self, id: u64) {
        self.cleaner.look([Some(id)]);
    }

    /// Runs the cleaner now. Returns the number of maps that it removed.
    pub async fn clean(&self) -> usize {
        let (a, b) = oneshot::channel();
        let _ = self.requests.send(a);
        self.stop.run_until_cancelled(b).await.map_or(0, |n| n.unwrap_or(0))
    }

    /// Moves a batch out of the cache that holds the most of those that have to give memory back.
    /// Returns whether there was one.
    async fn give_back(self: &Arc<Self>) -> bool {
        if !self.pool.is_short() {
            return false;
        }
        let jobs: Vec<_> = self.jobs.lock().iter().filter_map(Weak::upgrade).collect();
        let most = jobs
            .iter()
            .flat_map(|j| {
                let caches: Vec<_> = j.caches.read().iter().flatten().flatten().cloned().collect();
                caches.into_iter().map(move |c| (c.too_much(), c, j))
            })
            .filter(|x| x.0 > 0)
            .max_by_key(|x| x.0);
        let Some((_, cache, job)) = most else { return false };
        let Some(mut batch) = self.channel.reserve(&cache).await else { return false };
        // The job stays open until the batch counts as not stored.
        if job.open.fetch_update(SeqCst, SeqCst, |n| (n > 0).then_some(n + 1)).is_err() {
            return false;
        }
        cache.give_back(&mut batch, &self.metrics).await;
        let gave = batch.rows() > 0;
        if gave {
            self.send(batch);
        }
        self.close_one(job);
        gave
    }

    // ---- jobs

    /// A job that runs `tasks` tasks. Each of them has to be applied once, also without pairs.
    #[must_use]
    pub fn job(&self, id: u64, maps: Vec<MapId>, tasks: u64) -> Arc<JobMaps> {
        let results = vec![MapResult::AllPairs; maps.len()];
        self.job_with_results(id, maps, results, tasks)
    }

    /// Like [`Self::job`], with the result for each of `maps`. Those of other jobs always need all
    /// pairs.
    #[must_use]
    pub fn job_with_results(
        &self,
        id: u64,
        maps: Vec<MapId>,
        results: Vec<MapResult>,
        tasks: u64,
    ) -> Arc<JobMaps> {
        assert_eq!(maps.len(), results.len());
        let job = Arc::new(JobMaps {
            core: JobCore::below(id, &self.stop),
            caches: RwLock::new(Some(vec![None; maps.len()].into())),
            maps,
            results,
            keeps_pairs: AtomicBool::new(false),
            outcomes: Mutex::default(),
            open: AtomicU64::new(tasks),
            one_grant: Arc::new(Semaphore::new(1)),
            waiting: Semaphore::new(self.config.waiting_report_bytes / 64 / 4),
        });
        self.jobs.lock().push(Arc::downgrade(&job));
        job
    }

    /// Keeps the pairs of a job from the database until [`Self::release`]. To be called before its
    /// first report.
    pub fn hold(&self, job: &JobMaps) {
        if !self.config.is(Broken::PairsNotHeld) {
            job.core.held.store(true, SeqCst);
        }
    }

    /// Lets the pairs of a job reach the database that [`Self::hold`] kept from it.
    pub fn release(&self, job: &JobMaps) {
        self.channel.release(&job.core);
    }

    /// Drops what the job has in memory. Rows that are stored stay for the cleaner.
    pub fn cancel(&self, job: &JobMaps) {
        job.core.cancel();
        for c in job.take_caches() {
            c.close();
        }
        self.channel.remove(job.core.id);
    }

    fn close_one(self: &Arc<Self>, job: &Arc<JobMaps>) {
        if job.open.fetch_sub(1, SeqCst) == 1 {
            self.end(job.clone());
        }
    }

    /// Hands what is left in the job's caches to the writer. [`Event::Stored`] follows.
    pub(crate) fn end(self: &Arc<Self>, job: Arc<JobMaps>) {
        let x = self.clone();
        self.spawn(async move {
            x.drain(&job).await;
            Ok(())
        });
    }

    async fn drain(&self, job: &JobMaps) {
        self.config.step("end:begin").await;
        if job.core.is_cancelled() {
            return;
        }
        let Some(caches) = job.caches.write().take() else { return };
        let end = End {
            maps: job.maps.clone(),
            results: job.results.clone(),
            keeps_pairs: job.keeps_pairs.load(SeqCst),
            id: job.core.id,
            caches,
        };
        let is_much = end.caches.iter().flatten().map(|c| c.bytes()).sum::<usize>() > MUCH;
        let (maps, outcomes) = if is_much {
            match tokio::task::spawn_blocking(|| end.run()).await.map_err(JoinError::try_into_panic) {
                Ok(x) => x,
                Err(Ok(panic)) => std::panic::resume_unwind(panic),
                Err(Err(_)) => return,
            }
        } else {
            end.run()
        };
        if !outcomes.is_empty() {
            *job.outcomes.lock() = outcomes;
            if job.core.is_cancelled() {
                job.forget_outcomes();
                return;
            }
            self.config.step("end:computed").await;
        }
        if job.core.wrote_early.load(SeqCst) {
            add(&self.metrics.mine().jobs_early, 1);
        }
        self.config.step("end:drained").await;
        let id = job.core.id;
        if maps.is_empty() {
            if job.core.stored(1) {
                let _ = self.events.send(Event::Stored(id));
            }
        } else {
            self.channel.end(Ended { core: job.core.clone(), maps });
            if self.config.is(Broken::EndIgnoresWriter) {
                let _ = self.events.send(Event::Stored(id));
            }
        }
    }

    // ---- reports

    pub fn free_report_memory(&self) -> (usize, usize, usize) {
        (
            self.small.free(),
            self.large.available_permits() * 64,
            self.limited.available_permits() * 64,
        )
    }

    /// Memory for a small report. `None` if there is none at the moment.
    pub(crate) fn small_memory(&self, bytes: usize) -> Option<Memory> {
        let taken = self.small.take(2 * bytes);
        if taken.is_none() {
            add(&self.metrics.mine().busy, 1);
        }
        Some(Memory { _small: Some(taken?), large: Vec::new() })
    }

    /// Memory for a large report of a job without limits, if there is some.
    pub(crate) fn large_memory_now(
        &self,
        core: &JobCore,
        bytes: usize,
    ) -> Option<Vec<OwnedSemaphorePermit>> {
        if core.is_limited() || core.is_cancelled() {
            return None;
        }
        Some(vec![self.large.clone().try_acquire_many_owned(units(bytes)).ok()?])
    }

    /// Waits for memory for a large report, as long as `ends` returns nothing. `Err(None)` if the
    /// job is cancelled or the store stops.
    pub(crate) async fn large_memory<T>(
        &self,
        job: &JobMaps,
        bytes: usize,
        mut ends: impl FnMut() -> Option<T>,
    ) -> Result<Vec<OwnedSemaphorePermit>, Option<T>> {
        let core = &job.core;
        let ask = async |limited: bool| {
            let mut permits = Vec::new();
            if limited {
                permits.push(job.one_grant.clone().acquire_owned().await.ok()?);
                // A report that is larger than this part has all of it for itself.
                let n = units(bytes).min(self.most_limited);
                permits.push(self.limited.clone().acquire_many_owned(n).await.ok()?);
            }
            permits.push(self.large.clone().acquire_many_owned(units(bytes)).await.ok()?);
            Some(permits)
        };
        let mut changed = Box::pin(core.limits.notified());
        changed.as_mut().enable();
        let mut asked = core.is_limited();
        let mut wait = Box::pin(ask(asked));
        loop {
            if let Some(x) = ends() {
                return Err(Some(x));
            }
            tokio::select! {
                biased;
                () = core.token.cancelled() => return Err(None),
                () = &mut changed => {
                    // Requests of one kind don't wait behind those of the other.
                    changed.set(core.limits.notified());
                    changed.as_mut().enable();
                    asked = core.is_limited();
                    wait.set(ask(asked));
                }
                p = &mut wait => return p.ok_or(None),
                () = tokio::time::sleep(Duration::from_millis(100)) => {
                    if core.is_limited() != asked {
                        core.limits.notify_waiters();
                    }
                }
            }
        }
    }

    /// Reserves memory for a report, copies and decodes it. A large report waits for its memory.
    ///
    /// # Errors
    ///
    /// * [`Refusal::Busy`] if there is no memory for a small report at the moment, or too many
    ///   large ones wait already.
    /// * [`Refusal::Rejected`] if the report is too large or isn't well formed.
    /// * [`Refusal::Cancelled`] if the job is cancelled while the report waits.
    /// * [`Refusal::Stopped`] if the store stops, or has stopped before.
    pub async fn prepare(
        self: &Arc<Self>,
        job: &Arc<JobMaps>,
        frame: &[u8],
    ) -> Result<Prepared, Refusal> {
        let (size, most) = (frame.len(), self.config.max_report());
        if self.stop.is_cancelled() {
            return Err(Refusal::Stopped);
        }
        let memory = if size <= self.config.inline_bytes {
            self.small_memory(size).ok_or(Refusal::Busy)?
        } else if size > most {
            let why = format!("the maps of the report have {size} bytes, more than {most}");
            return Err(Refusal::Rejected(why));
        } else if let Some(p) = self.large_memory_now(&job.core, size) {
            Memory::large(p)
        } else {
            let n = size.div_ceil(64) as u32;
            let (Ok(_of_job), Ok(_waiting)) =
                (job.waiting.try_acquire_many(n), self.waiting.try_acquire_many(n))
            else {
                add(&self.metrics.mine().busy, 1);
                return Err(Refusal::Busy);
            };
            self.config.step("prepare:waiting").await;
            match self.large_memory(job, size, || None::<()>).await {
                Ok(p) => Memory::large(p),
                Err(_) if self.stop.is_cancelled() => return Err(Refusal::Stopped),
                Err(_) => return Err(Refusal::Cancelled),
            }
        };
        self.decode(job, frame, memory).map_err(Refusal::Rejected)
    }

    /// Copies and decodes a report whose memory is reserved.
    pub(crate) fn decode(
        self: &Arc<Self>,
        job: &Arc<JobMaps>,
        frame: &[u8],
        memory: Memory,
    ) -> Result<Prepared, String> {
        let region = (!memory.large.is_empty()).then(|| self.pool.region());
        let mut copy = Buf::with_capacity(region, frame.len());
        copy.extend_from_slice(frame);
        let maps = decode_in(&copy, job.maps.len(), region).map_err(|e| e.to_string())?;
        Ok(Prepared { store: self.clone(), job: job.clone(), frame: copy, maps, memory })
    }

    /// The caches for the maps of a report. `None` if the job doesn't take pairs any more.
    fn caches(&self, job: &JobMaps, maps: &[DecodedMap]) -> Option<Vec<Arc<Cache>>> {
        let find = |all: &Caches| -> Option<Vec<_>> {
            maps.iter().map(|m| all[m.index as usize].clone()).collect()
        };
        let found = find(job.caches.read().as_ref()?);
        if found.is_some() {
            return found;
        }
        let mut guard = job.caches.write();
        let all = guard.as_mut()?;
        for i in maps.iter().map(|m| m.index as usize) {
            let (map, c) = (job.maps[i], &self.config);
            all[i].get_or_insert_with(|| {
                let key = CacheKey { job: map.0, idx: map.1, contributor: job.core.id };
                let (core, pool) = (job.core.clone(), self.pool.clone());
                Cache::new(key, core, pool, c.parts, c.tokio_locks, c.measure_locks)
            });
        }
        find(all)
    }

    fn send(&self, b: Batch) {
        add(&self.metrics.mine().batches, 1);
        self.channel.send(b);
        self.config.step_now("report:sent");
    }
}

impl Prepared {
    /// The places in [`JobMaps::maps`] of the maps that the report adds to.
    pub fn indices(&self) -> impl Iterator<Item = u16> {
        self.maps.iter().map(|m| m.index)
    }

    /// Adds the sums of the report to those of the job, for all maps or for none. The caller holds
    /// the locks that keep the job running and the task from counting twice.
    ///
    /// # Errors
    ///
    /// * [`RaiseError::Overflow`] if the absolute values that the job added to a map reach 2^63.
    /// * [`RaiseError::Over`] if the job has ended.
    pub fn raise(self) -> Result<Raised, RaiseError> {
        let Self { store, job, frame, maps, memory } = self;
        let caches = store.caches(&job, &maps).ok_or(RaiseError::Over)?;
        for (n, (c, m)) in caches.iter().zip(&maps).enumerate() {
            if !c.raise(m.total) {
                for (c, m) in caches.iter().zip(&maps).take(n) {
                    c.lower(m.total);
                }
                return Err(RaiseError::Overflow);
            }
        }
        let totals = maps.iter().map(|m| m.total).collect();
        let maps = caches.into_iter().zip(maps).map(|(c, m)| MapWork::new(c, m.items)).collect();
        let (next, started) = (0, false);
        Ok(Raised(Some(Report { store, job, frame, maps, totals, next, started, memory })))
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        if let Some(r) = self.0.take() {
            for (w, total) in r.maps.iter().zip(r.totals) {
                w.cache.lower(total);
            }
        }
    }
}

impl Raised {
    /// Takes the sums back.
    pub fn undo(self) {}

    /// Brings the pairs into the caches or on their way to the writer, and closes the task. This
    /// goes on even if nobody waits for the result. The caller holds no lock of the job.
    pub fn apply(self) -> impl Future<Output = ()> + Send + 'static {
        self.apply_then(|| ())
    }

    /// Like [`Self::apply`], and calls `then` before the task is closed.
    pub(crate) fn apply_then(
        mut self,
        then: impl FnOnce() + Send + 'static,
    ) -> impl Future<Output = ()> + Send + 'static {
        let mut r = self.0.take().unwrap();
        let s = r.store.clone();
        let unwound = Unwound(s.clone());
        add(&s.metrics.mine().reports, 1);
        let too_early = s.config.is(Broken::EndIgnoresReports);
        if too_early {
            s.close_one(&r.job);
        }
        s.config.step_now("report:counted");
        let can_wait = s.config.tokio_locks || too_early;
        let mut rest = None;
        let mut then = Some(then);
        if !can_wait && !matches!(at_once(r.advance(&mut None)), Step::NeedPlace) {
            r.finish(then.take().unwrap());
        } else {
            let mut all = Box::pin(async move {
                let _unwound = unwound;
                if too_early {
                    tokio::task::yield_now().await;
                }
                if !can_wait || matches!(r.advance(&mut None).await, Step::NeedPlace) {
                    r.wait().await;
                }
                r.finish(then.take().unwrap());
            });
            if all.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending() {
                rest = Some(s.tasks.spawn(all));
            }
        }
        async move {
            if let Some(r) = rest {
                let _ = r.await;
            }
        }
    }
}

/// The caches of a job whose tasks are applied.
struct End {
    id: u64,
    maps: Vec<MapId>,
    results: Vec<MapResult>,
    keeps_pairs: bool,
    caches: Caches,
}

impl End {
    /// The pairs that have to be stored, and the outcomes of the maps that need no stored pairs.
    fn run(self) -> (VecDeque<Drain>, Vec<(MapId, Outcome)>) {
        let (mut rest, mut outcomes) = (VecDeque::new(), Vec::new());
        for ((map, result), cache) in self.maps.into_iter().zip(self.results).zip(self.caches) {
            let is_complete = map.0 == self.id
                && !self.keeps_pairs
                && cache.as_ref().is_none_or(|c| !c.wrote_early.load(SeqCst));
            if result != MapResult::AllPairs && is_complete {
                let blocks = cache.map_or_else(Vec::new, |c| c.take_blocks());
                outcomes.extend(compute(result, blocks).map(|o| (map, o)));
            } else {
                rest.extend(cache.and_then(|c| c.drain()));
            }
        }
        (rest, outcomes)
    }
}

/// The result of a future that never waits.
fn at_once<T>(f: impl Future<Output = T>) -> T {
    let f: Pin<&mut _> = std::pin::pin!(f);
    match f.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(x) => x,
        Poll::Pending => unreachable!(),
    }
}

impl Report {
    /// Adds the pairs until all are in or a place in the channel is needed.
    async fn advance(&mut self, batch: &mut Option<Batch>) -> Step {
        let s = &self.store;
        while let Some(w) = self.maps.get_mut(self.next) {
            if !self.started {
                w.hits(&self.frame, &s.metrics).await;
                self.started = true;
                s.config.step_now("report:hits");
            }
            match w.misses(&self.frame, batch, &s.metrics).await {
                Step::Cancelled => return Step::Cancelled,
                Step::Done => {
                    if let Some(b) = batch.take().filter(|b| b.rows() > 0) {
                        s.send(b);
                    }
                    self.next += 1;
                    self.started = false;
                }
                Step::NeedPlace => {
                    if let Some(b) = batch.take() {
                        s.send(b);
                    }
                    *batch = s.channel.try_reserve(&w.cache);
                    if batch.is_none() {
                        return Step::NeedPlace;
                    }
                }
            }
        }
        Step::Done
    }

    async fn wait(&mut self) {
        let s = self.store.clone();
        loop {
            self.job.core.slow_down();
            add(&s.metrics.mine().waits, 1);
            s.config.step("report:waiting").await;
            let cache = self.maps[self.next].cache.clone();
            let Some(b) = s.channel.reserve(&cache).await else {
                // If the store stopped, the job must not end without these pairs.
                self.job.core.cancel();
                return;
            };
            let mut batch = Some(b);
            if !matches!(self.advance(&mut batch).await, Step::NeedPlace) {
                return;
            }
        }
    }

    fn finish(self, then: impl FnOnce()) {
        let Self { store: s, job, frame, maps, memory, .. } = self;
        s.config.step_now("report:applied");
        let (all, new) = maps.iter().map(MapWork::counts).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        job.core.saw(all, new);
        drop((maps, frame));
        drop(memory);
        then();
        if !s.config.is(Broken::EndIgnoresReports) {
            s.close_one(&job);
        }
    }
}
