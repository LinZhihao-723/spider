use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::SeqCst,
};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use parking_lot::{Mutex, MutexGuard, RwLock};
use sqlx::{Connection, Executor, MySqlConnection, MySqlPool, Row};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::cache::{Cache, CacheKey, MapWork, Step};
use crate::channel::{Batch, Channel, Ended};
use crate::config::{Broken, Config};
use crate::db::{self, Backoff, DbError, check_fence, push_key};
use crate::job::{Grant, Job, JobCore, JobSpec, Live, Slot, State, Task, Tree};
use crate::map::decode_in;
use crate::metrics::{Metrics, add};
use crate::pool::Pool;
use crate::quota::{Quota, Taken};
use crate::region::{Buf, Region};
use crate::scheduler::{Assignment, Scheduler};
use crate::writer::{Event, Writer};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Accepted,
    /// The same instance has reported before.
    Duplicate,
    /// Another instance counted, or the job is over.
    Stale,
    /// No memory for a small report at the moment.
    Busy,
    /// The job is slowed and has no slot. The task runs again later.
    PutBack,
    /// A report of this size needs a grant.
    NoGrant,
    Refused(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantAnswer {
    Granted,
    PutBack,
    Gone,
    TooLarge,
}

pub struct Service {
    pub config: Arc<Config>,
    pub session: u64,
    pub db: MySqlPool,
    pub pool: Arc<Pool>,
    pub channel: Arc<Channel>,
    pub metrics: Arc<Metrics>,
    pub scheduler: Scheduler,
    small: Quota,
    large: Arc<Semaphore>,
    /// The part of `large` for jobs that are limited, and its size.
    limited: Arc<Semaphore>,
    most_limited: u32,
    jobs: Mutex<HashMap<u64, Arc<Job>>>,
    changed: Notify,
    stop: CancellationToken,
    cleaner: Arc<Notify>,
    requests: mpsc::UnboundedSender<oneshot::Sender<usize>>,
    commits: mpsc::UnboundedSender<Commit>,
    fatal: OnceLock<String>,
}

type MapId = (u64, u16);

const TRIM: Duration = Duration::from_millis(100);

/// Memory is counted in units of 64 bytes, since a semaphore has 32 bits. Reports count twice.
fn units(bytes: usize) -> u32 {
    (2 * bytes).div_ceil(64) as u32
}

/// A job that leaves `Running`. Whoever asks holds the commit lock of its tree until the answer.
struct Commit {
    job: Arc<Job>,
    children: Vec<JobSpec>,
    /// Without children, the job and those of its ancestors that end with it.
    over: Vec<Arc<Job>>,
    /// The numbers of the children.
    done: oneshot::Sender<Vec<u64>>,
}

struct Apply {
    job: Arc<Job>,
    frame: Buf<u8>,
    maps: Vec<MapWork>,
    next: usize,
    started: bool,
    memory: (Option<Taken>, Vec<OwnedSemaphorePermit>),
    slot: Option<Slot>,
}

impl Service {
    /// Takes over the database, deletes what running jobs wrote before, and starts them again.
    ///
    /// # Errors
    ///
    /// Forwards the errors of the database.
    pub async fn start(config: Config) -> Result<Arc<Self>, DbError> {
        let config = Arc::new(config);
        let mut found_before = None;
        if config.is(Broken::LooksForRowsBeforeFence) {
            let p = db::pool(&config).await?;
            found_before = Some(Self::maps_with_rows(&p, &db::load_jobs(&p).await?).await?);
        }
        let session = db::take_over(&config).await?;
        config.step("start:fenced").await;
        let pool = db::pool(&config).await?;
        let rows = db::load_jobs(&pool).await?;
        let dirty = match found_before {
            Some(d) => d,
            None => Self::maps_with_rows(&pool, &rows).await?,
        };
        config.step("start:searched").await;

        let (events, mut inbox) = mpsc::unbounded_channel();
        let (requests, asked) = mpsc::unbounded_channel();
        let (commits, mut waiting) = mpsc::unbounded_channel();
        let stop = CancellationToken::new();
        let metrics = Arc::new(Metrics::default());
        let channel = Arc::new(Channel::new(&config));
        let cleaner = Arc::new(Notify::new());
        let large = config.large_report_bytes / 64;
        let bytes = config.cache_bytes + config.channel_bytes + config.large_report_bytes;
        let region = Region::new(bytes);
        let s = Arc::new(Self {
            session,
            db: pool,
            pool: Pool::in_region(config.cache_bytes, config.caches_at_once, region),
            channel: channel.clone(),
            metrics: metrics.clone(),
            scheduler: Scheduler::new(config.slots),
            small: Quota::new(config.small_report_bytes, 2 * config.inline_bytes),
            large: Arc::new(Semaphore::new(large)),
            limited: Arc::new(Semaphore::new(large / 2)),
            most_limited: (large / 2) as u32,
            jobs: Mutex::default(),
            changed: Notify::new(),
            stop: stop.clone(),
            cleaner: cleaner.clone(),
            requests,
            commits,
            fatal: OnceLock::new(),
            config: config.clone(),
        });

        for number in 0..config.writers {
            let writer = Writer::new(
                config.clone(),
                channel.clone(),
                metrics.clone(),
                events.clone(),
                stop.clone(),
                cleaner.clone(),
                session,
                number,
            );
            let x = s.clone();
            tokio::spawn(async move {
                if let Err(e) = writer.run().await {
                    x.fail(&e);
                }
            });
        }
        drop(events);
        let x = s.clone();
        tokio::spawn(async move {
            while let Some(e) = inbox.recv().await {
                let id = match &e {
                    Event::Stored(id) | Event::Refused(id, _) => *id,
                };
                let Some(job) = x.job(id) else { continue };
                match e {
                    Event::Stored(_) => {
                        let x = x.clone();
                        tokio::spawn(async move { x.complete(job).await });
                    }
                    Event::Refused(..) => {
                        x.stop_tree(job.tree.root, Some(id));
                    }
                }
            }
        });

        let x = s.clone();
        tokio::spawn(async move {
            let mut group = Vec::new();
            while let Some(n) = x.stop.run_until_cancelled(waiting.recv_many(&mut group, x.config.jobs_per_commit)).await {
                if n == 0 || !x.commit_all(std::mem::take(&mut group)).await {
                    return;
                }
            }
        });

        let (x, stop) = (s.clone(), stop.clone());
        tokio::spawn(async move {
            let mut every = tokio::time::interval(TRIM);
            every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            while stop.run_until_cancelled(every.tick()).await.is_some() {
                x.pool.region().trim();
            }
        });

        let purge = s.recover(rows, &dirty);
        let x = s.clone();
        tokio::spawn(async move {
            if let Err(e) = (Deleter { s: x.clone(), c: None }).run(purge, asked).await {
                x.fail(&e);
            }
        });
        Ok(s)
    }

    fn fail(&self, e: &DbError) {
        if !matches!(e, DbError::Stopped) {
            let _ = self.fatal.set(e.to_string());
            for j in self.jobs.lock().values() {
                j.core.cancel();
            }
        }
        self.stop.cancel();
        self.changed.notify_waiters();
    }

    pub fn fatal(&self) -> Option<&String> {
        self.fatal.get()
    }

    pub async fn shut_down(&self) {
        self.stop.cancel();
        self.db.close().await;
    }

    pub fn job(&self, id: u64) -> Option<Arc<Job>> {
        self.jobs.lock().get(&id).cloned()
    }

    pub fn open_jobs(&self) -> usize {
        self.jobs.lock().len()
    }

    pub fn roots(&self) -> Vec<u64> {
        self.jobs.lock().values().filter(|j| j.parent.is_none()).map(|j| j.id).collect()
    }

    /// Waits until no tree is left, or the service has stopped.
    pub async fn idle(&self) {
        loop {
            let n = self.changed.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.open_jobs() == 0 || self.stop.is_cancelled() {
                return;
            }
            n.await;
        }
    }

    // ---- jobs

    fn make(&self, id: u64, spec: JobSpec, parent: Option<Arc<Job>>, tree: &Arc<Tree>, state: State) -> Arc<Job> {
        let core = JobCore::new(id);
        let mut maps: Vec<MapId> = (0..spec.maps).map(|i| (id, i)).collect();
        if let Some(p) = &parent {
            maps.extend_from_slice(&p.maps);
        }
        let running = matches!(state, State::Running | State::Waiting);
        let caches = maps
            .iter()
            .filter(|_| running)
            .map(|m| {
                let key = CacheKey { job: m.0, idx: m.1, contributor: id };
                let c = &self.config;
                Cache::new(key, core.clone(), self.pool.clone(), c.parts, c.tokio_locks, c.measure_locks)
            })
            .collect();
        let job = Arc::new(Job {
            id,
            spec,
            parent,
            tree: tree.clone(),
            core,
            live: RwLock::new(Live { state, caches }),
            tasks: (0..if running { spec.tasks } else { 0 })
                .map(|_| Mutex::new(Task::default()))
                .collect(),
            open: AtomicU64::new(u64::from(spec.tasks)),
            children: Mutex::default(),
            open_children: AtomicUsize::new(0),
            maps,
            one_grant: Arc::new(Semaphore::new(1)),
            maps_to_clean: AtomicUsize::new(0),
        });
        tree.jobs.lock().push(job.clone());
        self.jobs.lock().insert(id, job.clone());
        // `stop_tree` sets the flag first and then looks at the jobs.
        if tree.stopped.load(SeqCst) {
            self.stop_job(&job);
        }
        job
    }

    fn run_tasks(self: &Arc<Self>, job: &Arc<Job>) {
        {
            let mut l = job.live.write();
            if l.state.is_over() {
                return;
            }
            l.state = State::Running;
        }
        if job.spec.tasks == 0 {
            tokio::spawn(self.clone().end(job.clone()));
        } else {
            self.scheduler.push(job, 0..job.spec.tasks);
        }
    }

    /// Submits jobs without a parent.
    ///
    /// # Errors
    ///
    /// Forwards the errors of the database.
    pub async fn submit(self: &Arc<Self>, specs: &[JobSpec]) -> Result<Vec<u64>, DbError> {
        let ids = self.create(specs).await?;
        for id in &ids {
            if let Some(j) = self.job(*id) {
                self.run_tasks(&j);
            }
        }
        Ok(ids)
    }

    /// Like [`Self::submit`], but the tasks don't go to the scheduler.
    ///
    /// # Errors
    ///
    /// Forwards the errors of the database.
    pub async fn create(self: &Arc<Self>, specs: &[JobSpec]) -> Result<Vec<u64>, DbError> {
        let mut t = self.db.begin().await?;
        check_fence(&mut t, self.session, &self.config).await?;
        let ids = db::insert_jobs(&mut t, None, specs).await?;
        t.commit().await?;
        for (id, spec) in ids.iter().zip(specs) {
            self.make(*id, *spec, None, &Tree::new(*id), State::Running);
        }
        Ok(ids)
    }

    fn recover(self: &Arc<Self>, rows: Vec<db::JobRow>, dirty: &[MapId]) -> Vec<Purge> {
        let mut trees: HashMap<u64, Arc<Tree>> = HashMap::new();
        let mut made: HashMap<u64, Arc<Job>> = HashMap::new();
        for r in rows {
            let tree = trees.entry(r.root).or_insert_with(|| Tree::new(r.root)).clone();
            let parent = r.parent.map(|p| made[&p].clone());
            if let Some(p) = &parent {
                p.open_children.fetch_add(usize::from(!r.state.is_over()), SeqCst);
            }
            let state = if r.state == State::Running { State::Waiting } else { r.state };
            made.insert(r.id, self.make(r.id, r.spec, parent, &tree, state));
        }
        let mut purge: BTreeMap<MapId, Vec<Arc<Job>>> = BTreeMap::new();
        for j in made.values() {
            if j.state() != State::Waiting {
                continue;
            }
            for m in &j.maps {
                if dirty.contains(m) && !self.config.is(Broken::OldRowsKept) {
                    j.maps_to_clean.fetch_add(1, SeqCst);
                    purge.entry(*m).or_default().push(j.clone());
                }
            }
            if j.maps_to_clean.load(SeqCst) == 0 || self.config.is(Broken::TasksBeforeDelete) {
                self.run_tasks(j);
            }
        }
        purge.into_iter().map(|(map, jobs)| Purge { map, jobs, from: None }).collect()
    }

    /// The maps that running jobs contribute to and that have rows.
    async fn maps_with_rows(p: &MySqlPool, rows: &[db::JobRow]) -> Result<Vec<MapId>, DbError> {
        let parents: HashMap<u64, Option<u64>> = rows.iter().map(|r| (r.id, r.parent)).collect();
        let mut owners = std::collections::BTreeSet::new();
        for r in rows.iter().filter(|r| r.state == State::Running) {
            let mut j = Some(r.id);
            while let Some(id) = j {
                if !owners.insert(id) {
                    break;
                }
                j = parents[&id];
            }
        }
        let owners: Vec<_> = owners.into_iter().collect();
        let mut out = Vec::new();
        for ids in owners.chunks(1000) {
            let sql = format!(
                "SELECT a.job_id, a.idx, (SELECT 1 FROM unique_counts u WHERE u.job_id = a.job_id \
                 AND u.idx = a.idx LIMIT 1) FROM aggregators a WHERE a.job_id IN ({})",
                list(ids.iter())
            );
            for r in p.fetch_all(sql.as_str()).await? {
                if r.get::<Option<i64>, _>(2).is_some() {
                    out.push((r.get(0), r.get(1)));
                }
            }
        }
        Ok(out)
    }

    /// Hands what is left in the job's caches to the writer.
    async fn end(self: Arc<Self>, job: Arc<Job>) {
        self.config.step("end:begin").await;
        if job.core.is_cancelled() {
            return;
        }
        let mut maps = VecDeque::new();
        let caches = std::mem::take(&mut job.live.write().caches);
        for c in &caches {
            maps.extend(c.drain());
            tokio::task::yield_now().await;
        }
        if job.core.wrote_early.load(SeqCst) {
            add(&self.metrics.mine().jobs_early, 1);
        }
        self.config.step("end:drained").await;
        if maps.is_empty() {
            if job.core.stored(1) {
                self.complete(job).await;
            }
        } else {
            self.channel.end(Ended { core: job.core.clone(), maps });
            if self.config.is(Broken::EndIgnoresWriter) {
                self.complete(job).await;
            }
        }
    }

    /// The transition out of `Running`, and what follows from it for the ancestors.
    async fn complete(self: Arc<Self>, job: Arc<Job>) {
        self.config.step("job:stored").await;
        let tree = job.tree.clone();
        let _commit = tree.commit.lock().await;
        // Pairs are only dropped after this flag was set. Without it, all of them are stored.
        if job.core.is_cancelled() || job.state() != State::Running {
            return;
        }
        let mut children = job.children.lock().clone();
        children.sort_by_key(|c| c.0);
        let specs: Vec<JobSpec> = children.into_iter().map(|c| c.1).collect();
        let mut over = Vec::new();
        if specs.is_empty() {
            over.push(job.clone());
            while let Some(p) = over.last().unwrap().parent.clone() {
                if p.open_children.load(SeqCst) != 1 {
                    break;
                }
                over.push(p);
            }
        }
        let (done, ids) = oneshot::channel();
        let c = Commit { job: job.clone(), children: specs.clone(), over: over.clone(), done };
        let _ = self.commits.send(c);
        // Without an answer, the service has stopped.
        let Ok(ids) = ids.await else { return };
        self.config.step("job:committed").await;
        if specs.is_empty() {
            for (i, j) in over.iter().enumerate() {
                j.live.write().state = State::Succeeded;
                if let Some(p) = &j.parent {
                    p.open_children.fetch_sub(1, SeqCst);
                }
                debug_assert!(i == 0 || j.open_children.load(SeqCst) == 0);
            }
            if over.last().unwrap().parent.is_none() {
                self.forget(&tree);
            }
        } else {
            job.live.write().state = State::BlockingOnChildren;
            job.open_children.store(specs.len(), SeqCst);
            let made: Vec<_> = ids
                .iter()
                .zip(&specs)
                .map(|(id, s)| self.make(*id, *s, Some(job.clone()), &tree, State::Running))
                .collect();
            for c in &made {
                self.run_tasks(c);
            }
        }
    }

    /// Stores all of the group. `false` if the service has to stop.
    async fn commit_all(&self, group: Vec<Commit>) -> bool {
        let mut backoff = Backoff::default();
        loop {
            match self.commit(&group).await {
                Ok(ids) => {
                    for (c, ids) in group.into_iter().zip(ids) {
                        let _ = c.done.send(ids);
                    }
                    return true;
                }
                Err(e) if e.is_temporary() && !self.stop.is_cancelled() => backoff.wait().await,
                Err(e) => {
                    self.fail(&e);
                    return false;
                }
            }
        }
    }

    async fn commit(&self, group: &[Commit]) -> Result<Vec<Vec<u64>>, DbError> {
        let mut t = self.db.begin().await?;
        check_fence(&mut t, self.session, &self.config).await?;
        let over = list(group.iter().flat_map(|c| &c.over).map(|j| &j.id));
        if !over.is_empty() {
            let sql = format!(
                "UPDATE jobs SET state = 'Succeeded' WHERE id IN ({over}) AND state IN ('Running', \
                 'BlockingOnChildren')"
            );
            t.execute(sql.as_str()).await?;
            let sql = format!("UPDATE aggregators SET is_final = 1 WHERE job_id IN ({over})");
            t.execute(sql.as_str()).await?;
        }
        let mut all = Vec::new();
        for Commit { job, children, .. } in group {
            let mut ids = Vec::new();
            if !children.is_empty() {
                let sql = format!(
                    "UPDATE jobs SET state = 'BlockingOnChildren' WHERE id = {} AND state = \
                     'Running'",
                    job.id
                );
                if t.execute(sql.as_str()).await?.rows_affected() == 1 {
                    ids = db::insert_jobs(&mut t, Some((job.id, job.tree.root)), children).await?;
                } else {
                    // An earlier COMMIT got no answer but took effect.
                    let sql =
                        format!("SELECT id FROM jobs WHERE parent_id = {} ORDER BY id", job.id);
                    ids.extend(t.fetch_all(sql.as_str()).await?.iter().map(|r| r.get::<u64, _>(0)));
                    if ids.len() != children.len() {
                        return Err(DbError::Corrupt(format!("children of job {}", job.id)));
                    }
                }
            }
            all.push(ids);
        }
        self.config.step("job:before-commit").await;
        t.commit().await?;
        add(&self.metrics.mine().job_tx, 1);
        Ok(all)
    }

    fn forget(&self, tree: &Tree) {
        let mut jobs = self.jobs.lock();
        for j in tree.jobs.lock().drain(..) {
            jobs.remove(&j.id);
        }
        drop(jobs);
        self.changed.notify_waiters();
    }

    fn stop_job(&self, j: &Job) {
        j.core.cancel();
        let caches = {
            let mut l = j.live.write();
            if !l.state.is_over() {
                l.state = State::Cancelled;
            }
            std::mem::take(&mut l.caches)
        };
        for c in &caches {
            c.close();
        }
        self.channel.remove(j.id);
        for t in &j.tasks {
            // What a report uses at this moment isn't in the instance.
            t.lock().instances.clear();
        }
        self.scheduler.wake();
    }

    /// Cancels a tree, or fails it because of the job `failed`. Memory is free on return. The
    /// handle tells whether the tree ended this way, once the database knows.
    pub fn stop_tree(self: &Arc<Self>, root: u64, failed: Option<u64>) -> JoinHandle<bool> {
        let Some(tree) = self.job(root).map(|j| j.tree.clone()) else {
            return tokio::spawn(async { false });
        };
        if tree.stopped.swap(true, SeqCst) {
            return tokio::spawn(async { false });
        }
        let jobs = tree.jobs.lock().clone();
        for j in &jobs {
            self.stop_job(j);
        }
        self.config.step_now("cancel:memory");
        let x = self.clone();
        tokio::spawn(async move {
            let _commit = tree.commit.lock().await;
            let mut fail = Vec::new();
            let mut j = failed.and_then(|f| x.job(f));
            while let Some(k) = j {
                fail.push(k.id);
                j = k.parent.clone();
            }
            let mut backoff = Backoff::default();
            let done = loop {
                match x.write_stop(root, &fail).await {
                    Ok(done) => break done,
                    Err(e) if e.is_temporary() && !x.stop.is_cancelled() => backoff.wait().await,
                    Err(e) => {
                        x.fail(&e);
                        return false;
                    }
                }
            };
            x.config.step("cancel:committed").await;
            x.forget(&tree);
            x.cleaner.notify_one();
            done
        })
    }

    async fn write_stop(&self, root: u64, failed: &[u64]) -> Result<bool, DbError> {
        let mut t = self.db.begin().await?;
        check_fence(&mut t, self.session, &self.config).await?;
        let to = if failed.is_empty() { "Cancelled" } else { "Failed" };
        let sql = format!("SELECT state FROM jobs WHERE id = {root} FOR UPDATE");
        let state: String = t.fetch_one(sql.as_str()).await?.get(0);
        if state != "Running" && state != "BlockingOnChildren" {
            return Ok(state == to);
        }
        let open = "state IN ('Running', 'BlockingOnChildren')";
        if !failed.is_empty() {
            let ids = list(failed.iter());
            let sql = format!("UPDATE jobs SET state = 'Failed' WHERE id IN ({ids}) AND {open}");
            t.execute(sql.as_str()).await?;
        }
        for w in ["id", "root_id"] {
            let sql =
                format!("UPDATE jobs SET state = 'Cancelled' WHERE {w} = {root} AND {open}");
            t.execute(sql.as_str()).await?;
        }
        self.config.step("cancel:before-commit").await;
        t.commit().await?;
        Ok(true)
    }

    // ---- reports

    /// Asks for memory for a report that is too large to come at once. Asking again returns the
    /// same grant. Dropping the future gives up the request.
    pub async fn grant(&self, a: &Assignment, bytes: usize) -> GrantAnswer {
        if bytes > self.config.max_report() {
            return GrantAnswer::TooLarge;
        }
        let task = &a.job.tasks[a.task as usize];
        // Whether there is a grant already. `None` if the instance is gone.
        let has = || {
            let t = task.lock();
            let i = t.instances.iter().find(|i| i.id == a.instance)?;
            Some(i.busy || i.grant.as_ref().is_some_and(|g| g.bytes >= bytes))
        };
        let core = &a.job.core;
        let give = |permits| {
            let mut t = task.lock();
            let Some(i) = t.instances.iter_mut().find(|i| i.id == a.instance) else {
                return GrantAnswer::Gone;
            };
            if !i.busy && i.grant.as_ref().is_none_or(|g| g.bytes < bytes) {
                i.grant = Some(Grant { bytes, permits });
            }
            GrantAnswer::Granted
        };
        if !core.is_limited() && !core.is_cancelled() && has() == Some(false) {
            if let Ok(p) = self.large.clone().try_acquire_many_owned(units(bytes)) {
                return give(vec![p]);
            }
        }
        let ask = async |limited: bool| {
            let mut permits = Vec::new();
            if limited {
                permits.push(a.job.one_grant.clone().acquire_owned().await.ok()?);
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
            match has() {
                None => return GrantAnswer::Gone,
                Some(true) => return GrantAnswer::Granted,
                Some(false) => {}
            }
            if !self.has_slot(a) {
                return GrantAnswer::PutBack;
            }
            tokio::select! {
                biased;
                () = core.token.cancelled() => return GrantAnswer::Gone,
                () = &mut changed => {
                    // Requests of one kind don't wait behind those of the other.
                    changed.set(core.limits.notified());
                    changed.as_mut().enable();
                    asked = core.is_limited();
                    wait.set(ask(asked));
                }
                p = &mut wait => {
                    return p.map_or(GrantAnswer::Gone, give);
                }
                () = tokio::time::sleep(Duration::from_millis(100)) => {
                    if core.is_limited() != asked {
                        core.limits.notify_waiters();
                    }
                }
            }
        }
    }

    /// Whether the instance may go on. If it needs a slot and there is none, its task is put back.
    fn has_slot(&self, a: &Assignment) -> bool {
        if !a.job.core.is_slowed() {
            return true;
        }
        let mut t = a.job.tasks[a.task as usize].lock();
        let Some(i) = t.instances.iter_mut().find(|i| i.id == a.instance) else {
            return true;
        };
        if i.slot.is_none() && !i.busy {
            match self.scheduler.slot(&a.job) {
                Ok(slot) => i.slot = slot,
                Err(()) => {
                    self.put_back(a, t);
                    return false;
                }
            }
        }
        true
    }

    fn put_back(&self, a: &Assignment, mut t: MutexGuard<'_, Task>) {
        t.instances.retain(|i| i.id != a.instance);
        let alone = t.instances.is_empty() && t.done.is_none();
        drop(t);
        if alone {
            self.scheduler.push(&a.job, std::iter::once(a.task));
        }
        add(&self.metrics.mine().put_back, 1);
    }

    /// The connection of an instance broke: a grant that isn't in use ends.
    pub fn drop_grant(&self, a: &Assignment) {
        let mut t = a.job.tasks[a.task as usize].lock();
        if let Some(i) = t.instances.iter_mut().find(|i| i.id == a.instance) {
            i.grant = None;
        }
    }

    /// The instance failed, or its execution manager died. The task runs again.
    pub fn remove_instance(&self, a: &Assignment) {
        let mut t = a.job.tasks[a.task as usize].lock();
        let n = t.instances.len();
        t.instances.retain(|i| i.id != a.instance);
        let again = t.instances.len() < n && t.done.is_none() && t.instances.is_empty();
        drop(t);
        if again {
            self.scheduler.push(&a.job, std::iter::once(a.task));
        }
        self.scheduler.wake();
    }

    /// Starts an instance without the scheduler and without a slot.
    pub fn start_task(&self, job: &Arc<Job>, task: u32) -> Option<Assignment> {
        self.second_instance(&Assignment { job: job.clone(), task, instance: 0 })
    }

    /// Starts another instance of a task that still runs.
    pub fn second_instance(&self, a: &Assignment) -> Option<Assignment> {
        let mut t = a.job.tasks[a.task as usize].lock();
        if t.done.is_some() || a.job.core.is_cancelled() {
            return None;
        }
        t.last_instance += 1;
        let id = t.last_instance;
        t.instances.push(crate::job::Instance { id, slot: None, grant: None, busy: false });
        Some(Assignment { instance: id, ..a.clone() })
    }

    /// The success report of a task. The answer comes when all pairs are in the cache or on their
    /// way to the writer.
    pub async fn report(self: &Arc<Self>, a: &Assignment, frame: &[u8], children: &[JobSpec]) -> Answer {
        let again = self.config.is(Broken::RepeatedReportCounts);
        let job = &a.job;
        let task = &job.tasks[a.task as usize];
        let size = frame.len();
        let mut memory = (None, Vec::new());
        {
            let mut t = task.lock();
            if t.done == Some(a.instance) && !again {
                return Answer::Duplicate;
            }
            if let Some(i) = t.instances.iter_mut().find(|i| i.id == a.instance) {
                if i.busy {
                    return Answer::Busy;
                }
                if i.slot.is_none() {
                    let Ok(slot) = self.scheduler.slot(job) else {
                        self.put_back(a, t);
                        return Answer::PutBack;
                    };
                    i.slot = slot;
                }
                if size > self.config.inline_bytes {
                    match i.grant.take() {
                        Some(g) if g.bytes >= size => memory.1 = g.permits,
                        g => {
                            i.grant = g;
                            return Answer::NoGrant;
                        }
                    }
                    i.busy = true;
                }
            } else if !(again && t.done == Some(a.instance)) {
                return Answer::Stale;
            }
        }
        if size <= self.config.inline_bytes {
            match self.small.take(2 * size) {
                Some(m) => memory.0 = Some(m),
                None => {
                    add(&self.metrics.mine().busy, 1);
                    return Answer::Busy;
                }
            }
        }
        // From here on, the memory for the message and its index is reserved.
        let region = (size > self.config.inline_bytes).then(|| self.pool.region());
        let mut copy = Buf::with_capacity(region, size);
        copy.extend_from_slice(frame);
        let frame = copy;
        let maps = match decode_in(&frame, job.maps.len(), region) {
            Ok(m) => m,
            Err(e) => return self.refuse(a, &e.to_string()),
        };
        let slot;
        let maps: Vec<MapWork> = {
            let live = job.live.read();
            if live.state != State::Running || live.caches.len() != job.maps.len() {
                return Answer::Stale;
            }
            let mut t = task.lock();
            match t.done {
                Some(i) if i == a.instance && again => {
                    slot = None;
                    job.open.fetch_add(1, SeqCst);
                }
                Some(i) if i == a.instance => return Answer::Duplicate,
                Some(_) => return Answer::Stale,
                None => {
                    let Some(at) = t.instances.iter().position(|i| i.id == a.instance) else {
                        return Answer::Stale;
                    };
                    for (n, m) in maps.iter().enumerate() {
                        if !live.caches[m.index as usize].raise(m.total) {
                            for m in &maps[..n] {
                                live.caches[m.index as usize].lower(m.total);
                            }
                            drop((t, live));
                            return self.refuse(a, "the sum of the absolute values reaches 2^63");
                        }
                    }
                    t.done = Some(a.instance);
                    slot = t.instances.swap_remove(at).slot;
                    // Grants and slots of the other instances end.
                    t.instances = Vec::new();
                    if !children.is_empty() {
                        job.children.lock().extend(children.iter().map(|c| (a.task, *c)));
                    }
                }
            }
            maps.into_iter()
                .map(|m| MapWork::new(live.caches[m.index as usize].clone(), m.items))
                .collect()
        };
        add(&self.metrics.mine().reports, 1);
        let mut w =
            Apply { job: job.clone(), frame, maps, next: 0, started: false, memory, slot };
        if self.config.is(Broken::EndIgnoresReports) {
            self.close_one(job);
            tokio::task::yield_now().await;
        }
        self.config.step_now("report:counted");
        let can_wait = self.config.tokio_locks;
        if !can_wait {
            let mut batch = None;
            let step = {
                let f = std::pin::pin!(w.advance(self, &mut batch));
                match f.poll(&mut Context::from_waker(Waker::noop())) {
                    Poll::Ready(s) => s,
                    Poll::Pending => unreachable!(),
                }
            };
            if !matches!(step, Step::NeedPlace) {
                w.finish(self);
                return Answer::Accepted;
            }
        }
        let s = self.clone();
        let mut rest = Box::pin(async move {
            if !can_wait || matches!(w.advance(&s, &mut None).await, Step::NeedPlace) {
                w.wait(&s).await;
            }
            w.finish(&s);
        });
        if std::future::poll_fn(|c| Poll::Ready(rest.as_mut().poll(c).is_pending())).await {
            // The rest goes on even if the caller goes away.
            let _ = tokio::spawn(rest).await;
        }
        Answer::Accepted
    }

    fn refuse(&self, a: &Assignment, why: &str) -> Answer {
        a.job.tasks[a.task as usize].lock().instances.retain(|i| i.id != a.instance);
        self.scheduler.wake();
        Answer::Refused(why.into())
    }

    fn close_one(self: &Arc<Self>, job: &Arc<Job>) {
        if job.open.fetch_sub(1, SeqCst) == 1 {
            tokio::spawn(self.clone().end(job.clone()));
        }
    }

    pub fn free_report_memory(&self) -> (usize, usize, usize) {
        (
            self.small.free(),
            self.large.available_permits() * 64,
            self.limited.available_permits() * 64,
        )
    }

    /// Runs the cleaner now. Returns the number of maps that it removed.
    pub async fn clean(&self) -> usize {
        let (a, b) = oneshot::channel();
        let _ = self.requests.send(a);
        b.await.unwrap_or(0)
    }
}

impl Apply {
    /// Adds the pairs until all are in or a place in the channel is needed.
    async fn advance(&mut self, s: &Service, batch: &mut Option<Batch>) -> Step {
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

    async fn wait(&mut self, s: &Service) {
        loop {
            self.job.core.slow_down();
            add(&s.metrics.mine().waits, 1);
            s.config.step("report:waiting").await;
            let cache = self.maps[self.next].cache.clone();
            let Some(b) = s.channel.reserve(&cache).await else { return };
            let mut batch = Some(b);
            if !matches!(self.advance(s, &mut batch).await, Step::NeedPlace) {
                return;
            }
        }
    }

    fn finish(self, s: &Arc<Service>) {
        s.config.step_now("report:applied");
        let had_slot = self.slot.is_some();
        let (all, new) = self.maps.iter().map(MapWork::counts).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        self.job.core.saw(all, new);
        drop((self.slot, self.maps, self.frame));
        drop(self.memory);
        if had_slot {
            s.scheduler.wake();
        }
        if !s.config.is(Broken::EndIgnoresReports) {
            s.close_one(&self.job);
        }
    }
}

impl Service {
    fn send(&self, b: Batch) {
        add(&self.metrics.mine().batches, 1);
        self.channel.send(b);
        self.config.step_now("report:sent");
    }
}

struct Purge {
    map: MapId,
    jobs: Vec<Arc<Job>>,
    from: Option<Vec<u8>>,
}

fn list<'a>(ids: impl Iterator<Item = &'a u64>) -> String {
    let mut s = String::new();
    for i in ids {
        write!(s, "{}{i}", if s.is_empty() { "" } else { "," }).unwrap();
    }
    s
}

/// The second connection. It only deletes.
struct Deleter {
    s: Arc<Service>,
    c: Option<MySqlConnection>,
}

impl Deleter {
    async fn run(
        mut self,
        purge: Vec<Purge>,
        mut asked: mpsc::UnboundedReceiver<oneshot::Sender<usize>>,
    ) -> Result<(), DbError> {
        // Maps take turns, one range each.
        let mut turns: VecDeque<Purge> = purge.into();
        while let Some(mut p) = turns.pop_front() {
            let who: Vec<u64> = p.jobs.iter().map(|j| j.id).collect();
            let who = (!self.s.config.is(Broken::DeletesWholeMap)).then_some(who.as_slice());
            let next = self.range(p.map, p.from.as_deref(), who).await?;
            self.s.config.step("start:range").await;
            if next.is_some() {
                p.from = next;
                turns.push_back(p);
                continue;
            }
            for j in p.jobs {
                if j.maps_to_clean.fetch_sub(1, SeqCst) == 1
                    && !self.s.config.is(Broken::TasksBeforeDelete)
                {
                    self.s.run_tasks(&j);
                }
            }
        }
        let every = self.s.config.clean_every;
        let stop = self.s.stop.clone();
        let cleaner = self.s.cleaner.clone();
        self.clean().await?;
        loop {
            let ask = tokio::select! {
                () = stop.cancelled() => return Ok(()),
                a = asked.recv() => a,
                () = cleaner.notified() => None,
                () = tokio::time::sleep(every) => None,
            };
            let n = self.clean().await?;
            if let Some(a) = ask {
                let _ = a.send(n);
            }
        }
    }

    async fn connection(&mut self) -> Result<MySqlConnection, DbError> {
        if let Some(mut c) = self.c.take() {
            // It may have rested for longer than the server allows.
            if c.ping().await.is_ok() {
                return Ok(c);
            }
        }
        let d = &self.s.config.database;
        db::connect(d, d.port, true).await
    }

    /// Deletes one range of keys after `from`. Returns where the next one begins.
    async fn range(
        &mut self,
        map: MapId,
        from: Option<&[u8]>,
        who: Option<&[u64]>,
    ) -> Result<Option<Vec<u8>>, DbError> {
        let mut backoff = Backoff::default();
        loop {
            if self.s.stop.is_cancelled() {
                return Err(DbError::Stopped);
            }
            match self.try_range(map, from, who).await {
                Err(e) if e.is_temporary() => backoff.wait().await,
                r => return r,
            }
        }
    }

    async fn try_range(
        &mut self,
        map: MapId,
        from: Option<&[u8]>,
        who: Option<&[u64]>,
    ) -> Result<Option<Vec<u8>>, DbError> {
        let literal = |k: &[u8]| {
            let mut v = Vec::new();
            push_key(&mut v, k);
            String::from_utf8(v).unwrap()
        };
        let mut c = self.connection().await?;
        c.execute("BEGIN").await?;
        check_fence(&mut c, self.s.session, &self.s.config).await?;
        let range = from.map_or_else(|| "k >= ''".into(), |k| format!("k > {}", literal(k)));
        let within = format!("job_id = {} AND idx = {} AND {range}", map.0, map.1);
        let sql = format!(
            "SELECT k FROM unique_counts WHERE {within} ORDER BY k LIMIT 1 OFFSET {}",
            self.s.config.delete_range - 1
        );
        let next: Option<Vec<u8>> = c.fetch_optional(sql.as_str()).await?.map(|r| r.get(0));
        let mut sql = format!("DELETE FROM unique_counts WHERE {within}");
        if let Some(k) = &next {
            write!(sql, " AND k <= {}", literal(k)).unwrap();
        }
        if let Some(who) = who {
            write!(sql, " AND contributor_id IN ({})", list(who.iter())).unwrap();
        }
        let n = c.execute(sql.as_str()).await?.rows_affected();
        self.s.config.step("delete:before-commit").await;
        c.execute("COMMIT").await?;
        add(&self.s.metrics.mine().deleted_rows, n as usize);
        self.c = Some(c);
        Ok(next)
    }

    /// Removes the maps whose job, or whose tree, was cancelled, failed or is gone.
    async fn clean(&mut self) -> Result<usize, DbError> {
        let root = if self.s.config.is(Broken::CleanerIgnoresRoot) {
            ""
        } else {
            "OR r.id IS NULL OR r.state IN ('Cancelled', 'Failed')"
        };
        let search = format!(
            "SELECT m.job_id, m.idx FROM (SELECT DISTINCT job_id, idx FROM unique_counts) m LEFT \
             JOIN jobs j ON j.id = m.job_id LEFT JOIN jobs r ON r.id = COALESCE(j.root_id, j.id) \
             WHERE j.id IS NULL OR j.state IN ('Cancelled', 'Failed') {root} LIMIT 1000"
        );
        let mut n = 0;
        let mut backoff = Backoff::default();
        loop {
            let maps: Vec<MapId> = match self.find(&search).await {
                Ok(m) => m,
                Err(e) if e.is_temporary() => {
                    if self.s.stop.is_cancelled() {
                        return Err(DbError::Stopped);
                    }
                    backoff.wait().await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            if maps.is_empty() {
                return Ok(n);
            }
            for m in maps {
                while let Err(e) = self.hide(m).await {
                    if !e.is_temporary() || self.s.stop.is_cancelled() {
                        return Err(e);
                    }
                    backoff.wait().await;
                }
                self.s.config.step("clean:hidden").await;
                let mut from: Option<Vec<u8>> = None;
                loop {
                    from = self.range(m, from.as_deref(), None).await?;
                    if from.is_none() {
                        break;
                    }
                    self.s.config.step("clean:range").await;
                }
                n += 1;
            }
        }
    }

    async fn find(&mut self, search: &str) -> Result<Vec<MapId>, DbError> {
        let mut c = self.connection().await?;
        let rows = c.fetch_all(search).await?;
        self.c = Some(c);
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    /// Nobody may see a part of the map as a result.
    async fn hide(&mut self, m: MapId) -> Result<(), DbError> {
        let mut c = self.connection().await?;
        c.execute("BEGIN").await?;
        check_fence(&mut c, self.s.session, &self.s.config).await?;
        let sql = format!(
            "UPDATE aggregators SET is_final = 0 WHERE job_id = {} AND idx = {}",
            m.0, m.1
        );
        c.execute(sql.as_str()).await?;
        c.execute("COMMIT").await?;
        self.c = Some(c);
        Ok(())
    }
}

