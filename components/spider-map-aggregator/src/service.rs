use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use parking_lot::{Mutex, MutexGuard, RwLock};
use sqlx::{Executor, MySqlPool, Row};
use tokio::sync::{Notify, OwnedSemaphorePermit, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::channel::Channel;
use crate::config::{Broken, Config};
use crate::db::{self, Backoff, DbError, check_fence};
use crate::deleter::{Purge, list};
use crate::job::{Grant, Job, JobSpec, MapId, State, Task, Tree};
use crate::metrics::{Metrics, add};
use crate::pool::Pool;
use crate::scheduler::{Assignment, Scheduler};
use crate::store::{MapStore, Memory, RaiseError};
use crate::writer::Event;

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

/// A stand-in for Spider's storage service on top of [`MapStore`].
pub struct Service {
    pub config: Arc<Config>,
    pub session: u64,
    pub db: MySqlPool,
    pub pool: Arc<Pool>,
    pub channel: Arc<Channel>,
    pub metrics: Arc<Metrics>,
    pub scheduler: Scheduler,
    pub store: Arc<MapStore>,
    jobs: Mutex<HashMap<u64, Arc<Job>>>,
    changed: Notify,
    stop: CancellationToken,
    commits: mpsc::UnboundedSender<Commit>,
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

impl Service {
    /// Takes over the database, deletes what running jobs wrote before, and starts them again.
    ///
    /// # Errors
    ///
    /// Forwards the errors of the database.
    pub async fn start(config: Config) -> Result<Arc<Self>, DbError> {
        let mut found_before = None;
        if config.is(Broken::LooksForRowsBeforeFence) {
            let p = db::pool(&config).await?;
            found_before = Some(Self::maps_with_rows(&p, &db::load_jobs(&p).await?).await?);
        }
        let session = db::take_fence(&config).await?;
        config.step("start:fenced").await;
        let pool = db::pool(&config).await?;
        let rows = db::load_jobs(&pool).await?;
        let dirty = match found_before {
            Some(d) => d,
            None => Self::maps_with_rows(&pool, &rows).await?,
        };
        config.step("start:searched").await;

        let (commits, mut waiting) = mpsc::unbounded_channel();
        let fence_id = config.fence_id;
        let (store, mut inbox) =
            MapStore::start(config, session, fence_id, CancellationToken::new()).await?;
        let s = Arc::new(Self {
            session,
            db: pool,
            pool: store.pool.clone(),
            channel: store.channel.clone(),
            metrics: store.metrics.clone(),
            scheduler: Scheduler::new(store.config.slots),
            jobs: Mutex::default(),
            changed: Notify::new(),
            stop: store.stop.clone(),
            commits,
            config: store.config.clone(),
            store,
        });

        let x = s.clone();
        tokio::spawn(async move {
            while let Some(Some(e)) = x.stop.run_until_cancelled(inbox.recv()).await {
                match e {
                    Event::Stored(id) => {
                        if let Some(job) = x.job(id) {
                            tokio::spawn(x.clone().complete(job));
                        }
                    }
                    Event::Refused(id, _) => {
                        if let Some(job) = x.job(id) {
                            x.stop_tree(job.tree.root, Some(id));
                        }
                    }
                    Event::Fatal(_) => {}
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

        let purge = s.recover(rows, &dirty);
        let x = s.clone();
        s.store.purge_beside(purge, move |p| {
            for j in p.who.iter().filter_map(|id| x.job(*id)) {
                if j.maps_to_clean.fetch_sub(1, SeqCst) == 1
                    && !x.config.is(Broken::TasksBeforeDelete)
                {
                    x.run_tasks(&j);
                }
            }
        })?;
        Ok(s)
    }

    pub fn fatal(&self) -> Option<&String> {
        self.store.fatal()
    }

    pub async fn shut_down(&self) {
        self.store.stop().await;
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
            if self.open_jobs() == 0 || self.stop.run_until_cancelled(n).await.is_none() {
                return;
            }
        }
    }

    // ---- jobs

    fn make(&self, id: u64, spec: JobSpec, parent: Option<Arc<Job>>, tree: &Arc<Tree>, state: State) -> Arc<Job> {
        let mut maps: Vec<MapId> = (0..spec.maps).map(|i| (id, i)).collect();
        if let Some(p) = &parent {
            maps.extend_from_slice(&p.maps);
        }
        let running = matches!(state, State::Running | State::Waiting);
        let job = Arc::new(Job {
            id,
            spec,
            parent,
            tree: tree.clone(),
            shared: self.store.job(id, maps, u64::from(spec.tasks)),
            live: RwLock::new(state),
            tasks: (0..if running { spec.tasks } else { 0 })
                .map(|_| Mutex::new(Task::default()))
                .collect(),
            children: Mutex::default(),
            open_children: AtomicUsize::new(0),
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
            if l.is_over() {
                return;
            }
            *l = State::Running;
        }
        if job.spec.tasks == 0 {
            self.store.end(job.shared.clone());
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
        let mut purge: BTreeMap<MapId, Vec<u64>> = BTreeMap::new();
        for j in made.values() {
            if j.state() != State::Waiting {
                continue;
            }
            for m in &j.maps {
                if dirty.contains(m) && !self.config.is(Broken::OldRowsKept) {
                    j.maps_to_clean.fetch_add(1, SeqCst);
                    purge.entry(*m).or_default().push(j.id);
                }
            }
            if j.maps_to_clean.load(SeqCst) == 0 || self.config.is(Broken::TasksBeforeDelete) {
                self.run_tasks(j);
            }
        }
        purge.into_iter().map(|(map, who)| Purge { map, who }).collect()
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
                *j.live.write() = State::Succeeded;
                if let Some(p) = &j.parent {
                    p.open_children.fetch_sub(1, SeqCst);
                }
                debug_assert!(i == 0 || j.open_children.load(SeqCst) == 0);
            }
            if over.last().unwrap().parent.is_none() {
                self.forget(&tree);
            }
        } else {
            *job.live.write() = State::BlockingOnChildren;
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
                    self.store.fail(&e);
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
        {
            let mut l = j.live.write();
            if !l.is_over() {
                *l = State::Cancelled;
            }
        }
        self.store.cancel(j);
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
                        x.store.fail(&e);
                        return false;
                    }
                }
            };
            x.config.step("cancel:committed").await;
            x.forget(&tree);
            x.store.notify_cleaner();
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
        let give = |permits: Vec<OwnedSemaphorePermit>| {
            let mut t = task.lock();
            let Some(i) = t.instances.iter_mut().find(|i| i.id == a.instance) else {
                return GrantAnswer::Gone;
            };
            if !i.busy && i.grant.as_ref().is_none_or(|g| g.bytes < bytes) {
                i.grant = Some(Grant { bytes, permits });
            }
            GrantAnswer::Granted
        };
        if has() == Some(false) {
            if let Some(p) = self.store.large_memory_now(core, bytes) {
                return give(p);
            }
        }
        let ends = || match has() {
            None => Some(GrantAnswer::Gone),
            Some(true) => Some(GrantAnswer::Granted),
            Some(false) => (!self.has_slot(a)).then_some(GrantAnswer::PutBack),
        };
        match self.store.large_memory(&a.job, bytes, ends).await {
            Ok(p) => give(p),
            Err(end) => end.unwrap_or(GrantAnswer::Gone),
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
        let mut granted = Vec::new();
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
                        Some(g) if g.bytes >= size => granted = g.permits,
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
        let memory = if size > self.config.inline_bytes {
            Memory::large(granted)
        } else {
            let Some(m) = self.store.small_memory(size) else { return Answer::Busy };
            m
        };
        let prepared = match self.store.decode(&job.shared, frame, memory) {
            Ok(p) => p,
            Err(e) => return self.refuse(a, &e),
        };
        let slot;
        let raised = {
            let live = job.live.read();
            if *live != State::Running {
                return Answer::Stale;
            }
            let mut t = task.lock();
            let counted = match t.done {
                Some(i) if i == a.instance && again => true,
                Some(i) if i == a.instance => return Answer::Duplicate,
                Some(_) => return Answer::Stale,
                None => false,
            };
            let at = t.instances.iter().position(|i| i.id == a.instance);
            if !counted && at.is_none() {
                return Answer::Stale;
            }
            let raised = match prepared.raise() {
                Ok(r) => r,
                Err(RaiseError::Over) => return Answer::Stale,
                Err(e @ RaiseError::Overflow) => {
                    drop((t, live));
                    return self.refuse(a, &e.to_string());
                }
            };
            if counted {
                slot = None;
                job.open.fetch_add(1, SeqCst);
            } else {
                t.done = Some(a.instance);
                slot = t.instances.swap_remove(at.unwrap()).slot;
                // Grants and slots of the other instances end.
                t.instances = Vec::new();
                if !children.is_empty() {
                    job.children.lock().extend(children.iter().map(|c| (a.task, *c)));
                }
            }
            raised
        };
        let s = self.clone();
        let applied = raised.apply_then(move || {
            if slot.is_some() {
                drop(slot);
                s.scheduler.wake();
            }
        });
        applied.await;
        Answer::Accepted
    }

    fn refuse(&self, a: &Assignment, why: &str) -> Answer {
        a.job.tasks[a.task as usize].lock().instances.retain(|i| i.id != a.instance);
        self.scheduler.wake();
        Answer::Refused(why.into())
    }

    pub fn free_report_memory(&self) -> (usize, usize, usize) {
        self.store.free_report_memory()
    }

    /// Runs the cleaner now. Returns the number of maps that it removed.
    pub async fn clean(&self) -> usize {
        self.store.clean().await
    }
}
