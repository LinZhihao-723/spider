use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::time::Duration;

use sqlx::mysql::MySqlArguments;
use sqlx::{Arguments, Connection, Executor, MySqlConnection, Row};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::cache::CacheKey;
use crate::channel::{Batch, Channel, Ended, Unit, Used, Work};
use crate::config::{Broken, Config};
use crate::db::{Backoff, DbError, check_fence, connect, largest_statement, push_key};
use crate::deleter::Cleaner;
use crate::job::JobCore;
use crate::map::MAX_KEY;
use crate::metrics::{Metrics, add};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Everything that the job contributed is stored.
    Stored(u64),
    /// The database refuses a row of the job.
    Refused(u64, String),
    /// The store has stopped because of an error.
    Fatal(String),
}

const INSERT: &[u8] = b"INSERT INTO unique_counts VALUES ";
/// Used while transactions take too long: a statement that nobody waits for any more goes on in the
/// server until its end.
const ROWS_PER_STATEMENT: usize = 1000;
/// The rows of the prepared statements. What remains goes as text.
const PREPARED: [usize; 2] = [1000, 200];
/// A row beside its key: in `Rows::data`, and at most as values of a prepared statement.
const DATA_ROW: usize = 26;
const BINARY_ROW: usize = 48;
const UPSERT: &[u8] = b" ON DUPLICATE KEY UPDATE n = n + VALUES(n)";

/// What a row of a transaction takes beside `Rows::data`.
pub const ROW: usize = size_of::<Ref>() + size_of::<(u32, u32)>() + size_of::<u32>();

struct Ref {
    map: CacheKey,
    key: *const [u8],
    n: i64,
    job: u32,
}

/// One transaction, so that the memory of caches and batches isn't needed any more.
#[derive(Default)]
struct Rows {
    /// For each row the job, contributor, number, index of the map and key.
    data: Vec<u8>,
    /// The end of each row in `data`, and the place of its job in `jobs`.
    ends: Vec<(u32, u32)>,
    jobs: Vec<JobPart>,
}

impl Rows {
    fn get(&self, i: usize) -> (&[u8], CacheKey, i64) {
        let from = i.checked_sub(1).map_or(0, |i| self.ends[i].0 as usize);
        let r = &self.data[from..self.ends[i].0 as usize];
        let number = |at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
        let idx = u16::from_le_bytes([r[24], r[25]]);
        let map = CacheKey { job: number(0), idx, contributor: number(8) };
        (&r[DATA_ROW..], map, number(16) as i64)
    }
}

struct JobPart {
    core: Arc<JobCore>,
    /// Batches and rests that are stored completely with this transaction.
    finished: usize,
    /// Their places in the channel are free again afterwards.
    batches: Vec<Batch>,
}

enum StoreError {
    Refused(String),
    Fatal(DbError),
}

pub struct Writer {
    pub config: Arc<Config>,
    pub channel: Arc<Channel>,
    pub metrics: Arc<Metrics>,
    pub events: UnboundedSender<Event>,
    pub stop: CancellationToken,
    pub cleaner: Arc<Cleaner>,
    pub session: u64,
    /// The first writer is 0.
    number: usize,
    seq: u64,
    /// With the largest statement that it takes.
    connection: Option<(MySqlConnection, usize)>,
    /// The most rows of a transaction, after some took too long.
    most_rows: usize,
    statement: Vec<u8>,
    prepared: [String; 2],
    /// The rows of one try.
    todo: Vec<u32>,
    refs: Vec<Ref>,
    rows: Rows,
    /// Rows of the last `back` that don't count against the limit of rows per second.
    free_rows: usize,
}

// SAFETY: the pointers in `refs` are only used in `copy`, which doesn't wait and empties it.
unsafe impl Send for Ref {}

impl Writer {
    #[must_use]
    pub fn new(
        config: Arc<Config>,
        channel: Arc<Channel>,
        metrics: Arc<Metrics>,
        events: UnboundedSender<Event>,
        stop: CancellationToken,
        cleaner: Arc<Cleaner>,
        session: u64,
        number: usize,
    ) -> Self {
        Self {
            config,
            channel,
            metrics,
            events,
            stop,
            cleaner,
            session,
            number,
            seq: 0,
            connection: None,
            most_rows: usize::MAX,
            statement: Vec::new(),
            prepared: PREPARED.map(prepared),
            todo: Vec::new(),
            refs: Vec::new(),
            rows: Rows::default(),
            free_rows: 0,
        }
    }

    // The references, the rows, the statement and its copies in the connection share the writer's
    // memory: 5/32 + 9/32 + 4/32 + 14/32.
    fn statement_bytes(&self) -> usize {
        self.config.one_writer() / 8
    }
    fn data_bytes(&self) -> usize {
        self.config.one_writer() * 9 / 32
    }

    /// Runs until the service stops or loses the fence.
    ///
    /// # Errors
    ///
    /// * [`DbError::Fenced`] if a newer session took over.
    /// * [`DbError::Corrupt`] if the stored batch number is impossible.
    pub async fn run(mut self) -> Result<(), DbError> {
        self.statement.reserve_exact(self.statement_bytes());
        self.rows.data.reserve_exact(self.data_bytes());
        let refs = self.config.most_rows();
        self.refs.reserve_exact(refs);
        self.rows.ends.reserve_exact(refs);
        self.todo.reserve_exact(refs);
        loop {
            let work = tokio::select! {
                biased;
                () = self.stop.cancelled() => return Err(DbError::Stopped),
                w = self.channel.next(&self.config, Duration::from_secs(1)), if self.number == 0 => w,
                w = self.channel.next_front(&self.config, Duration::from_secs(1)), if self.number > 0 => w,
            };
            match work {
                Work::Nothing if self.number > 0 => {
                    if let Some((c, _)) = self.connection.take() {
                        let _ = tokio::time::timeout(Duration::from_secs(1), c.close()).await;
                    }
                }
                Work::Nothing => {
                    // The server closes connections that rest for 3 s.
                    if let Some((c, _)) = &mut self.connection {
                        if !matches!(
                            tokio::time::timeout(Duration::from_secs(1), c.ping()).await,
                            Ok(Ok(()))
                        ) {
                            self.connection = None;
                        }
                    }
                }
                Work::Front(jobs) => {
                    let (used, untouched) = self.front(jobs);
                    self.channel.put_back_front(used, untouched);
                    let m = self.metrics.clone();
                    add(&m.mine().front_tx, 1);
                    add(&m.mine().front_rows, self.rows.ends.len());
                    self.store_all().await?;
                }
                Work::Back(units) => {
                    let (used, untouched) = self.back(units);
                    let n = self.rows.ends.len();
                    let per_second = self.config.evicted_rows_per_second as f64;
                    let dear: Vec<bool> = self.rows.jobs.iter().map(|j| j.core.is_sparse()).collect();
                    let dear = self.rows.ends.iter().filter(|r| dear[r.1 as usize]).count();
                    let cost = n - self.free_rows + dear * (self.config.sparse_row_cost - 1);
                    let pause = Duration::from_secs_f64(cost as f64 / per_second);
                    self.channel.rest_until(Instant::now() + pause);
                    self.channel.put_back(used, untouched);
                    let m = self.metrics.clone();
                    add(&m.mine().back_tx, 1);
                    add(&m.mine().back_rows, n);
                    self.store_all().await?;
                }
            }
        }
    }

    fn job(&mut self, core: &Arc<JobCore>) -> usize {
        // Jobs come in runs, and there are at most some thousands.
        if let Some(i) = self.rows.jobs.iter().rposition(|j| Arc::ptr_eq(&j.core, core)) {
            return i;
        }
        self.rows.jobs.push(JobPart { core: core.clone(), finished: 0, batches: Vec::new() });
        self.rows.jobs.len() - 1
    }

    /// Takes rows of `e` until `most` rows or the memory is used up. Returns how many.
    fn take_ended(&mut self, e: &mut Ended, job: usize, most: usize, bytes: &mut usize) -> usize {
        let mut n = 0;
        'maps: for d in &mut e.maps {
            let map = d.cache.key;
            while n < most && *bytes > DATA_ROW + MAX_KEY {
                let Some((k, v)) = d.next() else { continue 'maps };
                *bytes -= DATA_ROW + k.len();
                self.refs.push(Ref { map, key: k, n: v, job: job as u32 });
                n += 1;
            }
            break;
        }
        n
    }

    /// Returns the jobs that have rows left, and those that it had no room for.
    fn front(&mut self, jobs: Vec<Ended>) -> (Vec<Ended>, Vec<Ended>) {
        self.rows.jobs.clear();
        let most = self.refs.capacity().min(self.config.rows_per_transaction);
        let mut bytes = self.data_bytes();
        let mut turns: std::collections::VecDeque<_> = jobs
            .into_iter()
            .map(|e| {
                self.rows.jobs.push(JobPart {
                    core: e.core.clone(),
                    finished: 0,
                    batches: Vec::new(),
                });
                (e, self.rows.jobs.len() - 1, false)
            })
            .collect();
        let mut over = Vec::new();
        while self.refs.len() < most && bytes > DATA_ROW + MAX_KEY {
            let Some((mut e, j, _)) = turns.pop_front() else { break };
            let turn = self.config.rows_per_turn.min(most - self.refs.len());
            self.take_ended(&mut e, j, turn, &mut bytes);
            if e.maps.iter().all(crate::cache::Drain::is_done) {
                self.rows.jobs[j].finished += 1;
                over.push(e);
            } else {
                turns.push_back((e, j, true));
            }
        }
        self.copy();
        drop(over);
        let (mut used, mut untouched) = (Vec::new(), Vec::new());
        for (e, j, touched) in turns {
            if touched {
                // Another writer may store the last rows before this one is done.
                if !self.config.is(Broken::PartsNotCounted) {
                    e.core.unstored.fetch_add(1, SeqCst);
                    self.rows.jobs[j].finished += 1;
                }
                used.push(e);
            } else {
                untouched.push(e);
            }
        }
        (used, untouched)
    }

    fn back(&mut self, units: Vec<Unit>) -> (Vec<Used>, Vec<Unit>) {
        self.rows.jobs.clear();
        self.free_rows = 0;
        let most = self.refs.capacity().min(self.config.evicted_rows_per_transaction);
        let mut bytes = self.data_bytes();
        let (mut used, mut untouched) = (Vec::new(), Vec::new());
        let (mut over, mut done) = (Vec::new(), Vec::new());
        for u in units {
            let from = self.refs.len();
            if from >= most || bytes <= DATA_ROW + MAX_KEY {
                untouched.push(u);
                continue;
            }
            let (id, rest) = match u {
                Unit::Batch(mut b) => {
                    let id = b.cache.core.id;
                    let job = self.job(&b.cache.core.clone());
                    let map = b.cache.key;
                    while self.refs.len() < most && bytes > DATA_ROW + MAX_KEY {
                        let Some((k, n)) = b.next() else { break };
                        bytes -= DATA_ROW + k.len();
                        self.refs.push(Ref { map, key: k, n, job: job as u32 });
                    }
                    if b.is_done() {
                        done.push((job, b));
                        (id, None)
                    } else {
                        (id, Some(Unit::Batch(b)))
                    }
                }
                Unit::Ended(mut e) => {
                    let id = e.core.id;
                    let job = self.job(&e.core.clone());
                    let most = most - self.refs.len();
                    let n = self.take_ended(&mut e, job, most, &mut bytes);
                    // These rows are written once, whatever the size of the cache.
                    if !e.core.is_sparse() {
                        self.free_rows += n;
                    }
                    if e.maps.iter().all(crate::cache::Drain::is_done) {
                        self.rows.jobs[job].finished += 1;
                        over.push(e);
                        (id, None)
                    } else {
                        (id, Some(Unit::Ended(e)))
                    }
                }
            };
            // A job that only got the end of a transaction has the next one too.
            let turn_is_over = rest.is_none() || from <= self.refs.len() - from;
            used.push(Used { job: id, rest, turn_is_over });
        }
        self.copy();
        drop(over);
        for (j, b) in done {
            self.rows.jobs[j].finished += 1;
            self.rows.jobs[j].batches.push(b);
        }
        (used, untouched)
    }

    /// Copies `refs` in the order of the primary key.
    fn copy(&mut self) {
        self.refs.sort_unstable_by(|a, b| {
            let k = |r: &Ref| (r.map.job, r.map.idx);
            // SAFETY: the callers still own the blocks and batches that hold the keys.
            k(a).cmp(&k(b))
                .then_with(|| unsafe { (*a.key).cmp(&*b.key) })
                .then(a.map.contributor.cmp(&b.map.contributor))
        });
        self.rows.data.clear();
        self.rows.ends.clear();
        for r in self.refs.drain(..) {
            let d = &mut self.rows.data;
            d.extend_from_slice(&r.map.job.to_le_bytes());
            d.extend_from_slice(&r.map.contributor.to_le_bytes());
            d.extend_from_slice(&r.n.to_le_bytes());
            d.extend_from_slice(&r.map.idx.to_le_bytes());
            d.extend_from_slice(unsafe { &*r.key });
            self.rows.ends.push((d.len() as u32, r.job));
        }
    }

    fn contributor(&self, map: &CacheKey) -> u64 {
        if self.config.is(Broken::OneRowPerKey) { map.job } else { map.contributor }
    }

    async fn store_all(&mut self) -> Result<(), DbError> {
        self.config.step("writer:taken").await;
        let mut refused: Vec<(usize, String)> = Vec::new();
        match self.store(0, None).await {
            Ok(()) => {}
            Err((_, StoreError::Fatal(e))) => return Err(e),
            Err((from, StoreError::Refused(_))) => {
                for j in 0..self.rows.jobs.len() {
                    match self.store(from, Some(j as u32)).await {
                        Ok(()) => {}
                        Err((_, StoreError::Fatal(e))) => return Err(e),
                        Err((_, StoreError::Refused(why))) => refused.push((j, why)),
                    }
                }
            }
        }
        let mut late = Vec::new();
        for (i, j) in std::mem::take(&mut self.rows.jobs).into_iter().enumerate() {
            drop(j.batches);
            if j.core.is_cancelled() {
                late.push(Some(j.core.id));
            } else if let Some(r) = refused.iter().find(|r| r.0 == i) {
                let _ = self.events.send(Event::Refused(j.core.id, r.1.clone()));
            } else if j.finished > 0 && j.core.stored(j.finished) {
                let _ = self.events.send(Event::Stored(j.core.id));
            }
        }
        if !late.is_empty() {
            self.cleaner.look(late);
        }
        self.config.step("writer:stored").await;
        Ok(())
    }

    /// The end of the next transaction, which has at most `most` rows. `None` if there is no row
    /// from `from` on.
    fn until(&self, from: usize, only: Option<u32>, most: usize) -> Option<usize> {
        let rows = self.rows.ends[from..].iter().enumerate();
        let mut mine = rows.filter(|(_, r)| only.is_none_or(|o| o == r.1));
        let first = mine.next()?.0;
        Some(from + 1 + mine.take(most - 1).last().map_or(first, |l| l.0))
    }

    /// Stores all rows from `from` on, or those of one job, exactly once, however often it has to
    /// try. An error comes with the row up to which everything is stored.
    async fn store(
        &mut self,
        mut from: usize,
        only: Option<u32>,
    ) -> Result<(), (usize, StoreError)> {
        let stop = self.stop.clone();
        let mut backoff = Backoff::default();
        // Whether an earlier COMMIT of these rows may have taken effect.
        let mut doubt = false;
        let Some(mut to) = self.until(from, only, self.most_rows) else { return Ok(()) };
        loop {
            let fatal = |e| Err((from, StoreError::Fatal(e)));
            if stop.is_cancelled() {
                return fatal(DbError::Stopped);
            }
            let (mut c, largest) = match self.connection.take() {
                Some(c) => c,
                None => match connection(self.config.clone()).await {
                    Ok(c) => c,
                    Err(e @ DbError::Corrupt(_)) => return fatal(e),
                    Err(_) => {
                        backoff.wait().await;
                        continue;
                    }
                },
            };
            let mut committing = false;
            let limit = self.config.transaction_limit;
            let start = Instant::now();
            let r = tokio::select! {
                biased;
                () = stop.cancelled() => return fatal(DbError::Stopped),
                r = tokio::time::timeout(
                    limit,
                    self.attempt(&mut c, largest, from..to, only, &mut committing, &mut doubt),
                ) => r,
            };
            let too_slow = r.is_err();
            let e = match r {
                Ok(Ok(())) => {
                    self.connection = Some((c, largest));
                    self.seq += 1;
                    if start.elapsed() < limit / 4 {
                        self.most_rows = self.most_rows.saturating_mul(2);
                    }
                    (doubt, backoff) = (false, Backoff::default());
                    from = to;
                    match self.until(from, only, self.most_rows) {
                        Some(t) => to = t,
                        None => return Ok(()),
                    }
                    continue;
                }
                Ok(Err(e)) => e,
                Err(_) => DbError::Sql(sqlx::Error::PoolTimedOut),
            };
            if matches!(e, DbError::Fenced(_) | DbError::Corrupt(_)) {
                return fatal(e);
            }
            // Without the answer to a COMMIT, only the number can tell what happened.
            let refused = !doubt && !e.is_temporary();
            if !e.lost_connection() && !committing {
                let r = tokio::time::timeout(Duration::from_secs(5), c.execute("ROLLBACK")).await;
                if matches!(r, Ok(Ok(_))) {
                    self.connection = Some((c, largest));
                }
            }
            if refused {
                return Err((from, StoreError::Refused(e.to_string())));
            }
            // The number belongs to these rows as long as they may be stored already.
            if too_slow && !doubt {
                self.most_rows = ((to - from).min(self.most_rows) / 4).max(1);
                to = self.until(from, only, self.most_rows).unwrap();
            }
            add(&self.metrics.mine().repeats, 1);
            backoff.wait().await;
        }
    }

    async fn attempt(
        &mut self,
        c: &mut MySqlConnection,
        largest: usize,
        rows: std::ops::Range<usize>,
        only: Option<u32>,
        committing: &mut bool,
        doubt: &mut bool,
    ) -> Result<(), DbError> {
        let seq = self.seq + 1;
        c.execute("BEGIN").await?;
        check_fence(c, self.session, &self.config).await?;
        self.config.step("writer:begun").await;
        if !self.config.is(Broken::NoBatchNumber) {
            let sql = format!(
                "UPDATE unique_count_batches SET seq = {seq} WHERE session_id = {} AND writer = {} \
                 AND seq = {}",
                self.session,
                self.number,
                seq - 1
            );
            if c.execute(sql.as_str()).await?.rows_affected() == 0 {
                let sql = format!(
                    "SELECT seq FROM unique_count_batches WHERE session_id = {} AND writer = {}",
                    self.session, self.number
                );
                let s: Option<u64> = c.fetch_optional(sql.as_str()).await?.map(|r| r.get(0));
                if s != Some(seq) {
                    return Err(DbError::Corrupt(format!("batch {seq}, stored {s:?}")));
                }
                c.execute("ROLLBACK").await?;
                self.metrics.mine().already.fetch_add(1, Relaxed);
                return Ok(());
            }
        }
        // The transaction of the earlier try is over now, since it held the same row.
        *doubt = false;
        let most = self.statement_bytes().min(largest) - UPSERT.len();
        let slow = self.most_rows < self.config.rows_per_transaction;
        let most_rows = if slow { ROWS_PER_STATEMENT } else { usize::MAX };
        self.todo.clear();
        let mine = |i: &u32| only.is_none_or(|o| o == self.rows.ends[*i as usize].1);
        self.todo.extend((rows.start as u32..rows.end as u32).filter(mine));
        let mut at = 0;
        while at < self.todo.len() {
            let left = &self.todo[at..];
            let size = |i: &u32| BINARY_ROW + self.rows.get(*i as usize).0.len();
            let prepared = PREPARED.iter().position(|n| {
                *n <= left.len().min(most_rows) && left[..*n].iter().map(size).sum::<usize>() <= most
            });
            if let Some(p) = prepared {
                let n = PREPARED[p];
                let mut values = MySqlArguments::default();
                values.reserve(5 * n, left[..n].iter().map(size).sum());
                for i in &left[..n] {
                    let (key, map, v) = self.rows.get(*i as usize);
                    let by = self.contributor(&map);
                    let r = values
                        .add(map.job)
                        .and_then(|()| values.add(map.idx))
                        .and_then(|()| values.add(key))
                        .and_then(|()| values.add(by))
                        .and_then(|()| values.add(v));
                    r.map_err(sqlx::Error::Encode)?;
                }
                c.execute(sqlx::query_with(&self.prepared[p], values)).await?;
                at += n;
                continue;
            }
            self.statement.clear();
            self.statement.extend_from_slice(INSERT);
            let mut n = 0;
            for i in left.iter().take(most_rows) {
                let (key, map, v) = self.rows.get(*i as usize);
                if n > 0 && self.statement.len() + text_size(key) > most {
                    break;
                }
                let by = self.contributor(&map);
                let t = &mut self.statement;
                write!(t, "{}({},{},", if n == 0 { "" } else { "," }, map.job, map.idx).unwrap();
                push_key(t, key);
                write!(t, ",{by},{v})").unwrap();
                n += 1;
            }
            self.statement.extend_from_slice(UPSERT);
            // SAFETY: numbers, printable ASCII and hexadecimal digits.
            let sql = unsafe { std::str::from_utf8_unchecked(&self.statement) };
            c.execute(sqlx::raw_sql(sql)).await?;
            at += n;
        }
        self.config.step("writer:inserted").await;
        (*committing, *doubt) = (true, true);
        c.execute("COMMIT").await?;
        self.config.step("writer:committed").await;
        Ok(())
    }
}

async fn connection(config: Arc<Config>) -> Result<(MySqlConnection, usize), DbError> {
    let d = &config.database;
    let mut c = connect(d, d.writer_port.unwrap_or(d.port), true).await?;
    let largest = tokio::time::timeout(Duration::from_secs(5), largest_statement(&mut c)).await;
    let largest = largest.map_err(|_| sqlx::Error::PoolTimedOut)??;
    Ok((c, largest))
}

fn prepared(rows: usize) -> String {
    let mut s = String::from("INSERT INTO unique_counts VALUES ");
    for i in 0..rows {
        s.push_str(if i == 0 { "(?,?,?,?,?)" } else { ",(?,?,?,?,?)" });
    }
    s + std::str::from_utf8(UPSERT).unwrap()
}

/// At most what a row takes as text.
fn text_size(k: &[u8]) -> usize {
    2 * k.len() + 80
}
