use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write;
use std::sync::Arc;

use parking_lot::Mutex;
use sqlx::{Connection, Executor, MySqlConnection, Row};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::time::Instant;

use crate::config::Broken;
use crate::db::{self, Backoff, DbError, check_fence, push_key};
use crate::job::MapId;
use crate::metrics::add;
use crate::store::MapStore;

/// Rows to delete: those that the jobs `who` contributed to `map`.
pub struct Purge {
    pub map: MapId,
    pub who: Vec<u64>,
}

pub(crate) fn list<'a>(ids: impl Iterator<Item = &'a u64>) -> String {
    let mut s = String::new();
    for i in ids {
        write!(s, "{}{i}", if s.is_empty() { "" } else { "," }).unwrap();
    }
    s
}

/// Where pairs may be that nobody needs any more.
pub(crate) enum Rubbish {
    /// Also those whose job or aggregator is gone. This search looks at all maps.
    Anywhere,
    InTreesOf(Vec<u64>),
}

/// Tells the cleaner where to look.
#[derive(Default)]
pub struct Cleaner {
    /// `None` for anywhere.
    jobs: Mutex<BTreeSet<Option<u64>>>,
    notify: Notify,
}

impl Cleaner {
    pub(crate) fn look(&self, jobs: impl IntoIterator<Item = Option<u64>>) {
        self.jobs.lock().extend(jobs);
        self.notify.notify_one();
    }

    async fn next(&self) -> Rubbish {
        self.notify.notified().await;
        let jobs = std::mem::take(&mut *self.jobs.lock());
        jobs.into_iter().collect::<Option<Vec<_>>>().map_or(Rubbish::Anywhere, Rubbish::InTreesOf)
    }
}

/// The second connection. It only deletes.
pub(crate) struct Deleter {
    s: Arc<MapStore>,
    c: Option<MySqlConnection>,
    asked: mpsc::UnboundedReceiver<oneshot::Sender<usize>>,
}

impl Deleter {
    pub fn new(s: Arc<MapStore>, asked: mpsc::UnboundedReceiver<oneshot::Sender<usize>>) -> Self {
        Self { s, c: None, asked }
    }

    /// Deletes all of `purge`, and calls `done` for each of them.
    pub async fn purge(
        &mut self,
        purge: Vec<Purge>,
        mut done: impl FnMut(Purge),
    ) -> Result<(), DbError> {
        // Maps take turns, one range each.
        let mut turns: VecDeque<_> = purge.into_iter().map(|p| (p, None::<Vec<u8>>)).collect();
        while let Some((p, from)) = turns.pop_front() {
            let who = (!self.s.config.is(Broken::DeletesWholeMap)).then_some(p.who.as_slice());
            let next = self.range(p.map, from.as_deref(), who).await?;
            self.s.config.step("start:range").await;
            if next.is_some() {
                turns.push_back((p, next));
            } else {
                done(p);
            }
        }
        Ok(())
    }

    /// Cleans now, at regular times, and whenever somebody asks for it.
    pub async fn run(mut self) -> Result<(), DbError> {
        let every = self.s.config.clean_every;
        let cleaner = self.s.cleaner.clone();
        self.clean(&Rubbish::Anywhere).await?;
        let mut next = Instant::now() + every;
        loop {
            let (ask, rubbish) = tokio::select! {
                a = self.asked.recv() => (a, Rubbish::Anywhere),
                () = tokio::time::sleep_until(next) => (None, Rubbish::Anywhere),
                r = cleaner.next() => (None, r),
            };
            let n = self.clean(&rubbish).await?;
            if matches!(rubbish, Rubbish::Anywhere) {
                next = Instant::now() + every;
            }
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

    /// Removes the pairs of maps whose job, or whose tree, was cancelled, failed or is gone, and of
    /// those that left something else behind.
    async fn clean(&mut self, rubbish: &Rubbish) -> Result<usize, DbError> {
        let root = if self.s.config.is(Broken::CleanerIgnoresRoot) {
            ""
        } else {
            "OR r.id IS NULL OR r.state IN ('CleanupReady', 'Cancelled', 'Failed')"
        };
        let is_over = format!(
            "(j.id IS NULL OR j.state IN ('CleanupReady', 'Cancelled', 'Failed') OR a.int_value IS \
             NOT NULL OR a.state IS NOT NULL {root})"
        );
        let mut n = 0;
        match rubbish {
            Rubbish::Anywhere => {
                let search = format!(
                    "SELECT m.job_id, m.idx FROM (SELECT DISTINCT job_id, idx FROM unique_counts) \
                     m LEFT JOIN jobs j ON j.id = m.job_id LEFT JOIN jobs r ON r.id = \
                     COALESCE(j.root_id, j.id) LEFT JOIN aggregators a ON a.job_id = m.job_id AND \
                     a.idx = m.idx WHERE {is_over} LIMIT 1000"
                );
                n += self.clean_found(&search).await?;
            }
            Rubbish::InTreesOf(jobs) => {
                for jobs in jobs.chunks(500) {
                    let search = format!(
                        "WITH RECURSIVE tree (id) AS (SELECT DISTINCT COALESCE(root_id, id) FROM \
                         jobs WHERE id IN ({}) UNION ALL SELECT c.id FROM tree JOIN jobs c ON \
                         c.parent_id = tree.id) SELECT a.job_id, a.idx FROM tree JOIN jobs j ON \
                         j.id = tree.id JOIN aggregators a ON a.job_id = j.id LEFT JOIN jobs r ON \
                         r.id = COALESCE(j.root_id, j.id) WHERE {is_over} AND (SELECT 1 FROM \
                         unique_counts u WHERE u.job_id = a.job_id AND u.idx = a.idx LIMIT 1) IS \
                         NOT NULL LIMIT 1000",
                        list(jobs.iter())
                    );
                    n += self.clean_found(&search).await?;
                }
            }
        }
        Ok(n)
    }

    /// Removes the pairs of the maps that `search` finds, until it finds none.
    async fn clean_found(&mut self, search: &str) -> Result<usize, DbError> {
        let mut n = 0;
        let mut backoff = Backoff::default();
        loop {
            let maps: Vec<MapId> = match self.find(search).await {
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
            "UPDATE aggregators SET is_final = 0 WHERE job_id = {} AND idx = {} AND int_value IS \
             NULL AND state IS NULL",
            m.0, m.1
        );
        c.execute(sql.as_str()).await?;
        c.execute("COMMIT").await?;
        self.c = Some(c);
        Ok(())
    }
}

