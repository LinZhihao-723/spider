use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::Arc;

use sqlx::{Connection, Executor, MySqlConnection, Row};
use tokio::sync::{mpsc, oneshot};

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
        self.clean().await?;
        loop {
            let ask = tokio::select! {
                a = self.asked.recv() => a,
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
            "OR r.id IS NULL OR r.state IN ('CleanupReady', 'Cancelled', 'Failed')"
        };
        let search = format!(
            "SELECT m.job_id, m.idx FROM (SELECT DISTINCT job_id, idx FROM unique_counts) m LEFT \
             JOIN jobs j ON j.id = m.job_id LEFT JOIN jobs r ON r.id = COALESCE(j.root_id, j.id) \
             WHERE j.id IS NULL OR j.state IN ('CleanupReady', 'Cancelled', 'Failed') {root} LIMIT \
             1000"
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

