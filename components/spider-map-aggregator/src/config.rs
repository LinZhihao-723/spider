use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

/// Where the database is.
#[derive(Clone, Debug)]
pub struct Database {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub password: String,
    pub name: String,
    /// The writer's own port, for a proxy that breaks connections.
    pub writer_port: Option<u16>,
    /// Whether connections are encrypted if the server can.
    pub tls: bool,
}

/// The mistakes of the design's model, to check that the tests find them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broken {
    OldRowsKept,
    TasksBeforeDelete,
    LooksForRowsBeforeFence,
    OneRowPerKey,
    DeletesWholeMap,
    NoBatchNumber,
    NoFence,
    EndIgnoresReports,
    EndIgnoresWriter,
    RepeatedReportCounts,
    CleanerIgnoresRoot,
    PartsNotCounted,
    PairsNotHeld,
}

pub type Hook =
    Arc<dyn Fn(&'static str) -> Option<Pin<Box<dyn Future<Output = ()> + Send>>> + Send + Sync>;

#[derive(Clone)]
pub struct Config {
    pub database: Database,
    /// The row of `storage_fence` that holds the session.
    pub fence_id: u64,
    pub cache_bytes: usize,
    pub small_report_bytes: usize,
    pub large_report_bytes: usize,
    /// For large reports that wait for their part of `large_report_bytes`, beside the limit.
    pub waiting_report_bytes: usize,
    pub channel_bytes: usize,
    /// Of all writers together.
    pub writer_bytes: usize,
    /// Connections that store the rows of ended jobs. Only the first one stores evicted rows, and the
    /// others only work while the waiting rows fill a transaction.
    pub writers: usize,
    /// Reports up to this size need no grant.
    pub inline_bytes: usize,
    pub caches_at_once: usize,
    /// The most parts of a cache, a power of two: one lock up to 64 KiB, then 16, 64, 256 and so on.
    /// With 1, a cache keeps its one lock whatever its size.
    pub parts: usize,
    /// `tokio::sync::RwLock` for the parts, otherwise the one of `parking_lot`.
    pub tokio_locks: bool,
    /// Tasks of slowed jobs that may run at once. `None` turns the rule off.
    pub slots: Option<usize>,
    pub rows_per_transaction: usize,
    pub rows_per_turn: usize,
    pub evicted_rows_per_transaction: usize,
    pub evicted_rows_per_second: usize,
    /// How often a row counts against that limit if most keys of its job are new.
    pub sparse_row_cost: usize,
    /// A transaction of the writer that takes longer is given up and divided.
    pub transaction_limit: Duration,
    /// Jobs that leave `Running` in one transaction, if so many wait.
    pub jobs_per_commit: usize,
    pub delete_range: usize,
    pub connections: u32,
    pub clean_every: Duration,
    pub measure_locks: bool,
    pub broken: Option<Broken>,
    /// Called at named steps. A returned future is awaited, where the step can wait.
    pub hook: Option<Hook>,
}

pub const PLACE: usize = 64 << 10;
/// The least memory of a writer.
const WRITER: usize = 1 << 20;

impl Config {
    /// The shares of the design for one limit.
    #[must_use]
    pub fn new(database: Database, limit: usize) -> Self {
        let writers = (limit / 32 / WRITER).clamp(1, 4);
        let writer = if writers == 1 { WRITER } else { limit / 32 };
        let channel = (limit / 16).max(4 * PLACE);
        let cache_bytes = limit.saturating_sub(limit / 4 + channel + writer);
        Self {
            database,
            fence_id: 0,
            cache_bytes,
            small_report_bytes: limit / 8,
            large_report_bytes: limit / 8,
            waiting_report_bytes: limit / 2,
            channel_bytes: channel,
            writer_bytes: writer,
            writers,
            inline_bytes: 32 << 10,
            caches_at_once: 1024,
            // A part has at most 1 MiB, and one job may need all of the memory.
            parts: (cache_bytes >> 19).next_power_of_two().clamp(64, 1 << 12),
            tokio_locks: false,
            slots: Some(32),
            rows_per_transaction: 10_000,
            rows_per_turn: 2_000,
            evicted_rows_per_transaction: 1_000,
            evicted_rows_per_second: 200_000,
            sparse_row_cost: 4,
            transaction_limit: Duration::from_secs(30),
            jobs_per_commit: 100,
            delete_range: 10_000,
            connections: 16,
            clean_every: Duration::from_secs(600),
            measure_locks: false,
            broken: None,
            hook: None,
        }
    }

    #[must_use]
    pub fn limit(&self) -> usize {
        self.cache_bytes
            + self.small_report_bytes
            + self.large_report_bytes
            + self.channel_bytes
            + self.writer_bytes
    }

    /// The memory of one writer.
    #[must_use]
    pub fn one_writer(&self) -> usize {
        self.writer_bytes / self.writers
    }

    /// The most rows that a writer has room for in one transaction.
    #[must_use]
    pub fn most_rows(&self) -> usize {
        (self.one_writer() * 5 / 32 / crate::writer::ROW).min(self.rows_per_transaction).max(1)
    }

    /// The largest report that is accepted. Reports are counted twice.
    #[must_use]
    pub fn max_report(&self) -> usize {
        (10 << 20).min(self.large_report_bytes / 2)
    }

    #[must_use]
    pub fn is(&self, b: Broken) -> bool {
        self.broken == Some(b)
    }

    pub async fn step(&self, name: &'static str) {
        if let Some(f) = self.hook.as_ref().and_then(|h| h(name)) {
            f.await;
        }
    }

    /// For steps in code that can't wait.
    pub fn step_now(&self, name: &'static str) {
        if let Some(h) = &self.hook {
            drop(h(name));
        }
    }
}
