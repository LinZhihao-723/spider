use std::fmt::Write;
use std::time::Duration;

use sqlx::mysql::{MySqlConnectOptions, MySqlDatabaseError, MySqlPoolOptions, MySqlSslMode};
use sqlx::{ConnectOptions, Connection, Executor, MySqlConnection, MySqlPool, Row};

use crate::config::{Broken, Config, Database};
use crate::job::{JobSpec, MapId, State};

#[derive(Debug, thiserror::Error)]
pub enum DbError {
    #[error(transparent)]
    Sql(#[from] sqlx::Error),
    #[error("a newer storage session {0} took over")]
    Fenced(u64),
    #[error("{0}")]
    Corrupt(String),
    #[error("the service stopped")]
    Stopped,
}

impl DbError {
    /// The server's number of the error.
    pub fn number(&self) -> Option<u16> {
        let Self::Sql(sqlx::Error::Database(e)) = self else { return None };
        e.try_downcast_ref::<MySqlDatabaseError>().map(MySqlDatabaseError::number)
    }

    /// Whether the same statements may work later: a deadlock, a timeout, a lost connection, or a
    /// server that can't write at the moment.
    pub fn is_temporary(&self) -> bool {
        match self {
            Self::Sql(sqlx::Error::Database(_)) => matches!(
                self.number(),
                Some(
                    3 | 1020 | 1021 | 1026 | 1030 | 1037 | 1038 | 1040 | 1041 | 1053 | 1077
                        | 1114 | 1129 | 1135 | 1152 | 1156..=1161 | 1180 | 1184
                        | 1203 | 1205 | 1206 | 1213 | 1226 | 1290 | 1317 | 1461 | 1637 | 1792
                        | 1836 | 1927 | 1969 | 3024
                )
            ),
            Self::Sql(_) => true,
            Self::Fenced(_) | Self::Corrupt(_) | Self::Stopped => false,
        }
    }

    pub fn lost_connection(&self) -> bool {
        match self {
            Self::Sql(sqlx::Error::Database(_)) => {
                matches!(self.number(), Some(1053 | 1077 | 1152 | 1156..=1161 | 1184 | 1927))
            }
            _ => true,
        }
    }
}

#[must_use]
pub fn options(d: &Database, port: u16) -> MySqlConnectOptions {
    MySqlConnectOptions::new()
        .host(&d.host)
        .port(port)
        .username(&d.user)
        .password(&d.password)
        .database(&d.name)
        .ssl_mode(if d.tls { MySqlSslMode::Preferred } else { MySqlSslMode::Disabled })
        .disable_statement_logging()
}

const SESSION: &str = "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED";

/// # Errors
///
/// Forwards [`Connection`]'s errors.
pub async fn connect(d: &Database, port: u16, short: bool) -> Result<MySqlConnection, DbError> {
    let c = tokio::time::timeout(Duration::from_secs(5), async {
        let mut c = options(d, port).connect().await?;
        c.execute(SESSION).await?;
        if short {
            // The locks of a dead connection must not stay for long.
            c.execute("SET SESSION wait_timeout = 3, SESSION innodb_lock_wait_timeout = 1").await?;
        }
        Ok::<_, sqlx::Error>(c)
    })
    .await
    .map_err(|_| sqlx::Error::PoolTimedOut)??;
    Ok(c)
}

/// The largest statement that the server takes from this connection.
///
/// # Errors
///
/// * [`DbError::Corrupt`] if not even one row fits.
/// * Forwards the errors of the statement.
pub async fn largest_statement(c: &mut MySqlConnection) -> Result<usize, DbError> {
    let r = c.fetch_one("SELECT CAST(@@max_allowed_packet AS UNSIGNED)").await?;
    let n = r.get::<u64, _>(0) as usize;
    if n < 4096 {
        return Err(DbError::Corrupt(format!("max_allowed_packet is only {n} bytes")));
    }
    // One byte is the kind of the packet.
    Ok(n - 64)
}

/// # Errors
///
/// Forwards [`MySqlPoolOptions::connect_with`]'s errors.
pub async fn pool(c: &Config) -> Result<MySqlPool, DbError> {
    Ok(MySqlPoolOptions::new()
        .max_connections(c.connections)
        .min_connections(c.connections.min(4))
        .after_connect(|c, _| {
            Box::pin(async move {
                c.execute(SESSION).await?;
                c.execute("SET SESSION innodb_lock_wait_timeout = 5").await?;
                Ok(())
            })
        })
        .connect_with(options(&c.database, c.database.port))
        .await?)
}

/// Stand-ins for Spider's jobs, sessions and fence.
const STAND_INS: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS sessions (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS storage_fence (id BIGINT UNSIGNED NOT NULL PRIMARY KEY, session_id \
     BIGINT UNSIGNED NOT NULL)",
    "CREATE TABLE IF NOT EXISTS jobs (id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, \
     parent_id BIGINT UNSIGNED, root_id BIGINT UNSIGNED, state VARCHAR(20) NOT NULL, tasks INT \
     UNSIGNED NOT NULL, maps SMALLINT UNSIGNED NOT NULL, payload BIGINT UNSIGNED NOT NULL, INDEX \
     (parent_id), INDEX (root_id), INDEX (state))",
];

/// The tables of the design.
pub const SCHEMA: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS aggregators (job_id BIGINT UNSIGNED NOT NULL, idx SMALLINT UNSIGNED \
     NOT NULL, operation VARCHAR(16) NOT NULL, value_type VARCHAR(16) NOT NULL, is_final BOOLEAN \
     NOT NULL, int_value BIGINT, double_value DOUBLE, state MEDIUMBLOB, PRIMARY KEY (job_id, idx))",
    "CREATE TABLE IF NOT EXISTS aggregator_contributions (job_id BIGINT UNSIGNED NOT NULL PRIMARY \
     KEY, state BLOB NOT NULL)",
    "CREATE TABLE IF NOT EXISTS unique_counts (job_id BIGINT UNSIGNED NOT NULL, idx SMALLINT \
     UNSIGNED NOT NULL, k VARBINARY(1000) NOT NULL, contributor_id BIGINT UNSIGNED NOT NULL, n \
     BIGINT NOT NULL, PRIMARY KEY (job_id, idx, k, contributor_id))",
    "CREATE TABLE IF NOT EXISTS unique_count_batches (session_id BIGINT UNSIGNED NOT NULL, writer \
     SMALLINT UNSIGNED NOT NULL, seq BIGINT UNSIGNED NOT NULL, PRIMARY KEY (session_id, writer))",
    "CREATE OR REPLACE VIEW final_unique_counts AS SELECT u.job_id, u.idx, u.k, u.contributor_id, \
     u.n FROM unique_counts u JOIN aggregators a ON a.job_id = u.job_id AND a.idx = u.idx WHERE \
     a.is_final AND a.int_value IS NULL AND a.state IS NULL",
];

/// Creates an empty database of the given name.
///
/// # Errors
///
/// Forwards the errors of the statements.
pub async fn recreate(d: &Database) -> Result<(), DbError> {
    let mut admin = d.clone();
    admin.name = "information_schema".into();
    let mut c = options(&admin, d.port).connect().await?;
    let n = &d.name;
    c.execute(format!("DROP DATABASE IF EXISTS `{n}`").as_str()).await?;
    c.execute(format!("CREATE DATABASE `{n}`").as_str()).await?;
    c.close().await?;
    Ok(())
}

/// # Errors
///
/// * [`DbError::Fenced`] if another session holds the fence.
/// * Forwards the errors of the statement.
pub async fn check_fence(
    c: &mut MySqlConnection,
    session: u64,
    config: &Config,
) -> Result<(), DbError> {
    if config.is(Broken::NoFence) {
        return Ok(());
    }
    let sql = format!(
        "SELECT session_id FROM storage_fence WHERE id = {} LOCK IN SHARE MODE",
        config.fence_id
    );
    let s: Option<u64> = c.fetch_optional(sql.as_str()).await?.map(|r| r.get(0));
    match s {
        Some(s) if s == session => Ok(()),
        Some(s) => Err(DbError::Fenced(s)),
        None => Err(DbError::Corrupt("no fence".into())),
    }
}

/// Like [`take_fence`], and starts the numbers of the writers' batches.
///
/// # Errors
///
/// Forwards the errors of the statements.
pub async fn take_over(c: &Config) -> Result<u64, DbError> {
    let session = take_fence(c).await?;
    start_batches(c, session).await?;
    Ok(session)
}

/// Creates the tables, draws a session number and takes the fence. The fence waits until the
/// transactions of older sessions have ended.
///
/// # Errors
///
/// Forwards the errors of the statements.
pub async fn take_fence(c: &Config) -> Result<u64, DbError> {
    let mut k = connect(&c.database, c.database.port, false).await?;
    for s in STAND_INS.iter().chain(SCHEMA) {
        k.execute(*s).await?;
    }
    let sql = format!("INSERT IGNORE INTO storage_fence VALUES ({}, 0)", c.fence_id);
    k.execute(sql.as_str()).await?;
    let session = k.execute("INSERT INTO sessions VALUES ()").await?.last_insert_id();
    k.execute("SET SESSION innodb_lock_wait_timeout = 5").await?;
    if !c.is(Broken::NoFence) {
        let sql = format!(
            "UPDATE storage_fence SET session_id = GREATEST(session_id, {session}) WHERE id = {}",
            c.fence_id
        );
        let mut tries = 0;
        while let Err(e) = k.execute(sql.as_str()).await.map_err(DbError::from) {
            tries += 1;
            if !matches!(e.number(), Some(1205 | 1213)) || tries > 10 {
                return Err(e);
            }
        }
    }
    if !c.is(Broken::NoFence) {
        // This waits for the old writers too, since their transactions change these rows.
        let sql = format!("DELETE FROM unique_count_batches WHERE session_id < {session}");
        k.execute(sql.as_str()).await?;
    }
    k.close().await?;
    Ok(session)
}

/// # Errors
///
/// Forwards the errors of the statements.
pub async fn start_batches(c: &Config, session: u64) -> Result<(), DbError> {
    let mut k = connect(&c.database, c.database.port, false).await?;
    for w in 0..c.writers {
        let sql = format!("INSERT INTO unique_count_batches VALUES ({session}, {w}, 0)");
        k.execute(sql.as_str()).await?;
    }
    k.close().await?;
    Ok(())
}

/// The maps with rows that running jobs contribute to, each with these jobs.
///
/// # Errors
///
/// Forwards the errors of the statement.
pub async fn rows_of_running_jobs(c: &Config) -> Result<Vec<(MapId, Vec<u64>)>, DbError> {
    const SQL: &str = "WITH RECURSIVE up (job, owner) AS (SELECT id, id FROM jobs WHERE state IN \
                       ('Ready', 'Running') UNION ALL SELECT up.job, j.parent_id FROM up JOIN jobs \
                       j ON j.id = up.owner WHERE j.parent_id IS NOT NULL) SELECT a.job_id, a.idx, \
                       up.job, (SELECT 1 FROM unique_counts u WHERE u.job_id = a.job_id AND u.idx \
                       = a.idx LIMIT 1) FROM up JOIN aggregators a ON a.job_id = up.owner ORDER BY \
                       a.job_id, a.idx, up.job";
    let mut k = connect(&c.database, c.database.port, false).await?;
    let mut out: Vec<(MapId, Vec<u64>)> = Vec::new();
    for r in k.fetch_all(SQL).await? {
        if r.get::<Option<i64>, _>(3).is_none() {
            continue;
        }
        let map = (r.get(0), r.get(1));
        match out.last_mut() {
            Some((m, who)) if *m == map => who.push(r.get(2)),
            _ => out.push((map, vec![r.get(2)])),
        }
    }
    k.close().await?;
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct JobRow {
    pub id: u64,
    pub parent: Option<u64>,
    pub root: u64,
    pub state: State,
    pub spec: JobSpec,
}

/// All jobs of the trees that aren't over.
///
/// # Errors
///
/// Forwards the errors of the statement.
pub async fn load_jobs(p: &MySqlPool) -> Result<Vec<JobRow>, DbError> {
    let rows = p
        .fetch_all(
            "SELECT j.id, j.parent_id, COALESCE(j.root_id, j.id), j.state, j.tasks, j.maps, \
             j.payload FROM jobs j JOIN jobs r ON r.id = COALESCE(j.root_id, j.id) WHERE r.state \
             IN ('Running', 'BlockingOnChildren') ORDER BY j.id",
        )
        .await?;
    rows.iter()
        .map(|r| {
            Ok(JobRow {
                id: r.get(0),
                parent: r.get(1),
                root: r.get(2),
                state: match r.get::<&str, _>(3) {
                    "Running" => State::Running,
                    "BlockingOnChildren" => State::BlockingOnChildren,
                    "Succeeded" => State::Succeeded,
                    "Failed" => State::Failed,
                    "Cancelled" => State::Cancelled,
                    s => return Err(DbError::Corrupt(format!("state {s}"))),
                },
                spec: JobSpec { tasks: r.get(4), maps: r.get(5), payload: r.get(6) },
            })
        })
        .collect()
}

/// Inserts jobs with their aggregators. Returns their numbers.
///
/// # Errors
///
/// Forwards the errors of the statements.
pub async fn insert_jobs(
    c: &mut MySqlConnection,
    parent: Option<(u64, u64)>,
    specs: &[JobSpec],
) -> Result<Vec<u64>, DbError> {
    let mut ids = Vec::new();
    for chunk in specs.chunks(500) {
        let mut sql =
            String::from("INSERT INTO jobs (parent_id, root_id, state, tasks, maps, payload) VALUES");
        for (i, s) in chunk.iter().enumerate() {
            let (p, r) = parent
                .map_or(("NULL".into(), "NULL".into()), |(p, r)| (p.to_string(), r.to_string()));
            let comma = if i == 0 { "" } else { "," };
            write!(sql, "{comma} ({p}, {r}, 'Running', {}, {}, {})", s.tasks, s.maps, s.payload)
                .unwrap();
        }
        // One statement gets consecutive numbers.
        let first = c.execute(sql.as_str()).await?.last_insert_id();
        ids.extend(first..first + chunk.len() as u64);
        let mut sql = String::from(
            "INSERT INTO aggregators (job_id, idx, operation, value_type, is_final) VALUES",
        );
        let mut any = false;
        for (i, s) in chunk.iter().enumerate() {
            for idx in 0..s.maps {
                let comma = if any { "," } else { "" };
                write!(sql, "{comma} ({}, {idx}, 'map_sum', 'int64', 0)", first + i as u64).unwrap();
                any = true;
            }
        }
        if any {
            c.execute(sql.as_str()).await?;
        }
    }
    Ok(ids)
}

/// A key as SQL. Anything but plain text becomes a hexadecimal literal.
pub fn push_key(out: &mut Vec<u8>, k: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    if k.iter().all(|b| (0x20..0x7f).contains(b) && *b != b'\'' && *b != b'\\') {
        out.push(b'\'');
        out.extend_from_slice(k);
    } else {
        out.extend_from_slice(b"X'");
        for b in k {
            out.push(HEX[(b >> 4) as usize]);
            out.push(HEX[(b & 15) as usize]);
        }
    }
    out.push(b'\'');
}

pub struct Backoff(Duration);

impl Default for Backoff {
    fn default() -> Self {
        Self(Duration::from_millis(5))
    }
}

impl Backoff {
    pub async fn wait(&mut self) {
        tokio::time::sleep(self.0).await;
        self.0 = (self.0 * 2).min(Duration::from_millis(500));
    }
}
