mod batch;
#[cfg(test)]
mod batch_semantics_tests;
mod execution_manager;
mod fence;
mod guarded_connection;
mod job;
mod job_id;
#[cfg(any(test, feature = "test-hooks"))]
mod leak_check;
mod manual_transaction;
mod merged_payload;
mod map_query;
mod mysql_error;
mod resource_group;
mod root_creation;
mod scheduler;
mod schema;
mod slow_command;
mod tree_transition;

use std::time::Duration;

use const_format::formatcp;
use secrecy::ExposeSecret;
use spider_core::types::id::SessionId;
use sqlx::ConnectOptions;
use sqlx::Executor;
use sqlx::MySqlPool;
use sqlx::mysql::MySqlPoolOptions;

use crate::config::DatabaseConfig;
use crate::config::PayloadTransport;
use crate::db::DbError;
use crate::db::DbStorage;
use crate::db::SessionManagement;
use crate::db::mariadb::fence::DEFAULT_FENCE_ID;
use crate::db::mariadb::fence::bump_fence;
use crate::db::mariadb::job_id::raise_job_id_counter;
#[cfg(any(test, feature = "test-hooks"))]
pub use crate::db::mariadb::leak_check::LEAKED_TRANSACTION_CHECK_QUERY;
#[cfg(any(test, feature = "test-hooks"))]
pub use crate::db::mariadb::leak_check::num_leaked_transactions;
use crate::db::mariadb::resource_group::KnownResourceGroups;
use crate::db::mariadb::guarded_connection::GuardedConnection;
use crate::db::mariadb::map_query::MapQueryPermits;
use crate::db::mariadb::schema::SESSIONS_TABLE_NAME;
use crate::db::mariadb::schema::STORAGE_FENCE_TABLE_NAME;
use crate::db::mariadb::schema::add_missing_columns;
use crate::db::mariadb::schema::create_tables;
use crate::db::mariadb::tree_transition::MAX_STATEMENT_OVERHEAD;
use crate::db::mariadb::tree_transition::MAX_STATEMENT_PAYLOAD;

/// A cloneable storage connector for `MariaDB` database that implements Spider's DB protocols.
#[derive(Clone)]
pub struct MariaDbStorageConnector {
    pool: MySqlPool,
    session_id: SessionId,
    fence_id: u64,
    max_statement_payload: u64,
    max_row_payload: u64,
    payload_transport: PayloadTransport,
    known_resource_groups: KnownResourceGroups,

    map_query_permits: MapQueryPermits,
}

impl MariaDbStorageConnector {
    /// Connects to database, initializes tables, fences off every storage session that connected
    /// earlier with the same fence ID, raises the job ID counter above every job ID handed out
    /// before, and loads the IDs of the existing resource groups. The connector sends its payload
    /// statements by `config`'s payload transport, which it logs.
    ///
    /// # Returns
    ///
    /// A newly created [`MariaDbStorageConnector`] instance for connection on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::connect_pool`]'s errors.
    /// * [`create_tables`]'s errors.
    /// * [`sqlx::query::Query::execute`]'s errors.
    /// * [`bump_fence`]'s errors.
    /// * [`raise_job_id_counter`]'s errors.
    /// * [`KnownResourceGroups::load`]'s errors.
    /// * [`add_missing_columns`]'s errors.
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    pub async fn connect(config: &DatabaseConfig) -> Result<Self, DbError> {
        const BUMP_SESSION_ID_QUERY: &str = formatcp!(
            "INSERT INTO `{table}` () VALUES ();",
            table = SESSIONS_TABLE_NAME,
        );
        const INSERT_FENCE_QUERY: &str = formatcp!(
            "INSERT IGNORE INTO `{table}` (`id`, `session_id`) VALUES (?, 0);",
            table = STORAGE_FENCE_TABLE_NAME,
        );

        let pool = Self::connect_pool(config).await?;
        create_tables(&pool).await?;

        let fence_id = config.fence_id.unwrap_or(DEFAULT_FENCE_ID);
        sqlx::query(INSERT_FENCE_QUERY)
            .bind(fence_id)
            .execute(&pool)
            .await?;

        let session_id = SessionId::from(
            sqlx::query(BUMP_SESSION_ID_QUERY)
                .execute(&pool)
                .await?
                .last_insert_id(),
        );
        bump_fence(&pool, fence_id, session_id).await?;
        raise_job_id_counter(&pool).await?;
        let known_resource_groups = KnownResourceGroups::load(&pool).await?;
        add_missing_columns(&pool).await?;
        let max_allowed_packet: u64 = sqlx::query_scalar(SELECT_MAX_ALLOWED_PACKET_QUERY)
            .fetch_one(&pool)
            .await?;
        tracing::info!(
            payload_transport = % config.payload_transport,
            "Database payload transport configured."
        );

        Ok(Self {
            pool,
            session_id,
            fence_id,
            max_statement_payload: MAX_STATEMENT_PAYLOAD.min(max_allowed_packet / 2),
            max_row_payload: max_allowed_packet.saturating_sub(MAX_STATEMENT_OVERHEAD),
            payload_transport: config.payload_transport,
            known_resource_groups,
            map_query_permits: MapQueryPermits::new(config.max_connections),
        })
    }

    /// Connects a pool to the database of `config`, whose every new connection sets the session's
    /// wait timeout in one round trip, and whose connections log no SQL text.
    ///
    /// # Returns
    ///
    /// The connected pool on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::pool::PoolOptions::connect_with`]'s errors.
    async fn connect_pool(config: &DatabaseConfig) -> Result<MySqlPool, sqlx::Error> {
        const SET_WAIT_TIMEOUT_QUERY: &str =
            formatcp!("SET SESSION wait_timeout = {SESSION_WAIT_TIMEOUT_SEC};");

        let mysql_options = sqlx::mysql::MySqlConnectOptions::new()
            .host(&config.host)
            .port(config.port)
            .database(&config.name)
            .username(&config.credentials.username)
            .password(config.credentials.password.expose_secret())
            .disable_statement_logging();
        let pool_options = Self::pool_options(config).after_connect(|connection, _| {
            Box::pin(async move {
                connection
                    .execute(sqlx::raw_sql(SET_WAIT_TIMEOUT_QUERY))
                    .await?;
                Ok(())
            })
        });
        #[cfg(any(test, feature = "test-hooks"))]
        let pool_options = if config.detects_leaked_transactions {
            let database = config.name.clone();
            pool_options.after_release(move |connection, _| {
                let database = database.clone();
                Box::pin(async move {
                    leak_check::check_released_connection(connection, &database).await
                })
            })
        } else {
            pool_options
        };
        pool_options.connect_with(mysql_options).await
    }

    /// # Returns
    ///
    /// The ID of the `storage_fence` row that the connector fences its writes with.
    #[must_use]
    pub const fn fence_id(&self) -> u64 {
        self.fence_id
    }

    /// # Returns
    ///
    /// The connection pool options built from `config`.
    fn pool_options(config: &DatabaseConfig) -> MySqlPoolOptions {
        let pool_options = MySqlPoolOptions::new()
            .max_connections(config.max_connections)
            .test_before_acquire(config.pool.check_connection_before_use);
        if config.pool.check_connection_before_use {
            return pool_options;
        }
        pool_options.max_lifetime(Duration::from_secs(UNPINGED_CONNECTION_MAX_LIFETIME_SEC))
    }
}

impl SessionManagement for MariaDbStorageConnector {
    fn session_id(&self) -> SessionId {
        self.session_id
    }
}

impl DbStorage for MariaDbStorageConnector {}

/// The query that reads the database's `max_allowed_packet`.
const SELECT_MAX_ALLOWED_PACKET_QUERY: &str = "SELECT @@max_allowed_packet;";

/// The number of seconds that a database session may idle before the server closes it, which must
/// stay above twice [`UNPINGED_CONNECTION_MAX_LIFETIME_SEC`].
const SESSION_WAIT_TIMEOUT_SEC: u64 = 900;

/// The maximum lifetime in seconds of a pooled connection when the pool does not ping a connection
/// before handing it out.
///
/// sqlx checks the lifetime of an idle connection only in its maintenance pass, which runs once per
/// this lifetime, so a pooled connection can idle on the server for up to twice this lifetime.
const UNPINGED_CONNECTION_MAX_LIFETIME_SEC: u64 = 300;
const _: () = assert!(2 * UNPINGED_CONNECTION_MAX_LIFETIME_SEC < SESSION_WAIT_TIMEOUT_SEC);

/// Runs `tx` on a freshly acquired pooled connection whose next transaction uses the
/// `READ COMMITTED` isolation level.
///
/// A `SET TRANSACTION ISOLATION LEVEL READ COMMITTED` statement is issued on the connection before
/// `tx` runs. Because it omits `SESSION`/`GLOBAL`, it applies only to the next transaction started
/// on that connection. `tx` is expected to begin exactly one transaction to consume the setting,
/// and to commit or roll it back itself.
///
/// If `tx` returns an error, or if the returned future is dropped, the connection is closed rather
/// than being released back into the pool. This ensures a failed attempt can never hand a later,
/// unrelated borrower a connection still carrying the pending isolation change (or a half-open
/// transaction).
///
/// # Type Parameters
///
/// * `ReturnType` - The return type of `tx`.
/// * `TransactionType` - The type of `tx`, which is an async function that takes a mutable
///   reference to the connection.
///
/// # Returns
///
/// The value returned by `tx` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`GuardedConnection::acquire`]'s errors.
/// * [`sqlx::query::Query::execute`]'s errors.
/// * `tx`'s errors.
async fn run_read_committed_tx<ReturnType, TransactionType>(
    pool: MySqlPool,
    tx: TransactionType,
) -> Result<ReturnType, DbError>
where
    for<'connection_lifetime> TransactionType:
        AsyncFnOnce(&'connection_lifetime mut sqlx::MySqlConnection) -> Result<ReturnType, DbError>,
{
    const SET_READ_COMMITTED: &str = "SET TRANSACTION ISOLATION LEVEL READ COMMITTED";
    let mut conn = GuardedConnection::acquire(&pool).await?;
    sqlx::query(SET_READ_COMMITTED).execute(&mut *conn).await?;
    let result = tx(&mut *conn).await;
    if result.is_ok() {
        conn.release();
    }
    result
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use secrecy::SecretString;
    use serial_test::serial;
    use sqlx::mysql::MySqlPoolOptions;

    use super::MariaDbStorageConnector;
    use super::SESSION_WAIT_TIMEOUT_SEC;
    use super::UNPINGED_CONNECTION_MAX_LIFETIME_SEC;
    use crate::config::DatabaseConfig;
    use crate::config::DatabaseCredentials;
    use crate::config::DatabasePoolConfig;
    use crate::config::PayloadTransport;

    /// # Returns
    ///
    /// A config of the test `MariaDB` database that the environment names, with a random fence ID
    /// and the default pool options, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`std::env::var`]'s errors.
    /// * [`str::parse`]'s errors.
    /// * [`DatabaseCredentials::from_env`]'s errors.
    pub(super) fn mariadb_config() -> anyhow::Result<DatabaseConfig> {
        Ok(DatabaseConfig {
            host: "localhost".to_owned(),
            port: std::env::var("MARIADB_PORT")?.parse()?,
            name: std::env::var("MARIADB_DATABASE")?,
            fence_id: Some(rand::random()),
            credentials: DatabaseCredentials::from_env()?,
            detects_leaked_transactions: true,
            ..base_config()
        })
    }

    /// # Returns
    ///
    /// A config of a database that the tests never connect to, with the default pool options.
    fn base_config() -> DatabaseConfig {
        DatabaseConfig {
            host: "db".to_owned(),
            port: 3306,
            name: "spider".to_owned(),
            max_connections: 8,
            fence_id: None,
            detects_leaked_transactions: false,
            credentials: DatabaseCredentials {
                username: "user".to_owned(),
                password: SecretString::from("pass"),
            },
            pool: DatabasePoolConfig::default(),
            payload_transport: PayloadTransport::default(),
        }
    }

    #[test]
    fn pool_options_apply_the_pool_config() {
        let config = DatabaseConfig {
            max_connections: 8,
            pool: DatabasePoolConfig {
                check_connection_before_use: true,
            },
            ..base_config()
        };

        let options = MariaDbStorageConnector::pool_options(&config);

        assert_eq!(options.get_max_connections(), config.max_connections);
        assert!(options.get_test_before_acquire());
        assert_eq!(
            options.get_max_lifetime(),
            MySqlPoolOptions::new().get_max_lifetime()
        );
    }

    #[test]
    fn pool_options_cap_the_lifetime_without_the_connection_check() {
        let config = DatabaseConfig {
            pool: DatabasePoolConfig {
                check_connection_before_use: false,
            },
            ..base_config()
        };

        let options = MariaDbStorageConnector::pool_options(&config);

        assert!(!options.get_test_before_acquire());
        assert_eq!(
            options.get_max_lifetime(),
            Some(Duration::from_secs(UNPINGED_CONNECTION_MAX_LIFETIME_SEC))
        );
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    #[serial]
    async fn every_pooled_connection_sets_the_session_wait_timeout() -> anyhow::Result<()> {
        const NUM_CONNECTIONS: u32 = 3;

        let config = DatabaseConfig {
            max_connections: NUM_CONNECTIONS,
            ..mariadb_config()?
        };
        let connector = MariaDbStorageConnector::connect(&config).await?;

        let mut connections = Vec::new();
        for _ in 0..NUM_CONNECTIONS {
            connections.push(connector.pool.acquire().await?);
        }
        for connection in &mut connections {
            let wait_timeout: u64 = sqlx::query_scalar("SELECT @@SESSION.wait_timeout;")
                .fetch_one(&mut **connection)
                .await?;
            assert_eq!(wait_timeout, SESSION_WAIT_TIMEOUT_SEC);
        }
        Ok(())
    }
}
