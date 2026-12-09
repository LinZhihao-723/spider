//! A test-only check of every connection that the pool takes back, which closes and reports a
//! connection that is still in a transaction, so that tests can assert that no code path leaks one.

use std::collections::HashMap;
use std::sync::LazyLock;
use std::sync::Mutex;

use sqlx::Executor;
use sqlx::MySqlConnection;
use sqlx::Row;

/// The query that tells whether a connection is in a transaction.
pub const LEAKED_TRANSACTION_CHECK_QUERY: &str = "SELECT @@in_transaction";

/// # Returns
///
/// The number of connections that the pools of `database` took back while they were in a
/// transaction.
///
/// # Panics
///
/// Panics if the registry's mutex is poisoned.
#[must_use]
pub fn num_leaked_transactions(database: &str) -> u64 {
    LEAKED_TRANSACTIONS
        .lock()
        .expect("the leaked transaction registry's mutex should not be poisoned")
        .get(database)
        .copied()
        .unwrap_or(0)
}

/// Checks whether `connection`, which a pool of `database` takes back, is in a transaction, and
/// reports it if it is.
///
/// # Returns
///
/// Whether the pool may keep the connection, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`sqlx::Error::RowNotFound`] if the check returns no row.
///
/// ## Forwarded from calls
///
/// * [`Executor::fetch_all`]'s errors.
/// * [`Row::try_get`]'s errors.
///
/// # Panics
///
/// Panics if the registry's mutex is poisoned.
pub(super) async fn check_released_connection(
    connection: &mut MySqlConnection,
    database: &str,
) -> Result<bool, sqlx::Error> {
    let rows = connection
        .fetch_all(sqlx::raw_sql(LEAKED_TRANSACTION_CHECK_QUERY))
        .await?;
    let in_transaction: u64 = rows.first().ok_or(sqlx::Error::RowNotFound)?.try_get(0)?;
    if in_transaction == 0 {
        return Ok(true);
    }
    tracing::error!(
        database,
        "A database connection was released to the pool inside a transaction; closing it."
    );
    *LEAKED_TRANSACTIONS
        .lock()
        .expect("the leaked transaction registry's mutex should not be poisoned")
        .entry(database.to_owned())
        .or_default() += 1;
    Ok(false)
}

/// The number of connections per database that a pool took back while they were in a transaction.
static LEAKED_TRANSACTIONS: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Mutex::default);
