//! Pooled connections for work that may be given up at any point.

use std::ops::Deref;
use std::ops::DerefMut;

use sqlx::MySql;
use sqlx::MySqlConnection;
use sqlx::MySqlPool;
use sqlx::pool::PoolConnection;

/// A connection that is closed when it is dropped without [`Self::release`].
///
/// The future that uses a connection may be dropped while the server still runs its query, or
/// between a `BEGIN` and its answer. In the second case, sqlx doesn't know that there is a
/// transaction. The next user of the connection would work within it, and could lose all it writes.
pub(super) struct GuardedConnection {
    connection: PoolConnection<MySql>,
    is_released: bool,
}

impl GuardedConnection {
    /// # Returns
    ///
    /// A connection of `pool` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::acquire`]'s errors.
    pub(super) async fn acquire(pool: &MySqlPool) -> Result<Self, sqlx::Error> {
        Ok(Self {
            connection: pool.acquire().await?,
            is_released: false,
        })
    }

    /// Gives the connection back to its pool. To be called once all of its queries and transactions
    /// have ended.
    pub(super) fn release(mut self) {
        self.is_released = true;
    }
}

impl Deref for GuardedConnection {
    type Target = MySqlConnection;

    fn deref(&self) -> &Self::Target {
        &self.connection
    }
}

impl DerefMut for GuardedConnection {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.connection
    }
}

impl Drop for GuardedConnection {
    fn drop(&mut self) {
        if !self.is_released {
            self.connection.close_on_drop();
        }
    }
}
