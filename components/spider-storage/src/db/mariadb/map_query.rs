//! Limits for queries that read whole maps and can take many seconds.

use std::ops::Deref;
use std::ops::DerefMut;
use std::sync::Arc;

use sqlx::MySqlConnection;
use sqlx::MySqlPool;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::Semaphore;

use crate::db::DbError;
use crate::db::mariadb::guarded_connection::GuardedConnection;

/// How many connections of the pool these queries may hold at once, so that the others stay for
/// short transactions.
#[derive(Clone)]
pub(super) struct MapQueryPermits {
    /// For clients that read maps.
    read: Arc<Semaphore>,

    /// For computing what maps leave behind.
    compute: Arc<Semaphore>,
}

impl MapQueryPermits {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// Permits for a quarter of the `max_connections` of the pool for each of the two uses, or for
    /// one connection that both share if there are fewer than 4.
    pub(super) fn new(max_connections: u32) -> Self {
        let num_permits = (max_connections / 4).max(1) as usize;
        let read = Arc::new(Semaphore::new(num_permits));
        let compute = if max_connections < 4 {
            Arc::clone(&read)
        } else {
            Arc::new(Semaphore::new(num_permits))
        };
        Self { read, compute }
    }

    /// Waits for a connection of `pool` for a client that reads a map.
    ///
    /// # Returns
    ///
    /// The connection on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`acquire`]'s errors.
    pub(super) async fn acquire_to_read(
        &self,
        pool: &MySqlPool,
    ) -> Result<MapQueryConnection, DbError> {
        acquire(pool, &self.read).await
    }

    /// Waits for a connection of `pool` for computing what a map leaves behind.
    ///
    /// # Returns
    ///
    /// The connection on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`acquire`]'s errors.
    pub(super) async fn acquire_to_compute(
        &self,
        pool: &MySqlPool,
    ) -> Result<MapQueryConnection, DbError> {
        acquire(pool, &self.compute).await
    }
}

/// A connection with its permit.
pub(super) struct MapQueryConnection {
    connection: GuardedConnection,
    _permit: OwnedSemaphorePermit,
}

impl MapQueryConnection {
    /// Gives the connection back to its pool. To be called once all of its queries have ended.
    pub(super) fn release(self) {
        self.connection.release();
    }
}

impl Deref for MapQueryConnection {
    type Target = MySqlConnection;

    fn deref(&self) -> &Self::Target {
        &self.connection
    }
}

impl DerefMut for MapQueryConnection {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.connection
    }
}

/// # Returns
///
/// A connection of `pool` once there is one of `permits` for it, on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`GuardedConnection::acquire`]'s errors.
///
/// # Panics
///
/// Panics if `permits` is closed.
async fn acquire(
    pool: &MySqlPool,
    permits: &Arc<Semaphore>,
) -> Result<MapQueryConnection, DbError> {
    let permit = Arc::clone(permits)
        .acquire_owned()
        .await
        .expect("the semaphore should never be closed");
    Ok(MapQueryConnection {
        connection: GuardedConnection::acquire(pool).await?,
        _permit: permit,
    })
}
