//! A transaction guard over a pooled connection, which begins, runs and ends a transaction with
//! text batches so that a read can share the round trip of the `BEGIN` or the `COMMIT`, and which
//! never hands the pool a connection that is still in a transaction or still owes a result.

use std::iter;

use futures_util::StreamExt;
use sqlx::Either;
use sqlx::MySql;
use sqlx::MySqlPool;
use sqlx::mysql::MySqlArguments;
use sqlx::mysql::MySqlQueryResult;
use sqlx::pool::PoolConnection;
use sqlx::query::Query;

use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchError;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementResult;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::StreamOutcome;
use crate::db::mariadb::batch::render;
use crate::db::mariadb::slow_command::CommandWatch;

/// The SQL text of the statement that commits a transaction.
pub(super) const COMMIT_STATEMENT: &str = "COMMIT";

/// The SQL text of the statement that begins a transaction.
const BEGIN_STATEMENT: &str = "BEGIN";

/// The owner of a pooled connection inside a transaction that it began itself.
///
/// The guard is the only code that sends a command on its connection. It releases the connection to
/// the pool only after a `COMMIT` or a `ROLLBACK` succeeded; on every other exit, including an
/// error, a cancelled command or a drop, it closes the connection, so that the server rolls the
/// transaction back. A command that failed or whose future was dropped before its results were
/// drained poisons the guard: every later command fails with [`BatchError::Poisoned`] without being
/// sent. A command that takes long is logged by its statements' kinds and sizes, never by its SQL
/// text.
pub(super) struct ManualTransaction {
    connection: Option<PoolConnection<MySql>>,
    in_flight: bool,
}

impl ManualTransaction {
    /// Acquires a pooled connection and begins a transaction on it with `batch` in the same round
    /// trip, whose results `read` reads and checks.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The guard of the open transaction.
    /// * What `read` returns.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::begin_with`]'s errors.
    pub(super) async fn begin<Output, ErrorType: From<BatchError>>(
        pool: &MySqlPool,
        batch: &Batch,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<(Self, Output), ErrorType> {
        let begin = [Statement::new(StatementKind::Begin, BEGIN_STATEMENT)];
        Self::begin_with(pool, &begin, batch, read).await
    }

    /// Like [`Self::begin`], but the transaction has the isolation level `READ COMMITTED`.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// Forwards [`Self::begin_with`]'s return values.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::begin_with`]'s errors.
    pub(super) async fn begin_read_committed<Output, ErrorType: From<BatchError>>(
        pool: &MySqlPool,
        batch: &Batch,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<(Self, Output), ErrorType> {
        let begin = [
            Statement::new(
                StatementKind::SetIsolationLevel,
                "SET TRANSACTION ISOLATION LEVEL READ COMMITTED",
            ),
            Statement::new(StatementKind::Begin, BEGIN_STATEMENT),
        ];
        Self::begin_with(pool, &begin, batch, read).await
    }

    /// Acquires a pooled connection and begins a transaction on it with the statements `begin`, and
    /// with `batch` in the same round trip, whose results `read` reads and checks.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The guard of the open transaction.
    /// * What `read` returns.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::send`]'s errors.
    /// * [`StreamOutcome::read`]'s errors.
    /// * [`sqlx::Pool::acquire`]'s errors, as [`BatchError::Sql`].
    async fn begin_with<Output, ErrorType: From<BatchError>>(
        pool: &MySqlPool,
        begin: &[Statement],
        batch: &Batch,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<(Self, Output), ErrorType> {
        let connection = pool.acquire().await.map_err(BatchError::Sql)?;
        let mut transaction = Self {
            connection: Some(connection),
            in_flight: false,
        };
        let output = transaction
            .send(
                "transaction.begin",
                begin.iter().chain(batch.statements()).collect(),
            )
            .await?
            .read(begin.len(), batch.statements().len(), 0, read)?;
        Ok((transaction, output))
    }

    /// Runs `batch` inside the transaction in one round trip, and lets `read` read and check its
    /// results.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// What `read` returns on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::send`]'s errors.
    /// * [`StreamOutcome::read`]'s errors.
    pub(super) async fn run<Output, ErrorType: From<BatchError>>(
        &mut self,
        batch: &Batch,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<Output, ErrorType> {
        self.send("transaction.run", batch.statements().iter().collect())
            .await?
            .read(0, batch.statements().len(), 0, read)
    }

    /// Runs `query`, a prepared statement of `kind`, inside the transaction.
    ///
    /// # Returns
    ///
    /// The statement's result on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::start_command`]'s errors.
    /// * [`Query::execute`]'s errors.
    pub(super) async fn execute_prepared(
        &mut self,
        kind: StatementKind,
        query: Query<'_, MySql, MySqlArguments>,
    ) -> Result<MySqlQueryResult, BatchError> {
        let connection = self.start_command()?;
        let mut watch = CommandWatch::start("transaction.execute_prepared", vec![kind], None);
        let result = query.execute(&mut **connection).await?;
        watch.record_rows_affected(result.rows_affected());
        self.in_flight = false;
        Ok(result)
    }

    /// Runs `batch`, if any, and commits the transaction in the same round trip, then lets `read`
    /// read and check the batch's results. The connection returns to the pool only if the commit
    /// succeeded and `read` returns `Ok`; otherwise it is closed.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// What `read` returns on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::send`]'s errors.
    /// * [`StreamOutcome::read`]'s errors.
    pub(super) async fn commit<Output, ErrorType: From<BatchError>>(
        mut self,
        batch: Option<&Batch>,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<Output, ErrorType> {
        let statements = batch.map_or(&[][..], Batch::statements);
        let commit = Statement::new(StatementKind::Commit, COMMIT_STATEMENT);
        let output = self
            .send(
                "transaction.commit",
                statements.iter().chain(iter::once(&commit)).collect(),
            )
            .await?
            .read(0, statements.len(), 1, read)?;
        self.release();
        Ok(output)
    }

    /// Rolls the transaction back in a spawned task, which returns the connection to the pool if
    /// the rollback succeeds and closes it otherwise. A poisoned guard sends nothing and closes the
    /// connection at once.
    pub(super) fn roll_back_in_background(self) {
        if self.in_flight {
            return;
        }
        tokio::spawn(self.roll_back());
    }

    /// Rolls the transaction back, then returns the connection to the pool; closes the connection
    /// instead if the rollback fails.
    async fn roll_back(mut self) {
        let rollback = Statement::new(StatementKind::Rollback, "ROLLBACK");
        let result = match self.send("transaction.roll_back", vec![&rollback]).await {
            Ok(outcome) => outcome.read(0, 0, 1, |_| Ok::<(), BatchError>(())),
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            tracing::warn!(
                error = % e,
                "Failed to roll a transaction back; closing its database connection."
            );
            return;
        }
        self.release();
    }

    /// Sends `statements` as one text query, the command labelled `command`, and drains its result
    /// stream until the stream ends.
    ///
    /// # Returns
    ///
    /// What the stream delivered on success. The guard stays poisoned if the stream ended with an
    /// error.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::start_command`]'s errors.
    async fn send(
        &mut self,
        command: &'static str,
        statements: Vec<&Statement>,
    ) -> Result<StreamOutcome, BatchError> {
        let connection = self.start_command()?;
        let sql = render(statements.iter().copied());
        let mut watch = CommandWatch::start(
            command,
            statements
                .iter()
                .map(|statement| statement.kind())
                .collect(),
            Some(sql.len()),
        );
        let mut stream = sqlx::raw_sql(&sql).fetch_many(&mut **connection);
        let mut results = Vec::new();
        let mut rows = Vec::new();
        let failure = loop {
            match stream.next().await {
                None => break None,
                Some(Ok(Either::Right(row))) => rows.push(row),
                Some(Ok(Either::Left(done))) => results.push(StatementResult::new(
                    std::mem::take(&mut rows),
                    done.rows_affected(),
                )),
                Some(Err(e)) => break Some(e),
            }
        };
        drop(stream);
        watch.record_rows_affected(results.iter().map(StatementResult::rows_affected).sum());
        drop(watch);
        if failure.is_none() {
            self.in_flight = false;
        }
        let failure = failure.or_else(|| {
            (!rows.is_empty()).then(|| {
                sqlx::Error::Protocol(format!(
                    "the database returned {} rows after the last statement's result",
                    rows.len()
                ))
            })
        });
        Ok(StreamOutcome::new(results, failure))
    }

    /// Marks a command as in flight until its results are drained.
    ///
    /// # Returns
    ///
    /// The connection to send the command on.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`BatchError::Poisoned`] if an earlier command failed or was cancelled.
    fn start_command(&mut self) -> Result<&mut PoolConnection<MySql>, BatchError> {
        if self.in_flight {
            return Err(BatchError::Poisoned);
        }
        let connection = self.connection.as_mut().ok_or(BatchError::Poisoned)?;
        self.in_flight = true;
        Ok(connection)
    }

    /// Returns the connection to the pool, unless a command is still in flight on it, in which case
    /// [`Drop`] closes it.
    fn release(&mut self) {
        if self.in_flight {
            return;
        }
        drop(self.connection.take());
    }
}

impl Drop for ManualTransaction {
    fn drop(&mut self) {
        if let Some(mut connection) = self.connection.take() {
            connection.close_on_drop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::time::Duration;

    use spider_core::types::id::ResourceGroupId;
    use sqlx::MySqlPool;

    use super::ManualTransaction;
    use crate::DatabaseConfig;
    use crate::DatabasePoolConfig;
    use crate::db::MariaDbStorageConnector;
    use crate::db::mariadb::batch::Batch;
    use crate::db::mariadb::batch::BatchError;
    use crate::db::mariadb::batch::BatchResults;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::batch::StatementText;
    use crate::db::num_leaked_transactions;
    use crate::db_proxy_test_infra::CommandKind;
    use crate::db_proxy_test_infra::ConnectionRecord;
    use crate::db_proxy_test_infra::DbProxy;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::create_mariadb_config;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::mariadb_test_infra::has_mysql_error_number;

    /// How long a whole test may take before it fails, instead of hanging on a wait that no step
    /// timeout bounds.
    const TEST_TIMEOUT: Duration = Duration::from_secs(120);

    /// How long one step of a test may take before the test fails, instead of hanging on a
    /// connection that still owes a result.
    const STEP_TIMEOUT: Duration = Duration::from_secs(5);

    /// A failing exit of a guard.
    #[derive(Clone, Copy, Debug)]
    enum FailingExit {
        ReaderError,
        StatementError,
        LockWaitTimeout,
        KilledMidBatch,
        FutureDropped,
        Panic,
        CloseBatchError,
        CommitError,
        ReaderErrorAfterCommit,
    }

    /// What poisons a guard.
    #[derive(Clone, Copy, Debug)]
    enum Poison {
        CancelledRun,
        CancelledPreparedStatement,
        FailedRun,
        FailedPreparedStatement,
    }

    /// The error of a test reader.
    #[derive(Debug)]
    enum ReaderError {
        Check,
        Batch(
            #[expect(
                dead_code,
                reason = "only the assertion messages read it, through `Debug`"
            )]
            BatchError,
        ),
    }

    impl From<BatchError> for ReaderError {
        fn from(error: BatchError) -> Self {
            Self::Batch(error)
        }
    }

    impl From<sqlx::Error> for ReaderError {
        fn from(error: sqlx::Error) -> Self {
            Self::Batch(BatchError::Sql(error))
        }
    }

    /// What a test does with a poisoned guard.
    #[derive(Clone, Copy, Debug)]
    enum PoisonedUse {
        RollBack,
        Commit,
        Run,
        PreparedStatement,
    }

    /// A test database whose storage tables exist, with a pool of the guard's connections through a
    /// counting proxy, and a separate pool for the test's own statements.
    struct TestDb {
        database: IsolatedTestDb,
        connector: MariaDbStorageConnector,
        proxy: DbProxy,
        pool: MySqlPool,
        raw_pool: MySqlPool,
    }

    impl TestDb {
        /// The number of connections of the guard's pool.
        const MAX_CONNECTIONS: u32 = 2;

        /// Factory function.
        ///
        /// # Returns
        ///
        /// A new test database.
        ///
        /// # Panics
        ///
        /// Panics if connecting the storage connector or the guard's pool fails.
        async fn create() -> Self {
            let isolated_test_db = IsolatedTestDb::create().await;
            let config = isolated_test_db.config();
            let connector = MariaDbStorageConnector::connect(&config)
                .await
                .expect("the storage connector should connect");
            let proxy = DbProxy::start(&config).await;
            let pool = MariaDbStorageConnector::connect_pool(&DatabaseConfig {
                max_connections: Self::MAX_CONNECTIONS,
                ..proxy.config(&config)
            })
            .await
            .expect("the guard's pool should connect");
            let raw_pool = create_raw_pool(&config).await;
            Self {
                database: isolated_test_db,
                connector,
                proxy,
                pool,
                raw_pool,
            }
        }

        /// # Returns
        ///
        /// The statement that reads this connector's fence row and locks it in share mode.
        fn fence_read(&self) -> Statement {
            Statement::test("SELECT `session_id` FROM `storage_fence` WHERE `id` = ")
                .decimal(self.connector.fence_id)
                .sql(" LOCK IN SHARE MODE")
        }

        /// # Returns
        ///
        /// A batch that reads the fence row, the connection's ID, and `marker`, by which the
        /// proxy's record of the connection is found.
        fn open_batch(&self, marker: u64) -> Batch {
            Batch::new(vec![
                self.fence_read(),
                Statement::test("SELECT CONNECTION_ID()"),
                Statement::test("SELECT ").decimal(marker),
            ])
        }

        /// Begins a guarded transaction with [`Self::open_batch`].
        ///
        /// # Returns
        ///
        /// A tuple containing:
        ///
        /// * The guard.
        /// * The connection's ID on the server.
        /// * The marker of the connection.
        ///
        /// # Panics
        ///
        /// Panics if beginning the transaction fails or times out.
        async fn begin(&self) -> (ManualTransaction, u64, u64) {
            let marker = new_marker();
            let (transaction, connection_id) = within_step_timeout(ManualTransaction::begin(
                &self.pool,
                &self.open_batch(marker),
                read_open_batch,
            ))
            .await
            .expect("beginning the transaction should succeed");
            (transaction, connection_id, marker)
        }

        /// # Returns
        ///
        /// The proxy's record of the connection whose commands carry `marker`.
        ///
        /// # Panics
        ///
        /// Panics if no connection carries `marker`.
        fn record_of(&self, marker: u64) -> ConnectionRecord {
            let marker = marker.to_string();
            self.proxy
                .connections()
                .into_iter()
                .find(|record| {
                    record.commands.iter().any(|command| {
                        command
                            .query
                            .as_deref()
                            .is_some_and(|query| query.contains(&marker))
                    })
                })
                .expect("a connection should carry the marker")
        }

        /// Waits until the connection whose commands carry `marker` is closed.
        ///
        /// # Panics
        ///
        /// Panics if the connection isn't closed within [`STEP_TIMEOUT`].
        async fn wait_until_closed(&self, marker: u64) {
            within_step_timeout(async {
                while !self.record_of(marker).is_closed() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;
        }

        /// Kills the server's connection `connection_id` from a separate session.
        ///
        /// # Panics
        ///
        /// Panics if the kill fails.
        async fn kill(&self, connection_id: u64) {
            sqlx::raw_sql(&format!("KILL {connection_id}"))
                .execute(&self.raw_pool)
                .await
                .expect("killing the connection should succeed");
        }

        /// Asserts that every connection of the guard's pool can be acquired and is outside a
        /// transaction, and that the pool's release check reported no leaked transaction.
        ///
        /// # Panics
        ///
        /// Panics if the assertion fails or a step times out.
        async fn assert_pool_is_clean(&self) {
            let mut connections = Vec::new();
            for _ in 0..Self::MAX_CONNECTIONS {
                connections.push(
                    within_step_timeout(self.pool.acquire())
                        .await
                        .expect("acquiring a connection should succeed"),
                );
            }
            for connection in &mut connections {
                let in_transaction: u64 = within_step_timeout(
                    sqlx::query_scalar("SELECT @@in_transaction").fetch_one(&mut **connection),
                )
                .await
                .expect("the check should succeed");
                assert_eq!(in_transaction, 0);
            }
            drop(connections);
            assert_eq!(num_leaked_transactions(&self.database.config().name), 0);
        }

        /// Fails a reader of a guarded transaction: of the batch that begins it, or, if
        /// `after_commit` is set, of the batch that commits it.
        ///
        /// # Returns
        ///
        /// The marker of the guard's connection.
        ///
        /// # Panics
        ///
        /// Panics if the guard doesn't return the reader's error.
        async fn exit_with_a_reader_error(&self, after_commit: bool) -> u64 {
            let failing_read = |results: &mut BatchResults| -> Result<(), ReaderError> {
                results.next()?;
                Err(ReaderError::Check)
            };
            if !after_commit {
                let marker = new_marker();
                let result = within_step_timeout(ManualTransaction::begin(
                    &self.pool,
                    &self.open_batch(marker),
                    failing_read,
                ))
                .await;
                assert!(
                    matches!(result, Err(ReaderError::Check)),
                    "{:?}",
                    result.err()
                );
                return marker;
            }
            let (transaction, _, marker) = self.begin().await;
            let close = Batch::new(vec![Statement::test("DO 0")]);
            let result = within_step_timeout(transaction.commit(Some(&close), failing_read)).await;
            assert!(matches!(result, Err(ReaderError::Check)), "{result:?}");
            marker
        }

        /// Fails a statement of a guarded transaction: of the batch that begins it, or, if
        /// `in_commit` is set, of the batch that commits it.
        ///
        /// # Returns
        ///
        /// The marker of the guard's connection.
        ///
        /// # Panics
        ///
        /// Panics if the guard doesn't return the statement's error.
        async fn exit_with_a_statement_error(&self, in_commit: bool) -> u64 {
            let failing = Statement::test("SELECT * FROM `no_such_table`");
            if !in_commit {
                let marker = new_marker();
                let mut batch = self.open_batch(marker).statements().to_vec();
                batch.push(failing);
                let result = within_step_timeout(ManualTransaction::begin(
                    &self.pool,
                    &Batch::new(batch),
                    read_statements(4),
                ))
                .await;
                assert!(is_mysql_error(&result, 1146), "{:?}", result.err());
                return marker;
            }
            let (transaction, _, marker) = self.begin().await;
            let close = Batch::new(vec![Statement::test("DO 0"), failing]);
            let result =
                within_step_timeout(transaction.commit(Some(&close), read_statements(2))).await;
            assert!(is_mysql_error(&result, 1146), "{:?}", result.err());
            marker
        }

        /// Begins a guarded transaction, then fails its insert of a job of group `rg_id` with a
        /// lock wait timeout, while another session holds the group's row locked.
        ///
        /// # Returns
        ///
        /// The marker of the guard's connection on success.
        ///
        /// # Errors
        ///
        /// ## Forwarded from calls
        ///
        /// * [`sqlx::Pool::begin`]'s errors.
        /// * [`sqlx::query::Query::execute`]'s errors.
        /// * [`ManualTransaction::run`]'s errors.
        /// * [`sqlx::Transaction::rollback`]'s errors.
        async fn exit_on_a_lock_wait_timeout(&self, rg_id: ResourceGroupId) -> anyhow::Result<u64> {
            let mut holder = self.raw_pool.begin().await?;
            sqlx::query("SELECT `id` FROM `resource_groups` WHERE `id` = ? FOR UPDATE")
                .bind(rg_id)
                .execute(&mut *holder)
                .await?;
            let (mut transaction, _, marker) = self.begin().await;
            transaction
                .run(
                    &Batch::new(vec![Statement::test(
                        "SET SESSION innodb_lock_wait_timeout = 1",
                    )]),
                    read_statements(1),
                )
                .await?;
            let result = within_step_timeout(
                transaction.execute_prepared(
                    StatementKind::Test,
                    sqlx::query(
                        "INSERT INTO `jobs` (`id`, `resource_group_id`, \
                         `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) \
                         VALUES (?, ?, ?, ?)",
                    )
                    .bind(rand::random::<u32>())
                    .bind(rg_id)
                    .bind(b"graph".as_slice())
                    .bind(b"inputs".as_slice()),
                ),
            )
            .await;
            assert!(is_mysql_error(&result, 1205), "{:?}", result.err());
            drop(transaction);
            holder.rollback().await?;
            Ok(marker)
        }

        /// Poisons the guard `transaction` with `poison`.
        ///
        /// # Panics
        ///
        /// Panics if the poisoning command doesn't fail or isn't cancelled.
        async fn poison(&self, transaction: &mut ManualTransaction, poison: Poison) {
            match poison {
                Poison::CancelledRun => {
                    let batch = Batch::new(vec![
                        Statement::test("SELECT 1"),
                        Statement::test("SELECT SLEEP(2)"),
                        Statement::test("DO 0"),
                    ]);
                    let run = transaction
                        .run(&batch, |_: &mut BatchResults| -> Result<(), BatchError> {
                            Ok(())
                        });
                    assert!(
                        tokio::time::timeout(Duration::from_millis(500), run)
                            .await
                            .is_err()
                    );
                }
                Poison::CancelledPreparedStatement => {
                    let execute = transaction
                        .execute_prepared(StatementKind::Test, sqlx::query("SELECT SLEEP(2)"));
                    assert!(
                        tokio::time::timeout(Duration::from_millis(500), execute)
                            .await
                            .is_err()
                    );
                }
                Poison::FailedRun => {
                    let result = transaction
                        .run(
                            &Batch::new(vec![Statement::test("SELECT * FROM `no_such_table`")]),
                            |results: &mut BatchResults| -> Result<(), BatchError> {
                                results.next()?;
                                Ok(())
                            },
                        )
                        .await;
                    assert!(result.is_err());
                }
                Poison::FailedPreparedStatement => {
                    let result = transaction
                        .execute_prepared(
                            StatementKind::Test,
                            sqlx::query(
                                "INSERT INTO `storage_fence` (`id`, `session_id`) VALUES (?, 0)",
                            )
                            .bind(self.connector.fence_id),
                        )
                        .await;
                    assert!(is_mysql_error(&result, 1062), "{:?}", result.err());
                }
            }
        }

        /// Begins a guarded transaction and runs a slow batch on it in a future that is dropped
        /// before the batch's result arrives.
        ///
        /// # Returns
        ///
        /// The marker of the guard's connection.
        ///
        /// # Panics
        ///
        /// Panics if the future finishes before it is dropped.
        async fn exit_by_dropping_the_owning_future(&self) -> u64 {
            let marker = new_marker();
            let batch = self.open_batch(marker);
            let sleep = Batch::new(vec![Statement::test("SELECT SLEEP(3)")]);
            let owner = async {
                let (mut transaction, ()) =
                    ManualTransaction::begin(&self.pool, &batch, read_statements(3)).await?;
                transaction.run(&sleep, read_statements(1)).await
            };
            assert!(
                tokio::time::timeout(Duration::from_millis(500), owner)
                    .await
                    .is_err()
            );
            marker
        }

        /// Begins a guarded transaction in a task that panics while it holds the guard.
        ///
        /// # Returns
        ///
        /// The marker of the guard's connection.
        ///
        /// # Panics
        ///
        /// Panics if the task doesn't panic.
        async fn exit_by_panicking(&self) -> u64 {
            let marker = new_marker();
            let pool = self.pool.clone();
            let batch = self.open_batch(marker);
            let task = tokio::spawn(async move {
                let (_transaction, ()) =
                    ManualTransaction::begin(&pool, &batch, read_statements(3))
                        .await
                        .expect("beginning the transaction should succeed");
                panic!("the owner of the guard panics");
            });
            assert!(task.await.is_err_and(|e| e.is_panic()));
            marker
        }
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_new_connection_sets_up_its_session_with_text_queries_only() -> anyhow::Result<()> {
        within_test_timeout(async {
            let test_db = TestDb::create().await;

            drop(test_db.pool.acquire().await?);

            let records = test_db.proxy.connections();
            assert_eq!(records.len(), 1);
            let record = &records[0];
            assert!(!record.has_ssl_request);
            let kinds: Vec<CommandKind> =
                record.commands.iter().map(|command| command.kind).collect();
            assert_eq!(kinds, [CommandKind::Query, CommandKind::Query]);
            assert_eq!(
                record.commands[1].query.as_deref(),
                Some("SET SESSION wait_timeout = 900;")
            );
            test_db.database.drop_database().await;
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn each_command_takes_one_round_trip_and_a_clean_end_returns_the_connection()
    -> anyhow::Result<()> {
        within_test_timeout(async {
            let test_db = TestDb::create().await;
            let rg_id = create_test_resource_group(&test_db.connector).await;
            let job_id = rand::random::<u32>();

            let before_begin = test_db.proxy.num_round_trips();
            let (mut transaction, _, marker) = test_db.begin().await;
            assert_eq!(test_db.proxy.num_round_trips() - before_begin, 1);

            let before_run = test_db.proxy.num_round_trips();
            let num_rows = transaction
                .run(
                    &Batch::new(vec![
                        Statement::test("SELECT 1 UNION ALL SELECT 2"),
                        Statement::test("DO 0"),
                    ]),
                    |results: &mut BatchResults| -> Result<usize, BatchError> {
                        let num_rows = results.next()?.into_rows().len();
                        results.next()?;
                        Ok(num_rows)
                    },
                )
                .await?;
            assert_eq!(num_rows, 2);
            assert_eq!(test_db.proxy.num_round_trips() - before_run, 1);

            let before_insert = test_db.proxy.num_round_trips();
            transaction
                .execute_prepared(
                    StatementKind::Test,
                    sqlx::query(
                        "INSERT INTO `jobs` (`id`, `resource_group_id`, \
                         `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) \
                         VALUES (?, ?, ?, ?)",
                    )
                    .bind(job_id)
                    .bind(rg_id)
                    .bind(b"graph".as_slice())
                    .bind(b"inputs".as_slice()),
                )
                .await?;
            assert_eq!(test_db.proxy.num_round_trips() - before_insert, 2);
            let update =
                || sqlx::query("UPDATE `jobs` SET `num_retries` = 1 WHERE `id` = ?").bind(job_id);
            let before_update = test_db.proxy.num_round_trips();
            let num_updated_rows = transaction
                .execute_prepared(StatementKind::Test, update())
                .await?
                .rows_affected();
            assert_eq!(num_updated_rows, 1);
            let before_second_update = test_db.proxy.num_round_trips();
            transaction
                .execute_prepared(StatementKind::Test, update())
                .await?;
            assert_eq!(test_db.proxy.num_round_trips() - before_second_update, 1);
            assert_eq!(before_second_update - before_update, 2);

            let update_retries =
                Statement::test("UPDATE `jobs` SET `num_retries` = 2 WHERE `id` = ")
                    .decimal(u64::from(job_id));
            let before_commit = test_db.proxy.num_round_trips();
            let num_matched_rows = within_step_timeout(transaction.commit(
                Some(&Batch::new(vec![update_retries])),
                |results: &mut BatchResults| -> Result<u64, BatchError> {
                    Ok(results.next()?.rows_affected())
                },
            ))
            .await?;
            assert_eq!(num_matched_rows, 1);
            assert_eq!(test_db.proxy.num_round_trips() - before_commit, 1);
            let num_retries: u32 =
                sqlx::query_scalar("SELECT `num_retries` FROM `jobs` WHERE `id` = ?")
                    .bind(job_id)
                    .fetch_one(&test_db.raw_pool)
                    .await?;
            assert_eq!(num_retries, 2);
            test_db.assert_pool_is_clean().await;
            assert!(!test_db.record_of(marker).is_closed());

            let (transaction, _, marker) = test_db.begin().await;
            let before_rollback = test_db.proxy.num_round_trips();
            transaction.roll_back_in_background();
            within_step_timeout(async {
                while test_db.proxy.num_round_trips() == before_rollback {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;
            test_db.assert_pool_is_clean().await;
            let record = test_db.record_of(marker);
            assert!(!record.is_closed());
            assert!(
                record
                    .commands
                    .iter()
                    .any(|command| command.query.as_deref() == Some("ROLLBACK"))
            );
            assert_eq!(test_db.proxy.connections().len(), 2);

            test_db.database.drop_database().await;
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn every_failing_exit_closes_the_connection_and_leaves_the_pool_clean()
    -> anyhow::Result<()> {
        within_test_timeout(async {
            let test_db = TestDb::create().await;
            let rg_id = create_test_resource_group(&test_db.connector).await;

            for exit in [
                FailingExit::ReaderError,
                FailingExit::StatementError,
                FailingExit::LockWaitTimeout,
                FailingExit::KilledMidBatch,
                FailingExit::FutureDropped,
                FailingExit::Panic,
                FailingExit::CloseBatchError,
                FailingExit::CommitError,
                FailingExit::ReaderErrorAfterCommit,
            ] {
                let marker = match exit {
                    FailingExit::ReaderError => test_db.exit_with_a_reader_error(false).await,
                    FailingExit::ReaderErrorAfterCommit => {
                        test_db.exit_with_a_reader_error(true).await
                    }
                    FailingExit::StatementError => test_db.exit_with_a_statement_error(false).await,
                    FailingExit::CloseBatchError => test_db.exit_with_a_statement_error(true).await,
                    FailingExit::LockWaitTimeout => {
                        test_db.exit_on_a_lock_wait_timeout(rg_id).await?
                    }
                    FailingExit::KilledMidBatch => {
                        let (mut transaction, connection_id, marker) = test_db.begin().await;
                        let sleep = Batch::new(vec![Statement::test("SELECT SLEEP(3)")]);
                        let kill = async {
                            tokio::time::sleep(Duration::from_millis(300)).await;
                            test_db.kill(connection_id).await;
                        };
                        let (result, ()) = tokio::join!(
                            within_step_timeout(transaction.run(&sleep, read_statements(1))),
                            kill
                        );
                        assert!(result.is_err(), "{exit:?}");
                        marker
                    }
                    FailingExit::FutureDropped => {
                        test_db.exit_by_dropping_the_owning_future().await
                    }
                    FailingExit::Panic => test_db.exit_by_panicking().await,
                    FailingExit::CommitError => {
                        let (transaction, connection_id, marker) = test_db.begin().await;
                        test_db.kill(connection_id).await;
                        let result =
                            within_step_timeout(transaction.commit(None, read_statements(0))).await;
                        assert!(result.is_err(), "{exit:?}");
                        marker
                    }
                };
                test_db.wait_until_closed(marker).await;
                test_db.assert_pool_is_clean().await;
            }

            test_db.database.drop_database().await;
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_cancelled_or_failed_command_poisons_the_guard_which_then_only_closes()
    -> anyhow::Result<()> {
        within_test_timeout(async {
            let test_db = TestDb::create().await;

            for poison in [
                Poison::CancelledRun,
                Poison::CancelledPreparedStatement,
                Poison::FailedRun,
                Poison::FailedPreparedStatement,
            ] {
                for poisoned_use in [
                    PoisonedUse::RollBack,
                    PoisonedUse::Commit,
                    PoisonedUse::Run,
                    PoisonedUse::PreparedStatement,
                ] {
                    let (mut transaction, _, marker) = test_db.begin().await;
                    test_db.poison(&mut transaction, poison).await;
                    let num_sent_commands = test_db.record_of(marker).num_sent_commands();

                    match poisoned_use {
                        PoisonedUse::RollBack => transaction.roll_back_in_background(),
                        PoisonedUse::Commit => {
                            let result = transaction
                                .commit(None, |_: &mut BatchResults| -> Result<(), BatchError> {
                                    Ok(())
                                })
                                .await;
                            assert!(matches!(result, Err(BatchError::Poisoned)));
                        }
                        PoisonedUse::Run => {
                            let result = transaction
                                .run(
                                    &Batch::new(vec![Statement::test("DO 0")]),
                                    |_: &mut BatchResults| -> Result<(), BatchError> { Ok(()) },
                                )
                                .await;
                            assert!(matches!(result, Err(BatchError::Poisoned)));
                            drop(transaction);
                        }
                        PoisonedUse::PreparedStatement => {
                            let result = transaction
                                .execute_prepared(StatementKind::Test, sqlx::query("DO 0"))
                                .await;
                            assert!(matches!(result, Err(BatchError::Poisoned)));
                            drop(transaction);
                        }
                    }

                    test_db.wait_until_closed(marker).await;
                    assert_eq!(
                        test_db.record_of(marker).num_sent_commands(),
                        num_sent_commands,
                        "{poison:?}, {poisoned_use:?}"
                    );
                    test_db.assert_pool_is_clean().await;
                }
            }

            test_db.database.drop_database().await;
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn the_release_check_closes_and_reports_a_connection_left_in_a_transaction()
    -> anyhow::Result<()> {
        within_test_timeout(async {
            let base_config = create_mariadb_config();
            let proxy = DbProxy::start(&base_config).await;
            let config = DatabaseConfig {
                name: base_config.name.clone(),
                max_connections: 1,
                ..proxy.config(&base_config)
            };
            let pool = MariaDbStorageConnector::connect_pool(&config).await?;
            let num_reports = num_leaked_transactions(&config.name);

            let mut connection = pool.acquire().await?;
            sqlx::raw_sql("BEGIN").execute(&mut *connection).await?;
            drop(connection);
            let mut connection = within_step_timeout(pool.acquire()).await?;
            let in_transaction: u64 = sqlx::query_scalar("SELECT @@in_transaction")
                .fetch_one(&mut *connection)
                .await?;

            assert_eq!(in_transaction, 0);
            assert_eq!(num_leaked_transactions(&config.name), num_reports + 1);
            let records = proxy.connections();
            assert_eq!(records.len(), 2);
            assert!(records[0].is_closed());
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn the_proxy_counts_an_acquire_ping_apart_from_the_release_ping() -> anyhow::Result<()> {
        const NUM_ACQUIRES: usize = 3;

        within_test_timeout(async {
            let base_config = create_mariadb_config();
            for check_connection_before_use in [false, true] {
                let proxy = DbProxy::start(&base_config).await;
                let config = DatabaseConfig {
                    max_connections: 1,
                    pool: DatabasePoolConfig {
                        check_connection_before_use,
                    },
                    ..proxy.config(&base_config)
                };
                let pool = MariaDbStorageConnector::connect_pool(&config).await?;

                for _ in 0..NUM_ACQUIRES {
                    drop(within_step_timeout(pool.acquire()).await?);
                }

                let expected_num_acquire_pings = if check_connection_before_use {
                    NUM_ACQUIRES - 1
                } else {
                    0
                };
                assert_eq!(
                    proxy.num_acquire_pings(),
                    expected_num_acquire_pings,
                    "{check_connection_before_use}"
                );
                assert_eq!(proxy.connections().len(), 1);
            }
            Ok(())
        })
        .await
    }

    /// Awaits `test`, failing the test if it takes longer than [`TEST_TIMEOUT`].
    ///
    /// # Type Parameters
    ///
    /// * `FutureType` - The type of `test`.
    ///
    /// # Returns
    ///
    /// The output of `test`.
    ///
    /// # Panics
    ///
    /// Panics if `test` takes longer than [`TEST_TIMEOUT`].
    async fn within_test_timeout<FutureType: Future>(test: FutureType) -> FutureType::Output {
        tokio::time::timeout(TEST_TIMEOUT, test)
            .await
            .expect("the test should finish within its timeout")
    }

    /// Awaits `future`, failing the test if it takes longer than [`STEP_TIMEOUT`].
    ///
    /// # Type Parameters
    ///
    /// * `FutureType` - The type of `future`.
    ///
    /// # Returns
    ///
    /// The output of `future`.
    ///
    /// # Panics
    ///
    /// Panics if `future` takes longer than [`STEP_TIMEOUT`].
    async fn within_step_timeout<FutureType: Future>(future: FutureType) -> FutureType::Output {
        tokio::time::timeout(STEP_TIMEOUT, future)
            .await
            .expect("the step should finish within its timeout")
    }

    /// # Returns
    ///
    /// A random marker of 19 or 20 decimal digits.
    fn new_marker() -> u64 {
        rand::random::<u64>() | (1 << 63)
    }

    /// # Returns
    ///
    /// A reader that reads the results of `num_statements` statements and checks nothing.
    fn read_statements(
        num_statements: usize,
    ) -> impl FnOnce(&mut BatchResults) -> Result<(), BatchError> {
        move |results: &mut BatchResults| {
            for _ in 0..num_statements {
                results.next()?;
            }
            Ok(())
        }
    }

    /// # Type Parameters
    ///
    /// * `Output` - The type of `result`'s value.
    ///
    /// # Returns
    ///
    /// Whether `result` is a [`BatchError::Sql`] of the `MySQL` error `number`.
    fn is_mysql_error<Output>(result: &Result<Output, BatchError>, number: u16) -> bool {
        matches!(result, Err(BatchError::Sql(e)) if has_mysql_error_number(e, number))
    }

    /// Reads the results of [`TestDb::open_batch`].
    ///
    /// # Returns
    ///
    /// The connection's ID on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`BatchError::Sql`] if the connection's ID is missing.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`BatchResults::next`]'s errors.
    /// * [`crate::db::mariadb::batch::StatementResult::into_optional_scalar`]'s errors.
    fn read_open_batch(results: &mut BatchResults) -> Result<u64, BatchError> {
        results.next()?;
        let connection_id = results
            .next()?
            .into_optional_scalar::<u64>()?
            .ok_or(BatchError::Sql(sqlx::Error::RowNotFound))?;
        results.next()?;
        Ok(connection_id)
    }
}
