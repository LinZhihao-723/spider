//! Experiments that pin the `MariaDB` and sqlx behaviours that text batches and the transaction
//! guard rely on.

use std::future::Future;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use const_format::formatcp;
use futures_util::StreamExt;
use secrecy::ExposeSecret;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use sqlx::ConnectOptions;
use sqlx::Connection;
use sqlx::Either;
use sqlx::MySqlConnection;
use sqlx::MySqlPool;
use sqlx::mysql::MySqlConnectOptions;

use crate::DatabaseConfig;
use crate::db::ChildJobInsertion;
use crate::db::DbError;
use crate::db::JobIdRangeReservation;
use crate::db::MariaDbStorageConnector;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchError;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementResult;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::render;
use crate::db::mariadb::job_id::counter_advance_batch;
use crate::db::mariadb::manual_transaction::ManualTransaction;
use crate::db::mariadb::tree_transition::child_insertion_text;
use crate::db::mariadb::tree_transition::guarded_update_text;
use crate::db::num_leaked_transactions;
use crate::mariadb_test_infra::IsolatedTestDb;
use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
use crate::mariadb_test_infra::create_raw_pool;
use crate::mariadb_test_infra::create_test_resource_group;
use crate::mariadb_test_infra::has_mysql_error_number;
use crate::mariadb_test_infra::root_credentials;
use crate::state::test_utils::create_test_prepared_child;

/// How long a whole test may take before it fails, instead of hanging on a wait that no step
/// timeout bounds.
const TEST_TIMEOUT: Duration = Duration::from_secs(120);

/// How long one step of an experiment may take before it fails.
const STEP_TIMEOUT: Duration = Duration::from_secs(10);

/// The number of job IDs that the experiments' reservations reserve.
const RESERVATION_NUM_IDS: NonZeroU64 = NonZeroU64::new(4096).expect("4096 is not zero");

/// The message of the error that a row-count assertion raises.
const ROW_COUNT_ASSERTION_MESSAGE: &str =
    "spider: a guarded job update matched a different number of rows";

/// The `MySQL` error number of an unhandled user-defined exception, which a row-count assertion
/// raises.
const ER_SIGNAL_EXCEPTION: u16 = 1644;

/// The binary-log event types of a transaction that updates one row, logged in row format with
/// annotations.
const ROW_FORMAT_UPDATE_EVENTS: &[&str] = &[
    "Gtid",
    "Annotate_rows",
    "Table_map",
    "Update_rows_v1",
    "Xid",
];

/// The binary-log event types of a transaction of one update, logged in statement format.
const STATEMENT_FORMAT_UPDATE_EVENTS: &[&str] = &["Gtid", "Query", "Xid"];

/// The ID of a job that no experiment creates.
const MISSING_JOB_ID: JobId = JobId::from(u64::MAX);

/// A test database whose storage tables exist, with a resource group, a pool without the storage
/// connector's setup for the experiments' own sessions, and a pool of `root` sessions.
struct TestDb {
    database: IsolatedTestDb,
    config: DatabaseConfig,
    connector: MariaDbStorageConnector,
    rg_id: ResourceGroupId,
    raw_pool: MySqlPool,
    root_pool: MySqlPool,
}

impl TestDb {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A new test database.
    ///
    /// # Panics
    ///
    /// Panics if the storage connector fails to connect.
    async fn create() -> Self {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let connector = MariaDbStorageConnector::connect(&config)
            .await
            .expect("the storage connector should connect");
        let rg_id = create_test_resource_group(&connector).await;
        let raw_pool = create_raw_pool(&config).await;
        let root_pool = create_raw_pool(&DatabaseConfig {
            credentials: root_credentials(),
            ..config.clone()
        })
        .await;
        Self {
            database: isolated_test_db,
            config,
            connector,
            rg_id,
            raw_pool,
            root_pool,
        }
    }

    /// # Returns
    ///
    /// `num_ids` new job IDs.
    ///
    /// # Panics
    ///
    /// Panics if the reservation fails.
    async fn job_ids(&self, num_ids: u64) -> Vec<JobId> {
        let first = self
            .connector
            .reserve_job_id_range(
                NonZeroU64::new(num_ids).expect("at least one ID should be reserved"),
                TEST_LOCK_WAIT_TIMEOUT,
            )
            .await
            .expect("the reservation should succeed")
            .first()
            .get();
        (first..first + num_ids).map(JobId::from).collect()
    }

    /// # Returns
    ///
    /// A statement that inserts job `job_id` of this database's resource group with literal
    /// payloads.
    fn insert_job(&self, job_id: JobId) -> Statement {
        Statement::test(
            "INSERT INTO `jobs` (`id`, `resource_group_id`, `compressed_serialized_task_graph`, \
             `compressed_serialized_job_inputs`) VALUES (",
        )
        .id(job_id)
        .sql(", ")
        .id(self.rg_id)
        .sql(", X'01', X'02')")
    }

    /// # Returns
    ///
    /// A statement that reads this connector's fence row and locks it in share mode.
    fn fence_read(&self) -> Statement {
        Statement::test("SELECT `session_id` FROM `storage_fence` WHERE `id` = ")
            .decimal(self.connector.fence_id)
            .sql(" LOCK IN SHARE MODE")
    }

    /// Commits job `job_id` and, if `token` is given, its token row.
    ///
    /// # Panics
    ///
    /// Panics if an insert fails.
    async fn commit_job(&self, job_id: JobId, token: Option<[u8; 16]>) {
        let mut statements = vec![self.insert_job(job_id)];
        if let Some(token) = token {
            statements.push(insert_token(token, job_id));
        }
        let mut connection = self
            .raw_pool
            .acquire()
            .await
            .expect("acquiring a connection should succeed");
        let (_, failure) = drain(&mut connection, &statements).await;
        assert!(failure.is_none(), "{failure:?}");
    }

    /// # Returns
    ///
    /// A new connection to this database with this database's credentials, outside any pool.
    ///
    /// # Panics
    ///
    /// Panics if the connection fails.
    async fn connect(&self) -> MySqlConnection {
        MySqlConnectOptions::new()
            .host(&self.config.host)
            .port(self.config.port)
            .database(&self.config.name)
            .username(&self.config.credentials.username)
            .password(self.config.credentials.password.expose_secret())
            .connect()
            .await
            .expect("the connection should succeed")
    }

    /// # Returns
    ///
    /// The job ID of the token row of `token`, if any, read in a new session.
    ///
    /// # Panics
    ///
    /// Panics if the read fails.
    async fn token_job(&self, token: [u8; 16]) -> Option<JobId> {
        sqlx::query_scalar("SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = ?")
            .bind(token.as_slice())
            .fetch_optional(&self.raw_pool)
            .await
            .expect("the token read should succeed")
    }

    /// # Returns
    ///
    /// Whether job `job_id` exists, read in a new session.
    ///
    /// # Panics
    ///
    /// Panics if the read fails.
    async fn job_exists(&self, job_id: JobId) -> bool {
        sqlx::query_scalar::<_, u64>("SELECT `id` FROM `jobs` WHERE `id` = ?")
            .bind(job_id)
            .fetch_optional(&self.raw_pool)
            .await
            .expect("the job read should succeed")
            .is_some()
    }

    /// # Returns
    ///
    /// `num_jobs` new jobs of this database's resource group, committed in [`JobState::Running`].
    ///
    /// # Panics
    ///
    /// Panics if an insert or the update of the jobs' state fails.
    async fn running_jobs(&self, num_jobs: u64) -> Vec<JobId> {
        let job_ids = self.job_ids(num_jobs).await;
        for &job_id in &job_ids {
            self.commit_job(job_id, None).await;
            self.set_job_state(job_id, JobState::Running).await;
        }
        job_ids
    }

    /// Commits the state `state` of job `job_id`.
    ///
    /// # Panics
    ///
    /// Panics if the update fails.
    async fn set_job_state(&self, job_id: JobId, state: JobState) {
        sqlx::query("UPDATE `jobs` SET `state` = ? WHERE `id` = ?")
            .bind(state)
            .bind(job_id)
            .execute(&self.raw_pool)
            .await
            .expect("setting a job's state should succeed");
    }

    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The committed state of job `job_id`, if the job exists, read in a new session.
    /// * The number of its committed children, read in a new session.
    ///
    /// # Panics
    ///
    /// Panics if the read fails.
    async fn committed_job(&self, job_id: JobId) -> (Option<JobState>, i64) {
        let state = sqlx::query_scalar("SELECT `state` FROM `jobs` WHERE `id` = ?")
            .bind(job_id)
            .fetch_optional(&self.raw_pool)
            .await
            .expect("the job read should succeed");
        let num_children = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs` WHERE `parent_id` = ?")
            .bind(job_id)
            .fetch_one(&self.raw_pool)
            .await
            .expect("the child count should succeed");
        (state, num_children)
    }

    /// Installs a `BEFORE UPDATE` trigger and an `AFTER UPDATE` trigger on `jobs`, the second of
    /// which updates three rows of another table.
    ///
    /// # Panics
    ///
    /// Panics if a statement fails.
    async fn install_job_triggers(&self) {
        sqlx::raw_sql(
            "CREATE TABLE `trigger_side` (`id` INT PRIMARY KEY, `n` INT NOT NULL); INSERT INTO \
             `trigger_side` VALUES (1, 0), (2, 0), (3, 0); CREATE TRIGGER `jobs_before_update` \
             BEFORE UPDATE ON `jobs` FOR EACH ROW SET NEW.`max_num_retries` = \
             NEW.`max_num_retries`; CREATE TRIGGER `jobs_after_update` AFTER UPDATE ON `jobs` FOR \
             EACH ROW UPDATE `trigger_side` SET `n` = `n` + 1",
        )
        .execute(&self.root_pool)
        .await
        .expect("installing the triggers should succeed");
    }

    /// # Returns
    ///
    /// A statement that inserts a child of `parent_id` under `child_id` with production text.
    async fn insert_child(&self, child_id: JobId, parent_id: JobId) -> Statement {
        child_insertion_text(vec![(
            child_id,
            ChildJobInsertion {
                parent_id,
                root_id: parent_id,
                depth: 1,
                resource_group_id: self.rg_id,
                compressed_job_submission: Arc::clone(
                    create_test_prepared_child(0).await.submission(),
                ),
            },
        )])
    }

    /// Waits until a transaction on this database is waiting for a lock.
    ///
    /// # Panics
    ///
    /// Panics if no transaction waits within [`STEP_TIMEOUT`].
    async fn wait_for_lock_wait(&self) {
        const QUERY: &str = "SELECT COUNT(*) FROM `information_schema`.`INNODB_TRX` `t` JOIN \
                             `information_schema`.`PROCESSLIST` `p` ON `p`.`ID` = \
                             `t`.`trx_mysql_thread_id` WHERE `p`.`DB` = DATABASE() AND \
                             `t`.`trx_state` = 'LOCK WAIT'";

        within_step_timeout(async {
            loop {
                let num_waiting: i64 = sqlx::query_scalar(QUERY)
                    .fetch_one(&self.root_pool)
                    .await
                    .expect("the lock wait probe should succeed");
                if num_waiting > 0 {
                    return;
                }
                // InnoDB refreshes its `INNODB_TRX` cache only on a read that comes more than 100
                // ms after the previous read by any connection, so a faster poll could keep the
                // cache stale for every test that polls it.
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        })
        .await;
    }
}

/// When a concurrent token row is committed relative to a lenient token insert.
#[derive(Clone, Copy, Debug)]
enum ConcurrentToken {
    CommittedBeforeTheInsert,
    CommittedWhileTheInsertWaits,
    RolledBackWhileTheInsertWaits,
}

/// A creation that commits its job and token row beside a concurrent session's token row.
struct ConcurrentCreation {
    creating_job: JobId,
    other_job: JobId,
    token: [u8; 16],
    concurrent_token: ConcurrentToken,
    snapshot_isolation: bool,
}

/// A round of a row-count experiment: the guarded update of a parent, which may miss, then the
/// update of another job, then the insert of a child of the parent.
struct AssertedRound {
    parent: JobId,
    other: JobId,
    child: JobId,
    parent_ids: Vec<JobId>,
    num_rows: u64,
}

impl AssertedRound {
    /// Factory function.
    ///
    /// Commits a running parent and another running job, and sets the round up to miss as `miss`
    /// says, if given.
    ///
    /// # Returns
    ///
    /// The round.
    ///
    /// # Panics
    ///
    /// Panics if a statement fails.
    async fn create(test_db: &TestDb, miss: Option<Miss>) -> Self {
        let job_ids = test_db.running_jobs(2).await;
        let (parent, other) = (job_ids[0], job_ids[1]);
        let child = test_db.job_ids(1).await[0];
        let (parent_ids, num_rows) = match miss {
            None => (vec![parent], 1),
            Some(Miss::WrongState) => {
                test_db.set_job_state(parent, JobState::Ready).await;
                (vec![parent], 1)
            }
            Some(Miss::MissingRow) => (vec![MISSING_JOB_ID], 1),
            Some(Miss::OneOfTwo) => (vec![parent, MISSING_JOB_ID], 2),
        };
        Self {
            parent,
            other,
            child,
            parent_ids,
            num_rows,
        }
    }

    /// # Returns
    ///
    /// The round's statements in one transaction that commits, each update followed by
    /// `assertion`'s statement: the parent's update to [`JobState::BlockingOnChildren`] with
    /// `outputs`, the other job's update to [`JobState::Cancelled`], and the child's insert.
    async fn statements(
        &self,
        test_db: &TestDb,
        assertion: Assertion,
        outputs: &[u8],
    ) -> Vec<Statement> {
        let mut statements = vec![
            Statement::test("BEGIN"),
            guarded_update_text(
                JobState::Running,
                JobState::BlockingOnChildren,
                &self.parent_ids,
                Some(outputs),
            ),
        ];
        statements.extend(assertion.statement(self.num_rows));
        statements.push(guarded_update_text(
            JobState::Running,
            JobState::Cancelled,
            &[self.other],
            None,
        ));
        statements.extend(assertion.statement(1));
        statements.push(test_db.insert_child(self.child, self.parent).await);
        statements.push(Statement::test("COMMIT"));
        statements
    }
}

/// How a guarded update of a row-count experiment misses.
#[derive(Clone, Copy, Debug)]
enum Miss {
    WrongState,
    MissingRow,
    OneOfTwo,
}

/// What follows a guarded update of a row-count experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Assertion {
    Signal,
    None,
    DoIf,
}

impl Assertion {
    /// # Returns
    ///
    /// The statement that asserts that the previous update matched `num_rows` rows, if any: the
    /// row-count assertion, or the form that doesn't raise on a mismatch.
    fn statement(self, num_rows: u64) -> Option<Statement> {
        match self {
            Self::Signal => Some(row_count_assertion(num_rows)),
            Self::None => None,
            Self::DoIf => Some(
                Statement::test("DO IF(ROW_COUNT() = ")
                    .decimal(num_rows)
                    .sql(", 0, (SELECT 1 UNION ALL SELECT 2))"),
            ),
        }
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_failing_statement_stops_the_batch_before_its_commit() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let job_ids = test_db.job_ids(2).await;
        let token = rand::random::<[u8; 16]>();
        test_db.commit_job(job_ids[0], Some(token)).await;
        let mut connection = test_db.raw_pool.acquire().await?;

        let (results, failure) = drain(
            &mut connection,
            &[
                Statement::test("BEGIN"),
                test_db.insert_job(job_ids[1]),
                insert_token(token, job_ids[1]),
                Statement::test("COMMIT"),
            ],
        )
        .await;
        assert_eq!(results.len(), 2);
        assert!(failure.is_some_and(|e| has_mysql_error_number(&e, 1062)));
        assert_eq!(in_transaction(&mut connection).await, 1);
        assert!(!test_db.job_exists(job_ids[1]).await);
        sqlx::raw_sql("ROLLBACK").execute(&mut *connection).await?;
        assert!(!test_db.job_exists(job_ids[1]).await);

        let (results, failure) = drain(
            &mut connection,
            &[
                Statement::test("BEGIN"),
                Statement::test(
                    "INSERT INTO `jobs` (`id`, `resource_group_id`, \
                     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) \
                     VALUES (",
                )
                .id(job_ids[1])
                .sql(", ")
                .decimal(u64::MAX)
                .sql(", X'01', X'02')"),
                insert_token(rand::random(), job_ids[1]),
                Statement::test("COMMIT"),
            ],
        )
        .await;
        assert_eq!(results.len(), 1);
        assert!(failure.is_some_and(|e| has_mysql_error_number(&e, 1452)));
        assert_eq!(in_transaction(&mut connection).await, 1);
        sqlx::raw_sql("ROLLBACK").execute(&mut *connection).await?;

        sqlx::raw_sql("DELETE FROM `job_id_allocator`")
            .execute(&mut *connection)
            .await?;
        let (results, failure) = drain(&mut connection, &reservation()).await;
        assert!(failure.is_none(), "{failure:?}");
        let mut results = results.into_iter().skip(1);
        assert_eq!(
            results.next().map(|result| result.into_rows().len()),
            Some(0)
        );
        assert_eq!(results.next().map(|result| result.rows_affected()), Some(0));
        let num_counters: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `job_id_allocator`")
            .fetch_one(&test_db.raw_pool)
            .await?;
        assert_eq!(num_counters, 0);
        assert_eq!(in_transaction(&mut connection).await, 0);

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_locking_read_of_an_absent_token_blocks_inserts_into_its_gap() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let job_ids = test_db.job_ids(4).await;
        for &job_id in &job_ids {
            test_db.commit_job(job_id, None).await;
        }
        let mut first = test_db.raw_pool.acquire().await?;
        let mut second = test_db.raw_pool.acquire().await?;

        for (lock, first_token, second_token, first_job, second_job) in [
            ("", [0x10; 16], [0x11; 16], job_ids[0], job_ids[1]),
            (
                " LOCK IN SHARE MODE",
                [0xf1; 16],
                [0xf2; 16],
                job_ids[2],
                job_ids[3],
            ),
        ] {
            for (connection, token) in [(&mut first, first_token), (&mut second, second_token)] {
                sqlx::raw_sql(&format!(
                    "BEGIN; SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = \
                     {hex}{lock}",
                    hex = hex(&token)
                ))
                .execute(&mut **connection)
                .await?;
            }
            let first_insert = sqlx::query(
                "INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES (?, ?)",
            )
            .bind(first_token.as_slice())
            .bind(first_job)
            .execute(&mut *first);
            let second_insert = async {
                tokio::time::sleep(Duration::from_millis(300)).await;
                sqlx::query("INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES (?, ?)")
                    .bind(second_token.as_slice())
                    .bind(second_job)
                    .execute(&mut *second)
                    .await
            };
            let (first_result, second_result) =
                within_step_timeout(async { tokio::join!(first_insert, second_insert) }).await;

            if lock.is_empty() {
                assert!(
                    first_result.is_ok() && second_result.is_ok(),
                    "{first_result:?}, {second_result:?}"
                );
            } else {
                let num_deadlocks = [&first_result, &second_result]
                    .into_iter()
                    .filter(|result| {
                        result
                            .as_ref()
                            .is_err_and(|e| has_mysql_error_number(e, 1213))
                    })
                    .count();
                assert_eq!(num_deadlocks, 1, "{first_result:?}, {second_result:?}");
            }
            for connection in [&mut first, &mut second] {
                sqlx::raw_sql("ROLLBACK").execute(&mut **connection).await?;
            }
        }

        drop((first, second));
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_failed_statement_leaves_the_transaction_open_with_the_earlier_statements_locks()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let mut connection = test_db.raw_pool.acquire().await?;
        let probe = format!(
            "SELECT `session_id` FROM `storage_fence` WHERE `id` = {} FOR UPDATE NOWAIT",
            test_db.connector.fence_id
        );

        let (results, failure) = drain(
            &mut connection,
            &[
                Statement::test("BEGIN"),
                test_db.fence_read(),
                Statement::test("SELECT * FROM `no_such_table`"),
            ],
        )
        .await;

        assert_eq!(results.len(), 2);
        assert!(failure.is_some_and(|e| has_mysql_error_number(&e, 1146)));
        let mut prober = test_db.raw_pool.begin().await?;
        let probe_result = sqlx::raw_sql(&probe).execute(&mut *prober).await;
        assert!(probe_result.is_err_and(|e| has_mysql_error_number(&e, 1205)));
        prober.rollback().await?;
        assert_eq!(in_transaction(&mut connection).await, 1);
        sqlx::raw_sql("ROLLBACK").execute(&mut *connection).await?;
        let mut prober = test_db.raw_pool.begin().await?;
        sqlx::raw_sql(&probe).execute(&mut *prober).await?;
        prober.rollback().await?;

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_connection_released_inside_a_transaction_hands_it_to_the_next_borrower()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let single_connection_pool = create_raw_pool(&DatabaseConfig {
            max_connections: 1,
            ..test_db.config.clone()
        })
        .await;
        let mut connection = single_connection_pool.acquire().await?;

        sqlx::raw_sql("BEGIN; INSERT INTO `sessions` () VALUES ()")
            .execute(&mut *connection)
            .await?;
        let session_id: u64 = sqlx::query_scalar("SELECT LAST_INSERT_ID()")
            .fetch_one(&mut *connection)
            .await?;
        drop(connection);
        let read_session = async || -> anyhow::Result<Option<u64>> {
            Ok(
                sqlx::query_scalar("SELECT `session_id` FROM `sessions` WHERE `session_id` = ?")
                    .bind(session_id)
                    .fetch_optional(&test_db.raw_pool)
                    .await?,
            )
        };
        assert_eq!(read_session().await?, None);
        let transaction = within_step_timeout(single_connection_pool.begin()).await?;
        transaction.rollback().await?;

        assert_eq!(read_session().await?, Some(session_id));
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn hex_literals_store_the_same_bytes_as_binds() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let job_ids = test_db.job_ids(2).await;
        let mut graph: Vec<u8> = (0..=u8::MAX).collect();
        graph.extend((0..1000).map(|_| rand::random::<u8>()));
        let inputs: Vec<u8> = graph.iter().rev().copied().collect();
        let outputs: Vec<u8> = graph.iter().map(|byte| byte.wrapping_mul(7)).collect();
        let tokens = [rand::random::<[u8; 16]>(), rand::random::<[u8; 16]>()];

        sqlx::query(
            "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
             `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES (?, \
             ?, ?, ?, ?)",
        )
        .bind(job_ids[0])
        .bind(test_db.rg_id)
        .bind(JobState::Running)
        .bind(graph.as_slice())
        .bind(inputs.as_slice())
        .execute(&test_db.raw_pool)
        .await?;
        sqlx::query("UPDATE `jobs` SET `serialized_job_outputs` = ? WHERE `id` = ?")
            .bind(outputs.as_slice())
            .bind(job_ids[0])
            .execute(&test_db.raw_pool)
            .await?;
        sqlx::query("INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES (?, ?)")
            .bind(tokens[0].as_slice())
            .bind(job_ids[0])
            .execute(&test_db.raw_pool)
            .await?;
        let mut connection = test_db.raw_pool.acquire().await?;
        let (_, failure) = drain(
            &mut connection,
            &[
                Statement::test(
                    "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
                     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) \
                     VALUES (",
                )
                .id(job_ids[1])
                .sql(", ")
                .id(test_db.rg_id)
                .sql(", ")
                .job_state(JobState::Running)
                .sql(", ")
                .hex(&graph)
                .sql(", ")
                .hex(&inputs)
                .sql(")"),
                Statement::test("UPDATE `jobs` SET `serialized_job_outputs` = ")
                    .hex(&outputs)
                    .sql(" WHERE `id` = ")
                    .id(job_ids[1]),
                insert_token(tokens[1], job_ids[1]),
            ],
        )
        .await;
        assert!(failure.is_none(), "{failure:?}");

        for (job_id, token) in job_ids.iter().zip(tokens) {
            let row: (JobState, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) = sqlx::query_as(
                "SELECT `job`.`state`, `job`.`compressed_serialized_task_graph`, \
                 `job`.`compressed_serialized_job_inputs`, `job`.`serialized_job_outputs`, \
                 `token`.`token` FROM `jobs` AS `job` JOIN `job_submission_tokens` AS `token` ON \
                 `token`.`job_id` = `job`.`id` WHERE `job`.`id` = ?",
            )
            .bind(job_id)
            .fetch_one(&test_db.raw_pool)
            .await?;
            assert_eq!(
                row,
                (
                    JobState::Running,
                    graph.clone(),
                    inputs.clone(),
                    outputs.clone(),
                    token.to_vec()
                )
            );
        }

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn in_transaction_tells_a_bare_begin_apart_where_innodb_trx_does_not() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let mut connection = test_db.root_pool.acquire().await?;

        sqlx::raw_sql("BEGIN").execute(&mut *connection).await?;
        assert_eq!(in_transaction(&mut connection).await, 1);
        let num_innodb_transactions: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM `information_schema`.`INNODB_TRX` WHERE `trx_mysql_thread_id` = \
             CONNECTION_ID()",
        )
        .fetch_one(&mut *connection)
        .await?;
        assert_eq!(num_innodb_transactions, 0);
        sqlx::raw_sql("SELECT `id` FROM `resource_groups`")
            .execute(&mut *connection)
            .await?;
        assert_eq!(in_transaction(&mut connection).await, 1);
        sqlx::raw_sql("COMMIT").execute(&mut *connection).await?;
        assert_eq!(in_transaction(&mut connection).await, 0);
        sqlx::raw_sql("BEGIN").execute(&mut *connection).await?;
        sqlx::raw_sql("ROLLBACK").execute(&mut *connection).await?;
        assert_eq!(in_transaction(&mut connection).await, 0);

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_result_stream_dropped_before_its_end_hangs_the_next_statement() -> anyhow::Result<()> {
    within_test_timeout(async {
        const HANG_TIMEOUT: Duration = Duration::from_secs(2);

        let test_db = TestDb::create().await;

        for (sql, num_results_before_drop, expect_hang) in [
            ("DO 0; DO 0", 2, true),
            ("DO 0; DO 0", 3, false),
            ("SELECT 1; DO 0; DO 0", 1, true),
            ("SELECT 1; DO 0; DO 0", 2, false),
        ] {
            let mut connection = test_db.connect().await;
            {
                let mut stream = sqlx::raw_sql(sql).fetch_many(&mut connection);
                let mut num_results = 0;
                while num_results < num_results_before_drop {
                    match stream.next().await {
                        Some(Ok(Either::Left(_))) => num_results += 1,
                        Some(Ok(Either::Right(_))) => {}
                        Some(Err(e)) => return Err(e.into()),
                        None => break,
                    }
                }
            }

            let next = tokio::time::timeout(
                HANG_TIMEOUT,
                sqlx::raw_sql("SELECT 1").execute(&mut connection),
            )
            .await;

            assert_eq!(
                next.is_err(),
                expect_hang,
                "{sql}, {num_results_before_drop}"
            );
            if !expect_hang {
                connection.close().await?;
            }
        }

        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn an_advance_that_would_overflow_the_counter_matches_no_row() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let mut connection = test_db.raw_pool.acquire().await?;
        let reservation = reservation();

        for (counter, expected_num_rows, expected_counter) in [
            (u64::MAX - 1, 0, u64::MAX - 1),
            (u64::MAX - RESERVATION_NUM_IDS.get(), 1, u64::MAX),
        ] {
            set_job_id_counter(&mut connection, counter).await;

            let (results, failure) = drain(&mut connection, &reservation).await;

            assert!(failure.is_none(), "{failure:?}");
            let mut results = results.into_iter().skip(1);
            let selected = results
                .next()
                .map(StatementResult::into_optional_scalar::<u64>)
                .transpose()?
                .flatten();
            assert_eq!(selected, Some(counter));
            assert_eq!(
                results.next().map(|result| result.rows_affected()),
                Some(expected_num_rows)
            );
            assert_eq!(
                read_job_id_counter(&test_db.raw_pool).await,
                expected_counter
            );
        }

        set_job_id_counter(&mut connection, u64::MAX - 1).await;
        let unguarded = sqlx::raw_sql(
            "UPDATE `job_id_allocator` SET `next_id` = `next_id` + 4096 WHERE `id` = 0",
        )
        .execute(&mut *connection)
        .await;
        assert!(unguarded.is_err_and(|e| has_mysql_error_number(&e, 1690)));
        assert_eq!(read_job_id_counter(&test_db.raw_pool).await, u64::MAX - 1);

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_lenient_token_insert_absorbs_a_duplicate_and_its_read_back_names_the_tokens_job()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let job_ids = test_db.job_ids(2).await;
        for &job_id in &job_ids {
            test_db.commit_job(job_id, None).await;
        }
        let token = rand::random::<[u8; 16]>();
        let mut connection = test_db.raw_pool.acquire().await?;

        let mut rows_affected = Vec::new();
        for job_id in [job_ids[0], job_ids[1]] {
            let (results, failure) = drain(
                &mut connection,
                &[
                    Statement::test("BEGIN"),
                    lenient_insert_token(token, job_id),
                    read_back_token(token),
                    Statement::test("COMMIT"),
                ],
            )
            .await;

            assert!(failure.is_none(), "{failure:?}");
            let mut results = results.into_iter().skip(1);
            rows_affected.push(results.next().map(|result| result.rows_affected()));
            let read_back = results
                .next()
                .map(StatementResult::into_optional_scalar::<JobId>)
                .transpose()?
                .flatten();
            assert_eq!(read_back, Some(job_ids[0]));
            assert_eq!(test_db.token_job(token).await, Some(job_ids[0]));
        }
        assert_eq!(rows_affected[0], Some(1));
        println!(
            "A lenient insert of a duplicate token affected {:?} rows.",
            rows_affected[1]
        );

        let mut root_connection = test_db.root_pool.acquire().await?;
        let log_bin: i64 = sqlx::query_scalar("SELECT @@log_bin")
            .fetch_one(&mut *root_connection)
            .await?;
        if log_bin == 0 {
            println!("The binary log is off, so the statement-format warning was not observed.");
        } else {
            sqlx::raw_sql("SET SESSION binlog_format = 'STATEMENT'")
                .execute(&mut *root_connection)
                .await?;
            sqlx::raw_sql(lenient_insert_token(token, job_ids[1]).as_str())
                .execute(&mut *root_connection)
                .await?;
            let warnings: Vec<(String, u32, String)> = sqlx::query_as("SHOW WARNINGS")
                .fetch_all(&mut *root_connection)
                .await?;
            println!(
                "Warnings of a lenient insert under the statement binary log format: {warnings:?}"
            );
        }

        drop((connection, root_connection));
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_lenient_insert_reads_back_a_concurrently_committed_token_under_either_snapshot_setting()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let guard_pool = MariaDbStorageConnector::connect_pool(&DatabaseConfig {
            max_connections: 1,
            ..test_db.config.clone()
        })
        .await?;

        for snapshot_isolation in [false, true] {
            let mut connection = guard_pool.acquire().await?;
            sqlx::raw_sql(&format!(
                "SET SESSION innodb_snapshot_isolation = {}",
                u8::from(snapshot_isolation)
            ))
            .execute(&mut *connection)
            .await?;
            drop(connection);

            for concurrent_token in [
                ConcurrentToken::CommittedBeforeTheInsert,
                ConcurrentToken::CommittedWhileTheInsertWaits,
                ConcurrentToken::RolledBackWhileTheInsertWaits,
            ] {
                let context =
                    format!("snapshot isolation {snapshot_isolation}, {concurrent_token:?}");
                let job_ids = test_db.job_ids(2).await;
                let (creating_job, other_job) = (job_ids[0], job_ids[1]);
                test_db.commit_job(other_job, None).await;
                let token = rand::random::<[u8; 16]>();

                let read_back = create_job_beside_a_concurrent_token(
                    &test_db,
                    &guard_pool,
                    ConcurrentCreation {
                        creating_job,
                        other_job,
                        token,
                        concurrent_token,
                        snapshot_isolation,
                    },
                )
                .await;

                let expected_job = match concurrent_token {
                    ConcurrentToken::CommittedBeforeTheInsert
                    | ConcurrentToken::CommittedWhileTheInsertWaits => other_job,
                    ConcurrentToken::RolledBackWhileTheInsertWaits => creating_job,
                };
                assert_eq!(read_back, Ok(Some(expected_job)), "{context}");
                assert_eq!(
                    test_db.token_job(token).await,
                    Some(expected_job),
                    "{context}"
                );
                assert!(test_db.job_exists(creating_job).await, "{context}");
            }
        }

        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_lenient_insert_of_a_duplicate_locks_only_the_existing_token_row() -> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let guard_pool = MariaDbStorageConnector::connect_pool(&DatabaseConfig {
            max_connections: 1,
            ..test_db.config.clone()
        })
        .await?;
        let job_ids = test_db.job_ids(4).await;
        let (old_job, creating_job, lower_job, upper_job) =
            (job_ids[0], job_ids[1], job_ids[2], job_ids[3]);
        let mut token = rand::random::<[u8; 16]>();
        token[15] = 0x80;
        test_db.commit_job(old_job, Some(token)).await;
        for job_id in [lower_job, upper_job] {
            test_db.commit_job(job_id, None).await;
        }

        let (mut transaction, _) = open_creation(&test_db, &guard_pool, creating_job).await;
        transaction
            .run(
                &Batch::new(vec![lenient_insert_token(token, creating_job)]),
                |results: &mut BatchResults| -> Result<(), BatchError> {
                    results.next()?;
                    Ok(())
                },
            )
            .await?;

        let mut prober = test_db.raw_pool.begin().await?;
        let probe = sqlx::raw_sql(&format!(
            "SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = {} FOR UPDATE NOWAIT",
            hex(&token)
        ))
        .execute(&mut *prober)
        .await;
        assert!(probe.is_err_and(|e| has_mysql_error_number(&e, 1205)));
        prober.rollback().await?;
        for (last_byte, job_id) in [(0x7f, lower_job), (0x81, upper_job)] {
            let mut neighbour = token;
            neighbour[15] = last_byte;
            let mut inserter = test_db.raw_pool.begin().await?;
            sqlx::raw_sql(&format!(
                "SET STATEMENT innodb_lock_wait_timeout = 1 FOR {}",
                insert_token(neighbour, job_id).as_str()
            ))
            .execute(&mut *inserter)
            .await?;
            inserter.commit().await?;
        }
        let delete = sqlx::query("DELETE FROM `jobs` WHERE `id` = ?")
            .bind(old_job)
            .execute(&test_db.raw_pool);
        let read_back_batch = Batch::new(vec![read_back_token(token)]);
        let commit = async {
            test_db.wait_for_lock_wait().await;
            transaction
                .commit(
                    Some(&read_back_batch),
                    |results: &mut BatchResults| -> Result<Option<JobId>, BatchError> {
                        Ok(results.next()?.into_optional_scalar()?)
                    },
                )
                .await
        };
        let (delete_result, read_back) =
            within_step_timeout(async { tokio::join!(delete, commit) }).await;

        assert_eq!(delete_result?.rows_affected(), 1);
        assert_eq!(read_back.map_err(|e| e.to_string()), Ok(Some(old_job)));
        assert_eq!(test_db.token_job(token).await, None);
        assert!(test_db.job_exists(creating_job).await);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

/// Opens a creation transaction on the guard: begins it with the fence read and a read of the
/// session's `innodb_snapshot_isolation`, and inserts job `creating_job`.
///
/// # Returns
///
/// A tuple containing:
///
/// * The guard of the open creation.
/// * Whether the creation's session has `innodb_snapshot_isolation` on.
///
/// # Panics
///
/// Panics if a step fails.
async fn open_creation(
    test_db: &TestDb,
    guard_pool: &MySqlPool,
    creating_job: JobId,
) -> (ManualTransaction, bool) {
    let (mut transaction, snapshot_isolation) = within_step_timeout(ManualTransaction::begin(
        guard_pool,
        &Batch::new(vec![
            test_db.fence_read(),
            Statement::test("SELECT CAST(@@innodb_snapshot_isolation AS UNSIGNED)"),
        ]),
        |results: &mut BatchResults| -> Result<bool, BatchError> {
            results.next()?;
            let snapshot_isolation = results
                .next()?
                .into_optional_scalar::<u64>()?
                .ok_or(BatchError::Sql(sqlx::Error::RowNotFound))?;
            Ok(snapshot_isolation != 0)
        },
    ))
    .await
    .expect("beginning the creation should succeed");
    transaction
        .execute_prepared(
            StatementKind::Test,
            sqlx::query(test_db.insert_job(creating_job).as_str()),
        )
        .await
        .expect("inserting the job should succeed");
    (transaction, snapshot_isolation)
}

/// Runs `creation`: a guarded creation of its job whose lenient token insert and read-back meet the
/// other session's row of the same token, committed or rolled back as `creation` says.
///
/// # Returns
///
/// The creation's read-back of the token's job ID, or the creation's error as a string.
///
/// # Panics
///
/// Panics if a step of the other session fails, a step times out, or the creation's session has
/// another `innodb_snapshot_isolation` setting than `creation`.
async fn create_job_beside_a_concurrent_token(
    test_db: &TestDb,
    guard_pool: &MySqlPool,
    creation: ConcurrentCreation,
) -> Result<Option<JobId>, String> {
    let ConcurrentCreation {
        creating_job,
        other_job,
        token,
        concurrent_token,
        snapshot_isolation,
    } = creation;
    let mut other = test_db
        .raw_pool
        .begin()
        .await
        .expect("the other session should begin");
    let other_insert = insert_token(token, other_job);
    if !matches!(concurrent_token, ConcurrentToken::CommittedBeforeTheInsert) {
        sqlx::raw_sql(other_insert.as_str())
            .execute(&mut *other)
            .await
            .expect("the other session's insert should succeed");
    }
    let (transaction, creation_snapshot_isolation) =
        open_creation(test_db, guard_pool, creating_job).await;
    assert_eq!(creation_snapshot_isolation, snapshot_isolation);
    if matches!(concurrent_token, ConcurrentToken::CommittedBeforeTheInsert) {
        sqlx::raw_sql(other_insert.as_str())
            .execute(&mut *other)
            .await
            .expect("the other session's insert should succeed");
    }
    let finish_other = async {
        if !matches!(concurrent_token, ConcurrentToken::CommittedBeforeTheInsert) {
            test_db.wait_for_lock_wait().await;
        }
        let result = match concurrent_token {
            ConcurrentToken::CommittedBeforeTheInsert
            | ConcurrentToken::CommittedWhileTheInsertWaits => other.commit().await,
            ConcurrentToken::RolledBackWhileTheInsertWaits => other.rollback().await,
        };
        result.expect("the other session should end");
    };
    if matches!(concurrent_token, ConcurrentToken::CommittedBeforeTheInsert) {
        finish_other.await;
        return commit_creation(transaction, creating_job, token).await;
    }
    let (read_back, ()) = within_step_timeout(async {
        tokio::join!(
            commit_creation(transaction, creating_job, token),
            finish_other
        )
    })
    .await;
    read_back
}

/// Commits a creation with its lenient token insert and the read-back of the token's job ID in the
/// same round trip.
///
/// # Returns
///
/// The read-back of the token's job ID, or the creation's error as a string.
async fn commit_creation(
    transaction: ManualTransaction,
    creating_job: JobId,
    token: [u8; 16],
) -> Result<Option<JobId>, String> {
    let close = Batch::new(vec![
        lenient_insert_token(token, creating_job),
        read_back_token(token),
    ]);
    transaction
        .commit(
            Some(&close),
            |results: &mut BatchResults| -> Result<Option<JobId>, BatchError> {
                results.next()?;
                Ok(results.next()?.into_optional_scalar()?)
            },
        )
        .await
        .map_err(|e| e.to_string())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn row_count_is_the_matched_count_of_the_ok_packet_after_a_guarded_update()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let outputs: Vec<u8> = (0..=u8::MAX).collect();
        for with_triggers in [false, true] {
            if with_triggers {
                test_db.install_job_triggers().await;
            }
            let job_ids = test_db.running_jobs(3).await;
            for outputs in [None, Some(outputs.as_slice())] {
                let update = |from: JobState, to: JobState, job_ids: &[JobId]| {
                    guarded_update_text(from, to, job_ids, outputs)
                };
                let unchanged = update(JobState::Running, JobState::Running, &job_ids[..1]);
                let cases = [
                    (
                        "all rows",
                        vec![update(JobState::Running, JobState::Succeeded, &job_ids)],
                        vec![3],
                    ),
                    (
                        "a row matched, then matched and left unchanged",
                        vec![unchanged.clone(), unchanged],
                        vec![1, 1],
                    ),
                    (
                        "a row in another state",
                        vec![update(JobState::Ready, JobState::Running, &job_ids[..1])],
                        vec![0],
                    ),
                    (
                        "a missing row",
                        vec![update(
                            JobState::Running,
                            JobState::Succeeded,
                            &[MISSING_JOB_ID],
                        )],
                        vec![0],
                    ),
                    (
                        "two of three rows",
                        vec![update(
                            JobState::Running,
                            JobState::Succeeded,
                            &[job_ids[0], job_ids[1], MISSING_JOB_ID],
                        )],
                        vec![2],
                    ),
                ];
                for (name, updates, expected) in cases {
                    let mut statements = vec![Statement::test("BEGIN")];
                    for update in updates {
                        statements.push(update);
                        statements.push(Statement::test("SELECT ROW_COUNT()"));
                    }
                    statements.push(Statement::test("ROLLBACK"));
                    let mut connection = test_db.raw_pool.acquire().await?;

                    let (results, failure) = drain(&mut connection, &statements).await;

                    let what = format!(
                        "{name}, outputs {}, triggers {with_triggers}",
                        outputs.is_some()
                    );
                    assert!(failure.is_none(), "{what}: {failure:?}");
                    let mut results = results.into_iter().skip(1);
                    for expected in expected {
                        let ok_count = results.next().map(|result| result.rows_affected());
                        let row_count = results
                            .next()
                            .map(StatementResult::into_optional_scalar::<i64>)
                            .transpose()?
                            .flatten();
                        assert_eq!(ok_count, Some(expected), "{what}");
                        assert_eq!(row_count, i64::try_from(expected).ok(), "{what}");
                    }
                }
            }
        }

        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_row_count_assertion_stops_a_missed_round_before_its_commit_and_a_hit_commits()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        let outputs: Vec<u8> = (0..=u8::MAX).collect();
        for with_triggers in [false, true] {
            if with_triggers {
                test_db.install_job_triggers().await;
            }
            for miss in [
                None,
                Some(Miss::WrongState),
                Some(Miss::MissingRow),
                Some(Miss::OneOfTwo),
            ] {
                for assertion in [Assertion::Signal, Assertion::None, Assertion::DoIf] {
                    let what = format!("{miss:?}, {assertion:?}, triggers {with_triggers}");
                    let round = AssertedRound::create(&test_db, miss).await;
                    let (parent, other, child) = (round.parent, round.other, round.child);
                    let before = test_db.committed_job(parent).await;
                    let statements = round.statements(&test_db, assertion, &outputs).await;
                    let mut connection = test_db.connect().await;

                    let (results, failure) = drain(&mut connection, &statements).await;

                    if miss.is_none() || assertion != Assertion::Signal {
                        assert!(failure.is_none(), "{what}: {failure:?}");
                        assert_eq!(results.len(), statements.len(), "{what}");
                        assert_eq!(in_transaction(&mut connection).await, 0, "{what}");
                        let parent_state = if matches!(miss, None | Some(Miss::OneOfTwo)) {
                            Some(JobState::BlockingOnChildren)
                        } else {
                            before.0
                        };
                        assert_eq!(
                            test_db.committed_job(parent).await,
                            (parent_state, 1),
                            "{what}"
                        );
                        assert_eq!(
                            test_db.committed_job(other).await.0,
                            Some(JobState::Cancelled),
                            "{what}"
                        );
                        connection.close().await?;
                        continue;
                    }
                    assert_eq!(
                        results
                            .iter()
                            .map(StatementResult::rows_affected)
                            .collect::<Vec<_>>(),
                        [0, round.num_rows - 1],
                        "{what}"
                    );
                    assert!(
                        failure.as_ref().is_some_and(is_row_count_assertion),
                        "{what}: {failure:?}"
                    );
                    assert_eq!(in_transaction(&mut connection).await, 1, "{what}");
                    let num_children: i64 =
                        sqlx::query_scalar("SELECT COUNT(*) FROM `jobs` WHERE `id` = ?")
                            .bind(child)
                            .fetch_one(&mut connection)
                            .await?;
                    let other_state: JobState =
                        sqlx::query_scalar("SELECT `state` FROM `jobs` WHERE `id` = ?")
                            .bind(other)
                            .fetch_one(&mut connection)
                            .await?;
                    assert_eq!(
                        (num_children, other_state),
                        (0, JobState::Running),
                        "{what}"
                    );
                    connection.close().await?;
                    assert_eq!(test_db.committed_job(parent).await, before, "{what}");
                    assert_eq!(
                        test_db.committed_job(other).await.0,
                        Some(JobState::Running),
                        "{what}"
                    );
                    assert!(!test_db.job_exists(child).await, "{what}");
                }
            }
        }

        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_row_count_assertion_on_the_guard_commits_a_hit_and_reports_a_miss_by_the_ok_count()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        for miss in [false, true] {
            let job_ids = test_db.running_jobs(3).await;
            let (parent, other, child) = (job_ids[0], job_ids[1], job_ids[2]);
            sqlx::query("DELETE FROM `jobs` WHERE `id` = ?")
                .bind(child)
                .execute(&test_db.raw_pool)
                .await?;
            if miss {
                test_db.set_job_state(parent, JobState::Ready).await;
            }
            let write = Batch::new(vec![
                guarded_update_text(
                    JobState::Running,
                    JobState::BlockingOnChildren,
                    &[parent],
                    Some(&[7]),
                ),
                row_count_assertion(1),
                guarded_update_text(JobState::Running, JobState::Cancelled, &[other], None),
                row_count_assertion(1),
                test_db.insert_child(child, parent).await,
            ]);
            let (transaction, ()) = ManualTransaction::begin(
                &test_db.connector.pool,
                &Batch::new(vec![test_db.fence_read()]),
                |results| {
                    results.next()?;
                    Ok::<(), DbError>(())
                },
            )
            .await?;

            let result = transaction
                .commit(Some(&write), |results| {
                    for _ in 0..2 {
                        let matched = results.next()?.rows_affected();
                        if matched != 1 {
                            return Err(DbError::CorruptedDbState(format!(
                                "a guarded update matched {matched} rows"
                            )));
                        }
                        results.next()?;
                    }
                    results.next()?;
                    Ok(())
                })
                .await;

            if miss {
                assert!(
                    matches!(
                        &result,
                        Err(DbError::CorruptedDbState(message))
                            if message == "a guarded update matched 0 rows"
                    ),
                    "{result:?}"
                );
                assert!(!test_db.job_exists(child).await);
                assert_eq!(
                    test_db.committed_job(other).await.0,
                    Some(JobState::Running)
                );
            } else {
                assert!(result.is_ok(), "{result:?}");
                assert_eq!(
                    test_db.committed_job(parent).await,
                    (Some(JobState::BlockingOnChildren), 1)
                );
            }
            assert_eq!(num_leaked_transactions(&test_db.config.name), 0);
        }

        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_connection_check_raises_the_assertion_after_an_update_that_matches_and_locks_nothing()
-> anyhow::Result<()> {
    within_test_timeout(async {
        let test_db = TestDb::create().await;
        test_db.running_jobs(2).await;
        let mut locker = test_db.connect().await;
        sqlx::raw_sql("BEGIN; SELECT `id` FROM `jobs` FOR UPDATE")
            .execute(&mut locker)
            .await?;
        let mut connection = test_db.connect().await;
        sqlx::raw_sql("SET SESSION innodb_lock_wait_timeout = 1")
            .execute(&mut connection)
            .await?;

        let (results, failure) = drain(&mut connection, &connection_check(Assertion::Signal)).await;

        assert_eq!(
            results
                .iter()
                .map(StatementResult::rows_affected)
                .collect::<Vec<_>>(),
            [0, 0]
        );
        assert!(
            failure.as_ref().is_some_and(is_row_count_assertion),
            "{failure:?}"
        );
        assert_eq!(in_transaction(&mut connection).await, 0);
        let (results, failure) = drain(&mut connection, &connection_check(Assertion::DoIf)).await;
        assert!(failure.is_none(), "{failure:?}");
        assert_eq!(results.len(), 3);

        sqlx::raw_sql("ROLLBACK").execute(&mut locker).await?;
        drop((connection, locker));
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_row_count_assertion_writes_no_binary_log_event() -> anyhow::Result<()> {
    within_test_timeout(async {
        if std::env::var("SPIDER_TEST_REQUIRE_LOG_BIN").as_deref() != Ok("1") {
            println!(
                "Not selected: set `SPIDER_TEST_REQUIRE_LOG_BIN=1` and point the test at a server \
                 started with `--log-bin`."
            );
            return Ok(());
        }
        let test_db = TestDb::create().await;
        let mut connection = test_db.root_pool.acquire().await?;
        let log_bin: i64 = sqlx::query_scalar("SELECT @@log_bin")
            .fetch_one(&mut *connection)
            .await?;
        assert_eq!(log_bin, 1, "the server's binary log should be on");

        sqlx::raw_sql("SET SESSION binlog_annotate_row_events = ON")
            .execute(&mut *connection)
            .await?;

        for (binlog_format, expected_events) in [
            ("ROW", &[ROW_FORMAT_UPDATE_EVENTS][..]),
            (
                "MIXED",
                &[ROW_FORMAT_UPDATE_EVENTS, STATEMENT_FORMAT_UPDATE_EVENTS][..],
            ),
            ("STATEMENT", &[STATEMENT_FORMAT_UPDATE_EVENTS][..]),
        ] {
            sqlx::raw_sql(&format!("SET SESSION binlog_format = '{binlog_format}'"))
                .execute(&mut *connection)
                .await?;
            let job_ids = test_db.running_jobs(2).await;
            test_db.set_job_state(job_ids[1], JobState::Ready).await;
            let (log_file, log_position) = binlog_position(&mut connection).await?;

            let mut hit_text = String::new();
            for (job_id, is_hit) in [(job_ids[0], true), (job_ids[1], false)] {
                let update = guarded_update_text(
                    JobState::Running,
                    JobState::Succeeded,
                    &[job_id],
                    Some(&[7]),
                );
                if is_hit {
                    update.as_str().clone_into(&mut hit_text);
                }
                let (results, failure) = drain(
                    &mut connection,
                    &[
                        Statement::test("BEGIN"),
                        update,
                        row_count_assertion(1),
                        Statement::test("COMMIT"),
                    ],
                )
                .await;
                if is_hit {
                    assert!(failure.is_none(), "{binlog_format}: {failure:?}");
                    assert_eq!(results.len(), 4, "{binlog_format}");
                } else {
                    assert!(
                        failure.as_ref().is_some_and(is_row_count_assertion),
                        "{binlog_format}: {failure:?}"
                    );
                    sqlx::raw_sql("ROLLBACK").execute(&mut *connection).await?;
                }
            }

            let events = binlog_events_since(&mut connection, &log_file, log_position).await?;
            let transactions = binlog_transactions_of_database(&events, &test_db.config.name);
            println!("{binlog_format}: {transactions:?}");
            assert_eq!(
                transactions.len(),
                1,
                "{binlog_format}: only the hit should be logged: {transactions:?}"
            );
            let event_types: Vec<&str> = transactions[0]
                .iter()
                .map(|(event_type, _)| event_type.as_str())
                .collect();
            assert!(
                expected_events.contains(&event_types.as_slice()),
                "{binlog_format}: {transactions:?}"
            );
            assert!(
                transactions[0].iter().any(|(event_type, info)| {
                    matches!(event_type.as_str(), "Annotate_rows" | "Query")
                        && info.ends_with(&hit_text)
                }),
                "{binlog_format}: the hit's update should be logged: {transactions:?}"
            );
            assert!(
                transactions[0]
                    .iter()
                    .all(|(_, info)| !info.contains("ROW_COUNT") && !info.contains("SIGNAL")),
                "{binlog_format}: {transactions:?}"
            );
        }

        drop(connection);
        test_db.database.drop_database().await;
        Ok(())
    })
    .await
}

/// # Returns
///
/// A tuple on success, containing:
///
/// * The name of the server's current binary log file.
/// * The position of the file's end.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryAs::fetch_one`]'s errors.
async fn binlog_position(connection: &mut MySqlConnection) -> Result<(String, u64), sqlx::Error> {
    sqlx::query_as("SHOW MASTER STATUS")
        .fetch_one(connection)
        .await
        .map(|row: (String, u64, String, String)| (row.0, row.1))
}

/// # Returns
///
/// The `(event type, info)` pairs of the events in binary log file `log_file` from `log_position`
/// on, with each info's bytes read as lossy UTF-8, on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryAs::fetch_all`]'s errors.
async fn binlog_events_since(
    connection: &mut MySqlConnection,
    log_file: &str,
    log_position: u64,
) -> Result<Vec<(String, String)>, sqlx::Error> {
    sqlx::query_as(&format!(
        "SHOW BINLOG EVENTS IN '{log_file}' FROM {log_position}"
    ))
    .fetch_all(connection)
    .await
    .map(|rows: Vec<(String, u64, String, u32, u64, Vec<u8>)>| {
        rows.into_iter()
            .map(|row| (row.2, String::from_utf8_lossy(&row.5).into_owned()))
            .collect()
    })
}

/// # Returns
///
/// The binary-log transactions in `events`, each a slice of `(event type, info)` pairs from its
/// `Gtid` event on, that hold an event of database `database`: a `Table_map` of one of its tables
/// or a `Query` run in it.
///
/// # Type Parameters
///
/// * `'events` - The lifetime of `events`.
fn binlog_transactions_of_database<'events>(
    events: &'events [(String, String)],
    database: &str,
) -> Vec<&'events [(String, String)]> {
    let table_map_marker = format!("({database}.");
    let query_marker = format!("use `{database}`;");
    events
        .chunk_by(|_, (event_type, _)| event_type != "Gtid")
        .filter(|transaction| {
            transaction
                .first()
                .is_some_and(|(event_type, _)| event_type == "Gtid")
                && transaction.iter().any(|(event_type, info)| {
                    (event_type == "Table_map" && info.contains(&table_map_marker))
                        || (event_type == "Query" && info.starts_with(&query_marker))
                })
        })
        .collect()
}

/// # Returns
///
/// The statement that raises [`ROW_COUNT_ASSERTION_MESSAGE`] unless the previous statement matched
/// exactly `num_rows` rows.
fn row_count_assertion(num_rows: u64) -> Statement {
    Statement::test("BEGIN NOT ATOMIC IF ROW_COUNT() <> ")
        .decimal(num_rows)
        .sql(formatcp!(
            " THEN SIGNAL SQLSTATE '45000' SET MYSQL_ERRNO = {ER_SIGNAL_EXCEPTION}, MESSAGE_TEXT \
             = '{ROW_COUNT_ASSERTION_MESSAGE}'; END IF; END"
        ))
}

/// # Returns
///
/// The check of a connection's row-count assertions with `assertion`: an update that matches no
/// row, then an assertion of 0 rows, which must pass, and an assertion of 1 row, which must raise.
fn connection_check(assertion: Assertion) -> Vec<Statement> {
    std::iter::once(Statement::test(
        "UPDATE `jobs` SET `state` = `state` WHERE FALSE",
    ))
    .chain(assertion.statement(0))
    .chain(assertion.statement(1))
    .collect()
}

/// # Returns
///
/// Whether `error` is the error of a row-count assertion.
fn is_row_count_assertion(error: &sqlx::Error) -> bool {
    has_mysql_error_number(error, ER_SIGNAL_EXCEPTION)
        && error
            .as_database_error()
            .is_some_and(|error| error.message() == ROW_COUNT_ASSERTION_MESSAGE)
}

/// # Returns
///
/// A statement that inserts the token row of `token` for job `job_id`.
fn insert_token(token: [u8; 16], job_id: JobId) -> Statement {
    Statement::test("INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES (")
        .hex(&token)
        .sql(", ")
        .id(job_id)
        .sql(")")
}

/// # Returns
///
/// A statement that inserts the token row of `token` for job `job_id` unless a row of `token`
/// exists.
fn lenient_insert_token(token: [u8; 16], job_id: JobId) -> Statement {
    insert_token(token, job_id).sql(" ON DUPLICATE KEY UPDATE `token` = `token`")
}

/// # Returns
///
/// A statement that reads the job ID of the token row of `token`.
fn read_back_token(token: [u8; 16]) -> Statement {
    Statement::test("SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = ").hex(&token)
}

/// # Returns
///
/// The statements of a reservation of [`RESERVATION_NUM_IDS`] job IDs that waits one second at most
/// for the counter's lock: [`counter_advance_batch`]'s statements between `BEGIN` and `COMMIT`.
fn reservation() -> Vec<Statement> {
    let advance = counter_advance_batch(RESERVATION_NUM_IDS, 1);
    std::iter::once(Statement::test("BEGIN"))
        .chain(advance.statements().iter().cloned())
        .chain(std::iter::once(Statement::test("COMMIT")))
        .collect()
}

/// # Returns
///
/// `bytes` as a hexadecimal literal.
fn hex(bytes: &[u8]) -> String {
    Statement::test("").hex(bytes).as_str().to_owned()
}

/// Sends `statements` as one batch on `connection` and drains its result stream.
///
/// # Returns
///
/// A tuple containing:
///
/// * The result of each statement that succeeded, in order.
/// * The error that ended the stream, if any.
///
/// # Panics
///
/// Panics if the stream doesn't end within [`STEP_TIMEOUT`].
async fn drain(
    connection: &mut MySqlConnection,
    statements: &[Statement],
) -> (Vec<StatementResult>, Option<sqlx::Error>) {
    let sql = render(statements);
    within_step_timeout(async {
        let mut stream = sqlx::raw_sql(&sql).fetch_many(connection);
        let mut results = Vec::new();
        let mut rows = Vec::new();
        loop {
            match stream.next().await {
                None => return (results, None),
                Some(Ok(Either::Right(row))) => rows.push(row),
                Some(Ok(Either::Left(done))) => results.push(StatementResult::new(
                    std::mem::take(&mut rows),
                    done.rows_affected(),
                )),
                Some(Err(e)) => return (results, Some(e)),
            }
        }
    })
    .await
}

/// # Returns
///
/// The value of `@@in_transaction` on `connection`.
///
/// # Panics
///
/// Panics if the read fails.
async fn in_transaction(connection: &mut MySqlConnection) -> u64 {
    sqlx::query_scalar("SELECT @@in_transaction")
        .fetch_one(connection)
        .await
        .expect("reading `@@in_transaction` should succeed")
}

/// Sets the job ID counter to `next_id`.
///
/// # Panics
///
/// Panics if the update fails.
async fn set_job_id_counter(connection: &mut MySqlConnection, next_id: u64) {
    sqlx::query("UPDATE `job_id_allocator` SET `next_id` = ? WHERE `id` = 0")
        .bind(next_id)
        .execute(connection)
        .await
        .expect("setting the counter should succeed");
}

/// # Returns
///
/// The job ID counter, read in a new session of `pool`.
///
/// # Panics
///
/// Panics if the read fails.
async fn read_job_id_counter(pool: &MySqlPool) -> u64 {
    sqlx::query_scalar("SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0")
        .fetch_one(pool)
        .await
        .expect("reading the counter should succeed")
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
