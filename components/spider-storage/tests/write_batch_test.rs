//! Which error a tree transition's write or a submitted root job's creation returns, and what it
//! sends and commits, when a statement of one of its text batches fails or misses its rows, and how
//! a write with a prepared statement among its text batches is sent, on `MariaDB` through a proxy
//! that records and cuts the commands of a connector in text transport.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_storage::PayloadTransport;
use spider_storage::db::ChildJobInsertion;
use spider_storage::db::DbError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::JobIdRangeReservation;
use spider_storage::db::JobStateUpdate;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::RootJobInsertion;
use spider_storage::db::SubmissionLookup;
use spider_storage::db::TreeTransition;
use sqlx::MySqlPool;
use tokio::time::Instant;

use super::db_proxy::DbProxy;
use super::mariadb_infra::IsolatedTestDb;
use super::mariadb_infra::TEST_LOCK_WAIT_TIMEOUT;
use super::mariadb_infra::create_raw_pool;
use super::mariadb_infra::create_test_resource_group;
use super::mariadb_infra::register_job;
use super::runtime_infra::ROUND_OPEN_PREFIX;
use super::task_graph_builder::submission_with_input;

/// The start of the SQL text of a job state update.
const UPDATE_PREFIX: &str = "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ";

/// The start of the SQL text of a child job insertion.
const CHILD_INSERTION_PREFIX: &str = "INSERT INTO `jobs` (`id`, `resource_group_id`, `parent_id`";

/// The start of the SQL text of a submitted root job's insertion.
const ROOT_JOB_INSERTION_PREFIX: &str = "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, ";

/// How the parent of a registration round is changed by raw SQL before the round.
#[derive(Clone, Copy, Debug)]
enum ParentChange {
    Moved,
    Deleted,
}

/// A connector in text transport that reaches its isolated database through a proxy, a pool that
/// reaches it directly, and a resource group of it.
struct Fixture {
    isolated_test_db: IsolatedTestDb,
    proxy: DbProxy,
    storage: MariaDbStorageConnector,
    pool: MySqlPool,
    resource_group_id: ResourceGroupId,
}

impl Fixture {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The fixture of a new isolated database whose connector's pool holds at most
    /// `max_connections` connections, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`MariaDbStorageConnector::connect`]'s errors.
    async fn create(max_connections: u32) -> anyhow::Result<Self> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let storage = MariaDbStorageConnector::connect(&{
            let mut proxied = proxy.config(&config);
            proxied.max_connections = max_connections;
            proxied.payload_transport = PayloadTransport::Text;
            proxied
        })
        .await?;
        let pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        Ok(Self {
            isolated_test_db,
            proxy,
            storage,
            pool,
            resource_group_id,
        })
    }

    /// Registers a job and starts it.
    ///
    /// # Returns
    ///
    /// The ID of the running job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`register_job`]'s errors.
    /// * [`InternalJobOrchestration::apply_tree_transition`]'s errors.
    async fn running_job(&self) -> anyhow::Result<JobId> {
        let (_, _, submission) = submission_with_input(b"parent").into_parts();
        let job_id = register_job(&self.storage, self.resource_group_id, &submission).await?;
        self.storage
            .apply_tree_transition(
                TreeTransition {
                    updates: vec![JobStateUpdate::new(
                        job_id,
                        JobState::Ready,
                        JobState::Running,
                    )],
                    child_insertions: Vec::new(),
                },
                &[],
            )
            .await?;
        Ok(job_id)
    }

    /// Reserves one job ID.
    ///
    /// # Returns
    ///
    /// The reserved ID on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobIdRangeReservation::reserve_job_id_range`]'s errors.
    async fn reserve_job_id(&self) -> Result<JobId, DbError> {
        Ok(self
            .storage
            .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
            .await?
            .first())
    }

    /// Writes the registration round of `parent_id`: its update to [`JobState::BlockingOnChildren`]
    /// with outputs, and one child under `child_id`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::apply_tree_transition`]'s errors.
    async fn register_child(&self, parent_id: JobId, child_id: JobId) -> Result<(), DbError> {
        let (_, _, submission) = submission_with_input(b"child").into_parts();
        self.storage
            .apply_tree_transition(
                TreeTransition {
                    updates: vec![JobStateUpdate {
                        outputs: Some(vec![vec![0x5a; 64]]),
                        ..JobStateUpdate::new(
                            parent_id,
                            JobState::Running,
                            JobState::BlockingOnChildren,
                        )
                    }],
                    child_insertions: vec![ChildJobInsertion {
                        parent_id,
                        root_id: parent_id,
                        depth: 1,
                        resource_group_id: self.resource_group_id,
                        compressed_job_submission: Arc::new(submission),
                    }],
                },
                &[child_id],
            )
            .await
    }

    /// Creates the root job `job_id` with `token` in the fixture's resource group, as a first
    /// attempt if `first_attempt`: opens its creation transaction, unless the creation is a
    /// deferred first attempt, and finishes it.
    ///
    /// # Returns
    ///
    /// The result of finishing the creation on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`anyhow::Error`] if the creation of a repeat finds a job for `token`.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::open_root_creation`]'s errors.
    /// * [`InternalJobOrchestration::ensure_root_creation_open`]'s errors.
    async fn create_root_job(
        &self,
        job_id: JobId,
        token: SubmissionToken,
        first_attempt: bool,
    ) -> anyhow::Result<Result<(), DbError>> {
        let (_, _, submission) = submission_with_input(b"root").into_parts();
        let insertion = RootJobInsertion {
            job_id,
            resource_group_id: self.resource_group_id,
            compressed_job_submission: submission,
            submission_token: token,
            first_attempt,
        };
        let pending = if first_attempt {
            self.storage.defer_root_creation(insertion)
        } else {
            let SubmissionLookup::Unsubmitted(pending) =
                self.storage.open_root_creation(insertion).await?
            else {
                anyhow::bail!("a new token should find no job");
            };
            pending
        };
        let open = self.storage.ensure_root_creation_open(pending).await?;
        Ok(self.storage.finish_root_creation(open).await)
    }

    /// Inserts a row of `token` for `job_id`, which has no job row, directly, so that a lookup of
    /// `token` joined with its job finds nothing.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::acquire`]'s errors.
    /// * [`sqlx::query::Query::execute`]'s errors.
    /// * [`sqlx::pool::PoolConnection::close`]'s errors.
    async fn insert_dangling_token_row(
        &self,
        token: SubmissionToken,
        job_id: JobId,
    ) -> anyhow::Result<()> {
        let mut connection = self.pool.acquire().await?;
        sqlx::query("SET SESSION foreign_key_checks = 0;")
            .execute(&mut *connection)
            .await?;
        sqlx::query("INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES (?, ?);")
            .bind(token.as_bytes().as_slice())
            .bind(job_id)
            .execute(&mut *connection)
            .await?;
        connection.close().await?;
        Ok(())
    }

    /// # Returns
    ///
    /// The job of `token`'s row, or `None` if it has none, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_optional`]'s errors.
    async fn token_job(&self, token: SubmissionToken) -> Result<Option<JobId>, sqlx::Error> {
        sqlx::query_scalar("SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = ?;")
            .bind(token.as_bytes().as_slice())
            .fetch_optional(&self.pool)
            .await
    }

    /// # Returns
    ///
    /// The state of `job_id`'s row, or `None` if it has none, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_optional`]'s errors.
    async fn row_state(&self, job_id: JobId) -> Result<Option<JobState>, sqlx::Error> {
        sqlx::query_scalar("SELECT `state` FROM `jobs` WHERE `id` = ?;")
            .bind(job_id)
            .fetch_optional(&self.pool)
            .await
    }

    /// # Returns
    ///
    /// The number of rows of children of `parent_id` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    async fn num_children(&self, parent_id: JobId) -> Result<i64, sqlx::Error> {
        sqlx::query_scalar("SELECT COUNT(*) FROM `jobs` WHERE `parent_id` = ?;")
            .bind(parent_id)
            .fetch_one(&self.pool)
            .await
    }

    /// # Returns
    ///
    /// The round trips of the last transaction that the connector opened, as the SQL texts of their
    /// queries, or `"<kind>"` for a command that isn't a text query.
    fn last_transaction_round_trips(&self) -> Vec<String> {
        self.proxy
            .commands_since_query(ROUND_OPEN_PREFIX)
            .into_iter()
            .filter(super::db_proxy::Command::is_round_trip)
            .map(|command| {
                command
                    .query
                    .unwrap_or_else(|| format!("<{:?}>", command.kind))
            })
            .collect()
    }

    /// Drops the fixture's database.
    async fn finish(self) {
        self.pool.close().await;
        drop(self.storage);
        drop(self.proxy);
        self.isolated_test_db.drop_database().await;
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_registration_round_whose_parent_missed_its_update_sends_nothing_after_the_update()
-> anyhow::Result<()> {
    let fixture = Fixture::create(4).await?;
    for (change, child_collides) in [
        (ParentChange::Moved, false),
        (ParentChange::Deleted, false),
        (ParentChange::Moved, true),
    ] {
        let what = format!("{change:?}, the child's ID colliding: {child_collides}");
        let parent_id = fixture.running_job().await?;
        let child_id = if child_collides {
            fixture.running_job().await?
        } else {
            fixture.reserve_job_id().await?
        };
        match change {
            ParentChange::Moved => {
                sqlx::query("UPDATE `jobs` SET `state` = ? WHERE `id` = ?;")
                    .bind(JobState::Ready)
                    .bind(parent_id)
                    .execute(&fixture.pool)
                    .await?;
            }
            ParentChange::Deleted => {
                sqlx::query("DELETE FROM `jobs` WHERE `id` = ?;")
                    .bind(parent_id)
                    .execute(&fixture.pool)
                    .await?;
            }
        }

        let result = fixture.register_child(parent_id, child_id).await;

        assert!(
            matches!(
                &result,
                Err(DbError::CorruptedDbState(message))
                    if message.contains("to move to BlockingOnChildren, but only 0 of them matched")
            ),
            "{what}: the round should return its parent's guard miss, got {result:?}"
        );
        let round_trips = fixture.last_transaction_round_trips();
        assert!(
            matches!(
                round_trips.as_slice(),
                [open, update] if open.starts_with(ROUND_OPEN_PREFIX)
                    && update.starts_with(UPDATE_PREFIX)
                    && !update.contains("INSERT")
                    && !update.contains("COMMIT")
            ),
            "{what}: the round should send nothing after its update batch, got {round_trips:?}"
        );
        assert_eq!(
            fixture.row_state(parent_id).await?,
            match change {
                ParentChange::Moved => Some(JobState::Ready),
                ParentChange::Deleted => None,
            },
            "{what}"
        );
        assert_eq!(fixture.num_children(parent_id).await?, 0, "{what}");
        if child_collides {
            assert_eq!(
                fixture.row_state(child_id).await?,
                Some(JobState::Running),
                "{what}"
            );
        }
    }
    fixture.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_id_collision_at_the_batch_with_the_commit_commits_nothing() -> anyhow::Result<()> {
    let fixture = Fixture::create(4).await?;
    let parent_id = fixture.running_job().await?;
    let existing_id = fixture.running_job().await?;

    let result = fixture.register_child(parent_id, existing_id).await;

    assert!(
        matches!(
            &result,
            Err(DbError::CorruptedDbState(message)) if message.contains("handed out twice")
        ),
        "a colliding child ID should be corruption, got {result:?}"
    );
    let round_trips = fixture.last_transaction_round_trips();
    assert!(
        matches!(
            round_trips.as_slice(),
            [_, update, insertion] if update.starts_with(UPDATE_PREFIX)
                && insertion.starts_with(CHILD_INSERTION_PREFIX)
                && insertion.ends_with("; COMMIT")
        ),
        "the `COMMIT` should ride on the child's insertion, got {round_trips:?}"
    );
    assert_eq!(fixture.row_state(parent_id).await?, Some(JobState::Running));
    assert_eq!(fixture.num_children(parent_id).await?, 0);
    let child_id = fixture.reserve_job_id().await?;
    fixture.register_child(parent_id, child_id).await?;
    assert_eq!(
        fixture.row_state(parent_id).await?,
        Some(JobState::BlockingOnChildren)
    );
    assert_eq!(fixture.num_children(parent_id).await?, 1);
    fixture.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_connection_cut_at_a_write_batch_is_an_sql_error_and_commits_nothing()
-> anyhow::Result<()> {
    for (prefix, max_connections) in [(UPDATE_PREFIX, 4), (CHILD_INSERTION_PREFIX, 1)] {
        let fixture = Fixture::create(max_connections).await?;
        let parent_id = fixture.running_job().await?;
        let child_id = fixture.reserve_job_id().await?;
        fixture.proxy.cut_connection_at_query(prefix);

        let started_at = Instant::now();
        let result = fixture.register_child(parent_id, child_id).await;
        let elapsed = started_at.elapsed();

        assert!(
            matches!(&result, Err(DbError::Sql(_))),
            "a connection cut at `{prefix}` should be an SQL error, got {result:?}"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "with {max_connections} pooled connections, the error at `{prefix}` should be \
             classified without waiting for a connection, took {elapsed:?}"
        );
        assert_eq!(fixture.row_state(parent_id).await?, Some(JobState::Running));
        assert_eq!(fixture.num_children(parent_id).await?, 0);
        fixture.register_child(parent_id, child_id).await?;
        assert_eq!(
            fixture.row_state(parent_id).await?,
            Some(JobState::BlockingOnChildren),
            "after a cut at `{prefix}`, the pool should write the round again"
        );
        fixture.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_round_with_an_error_message_batches_the_updates_around_its_prepared_update()
-> anyhow::Result<()> {
    let fixture = Fixture::create(4).await?;
    let succeeded = fixture.running_job().await?;
    let commit_ready = fixture.running_job().await?;
    let cancelled = fixture.running_job().await?;
    let failed_with_message = fixture.running_job().await?;
    let failed = fixture.running_job().await?;
    let with_outputs = |job_id: JobId, to: JobState, byte: u8| JobStateUpdate {
        outputs: Some(vec![vec![byte; 64]]),
        ..JobStateUpdate::new(job_id, JobState::Running, to)
    };

    fixture
        .storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![
                    with_outputs(succeeded, JobState::Succeeded, 0x11),
                    with_outputs(commit_ready, JobState::CommitReady, 0x22),
                    JobStateUpdate::new(cancelled, JobState::Running, JobState::Cancelled),
                    JobStateUpdate {
                        error_message: Some("the task failed".to_owned()),
                        ..JobStateUpdate::new(
                            failed_with_message,
                            JobState::Running,
                            JobState::Failed,
                        )
                    },
                    JobStateUpdate::new(failed, JobState::Running, JobState::Failed),
                ],
                child_insertions: Vec::new(),
            },
            &[],
        )
        .await?;

    let round_trips = fixture.last_transaction_round_trips();
    let num_updates = |query: &str| query.matches(UPDATE_PREFIX).count();
    let warm_round_trips: Vec<&String> = round_trips
        .iter()
        .filter(|round_trip| round_trip.as_str() != "<StmtPrepare>")
        .collect();
    assert!(
        matches!(
            warm_round_trips.as_slice(),
            [open, outputs_and_plain, error_message, plain, commit]
                if open.starts_with(ROUND_OPEN_PREFIX)
                    && outputs_and_plain.starts_with(UPDATE_PREFIX)
                    && num_updates(outputs_and_plain) == 3
                    && outputs_and_plain.contains("`serialized_job_outputs` = CASE `id`")
                    && error_message.as_str() == "<StmtExecute>"
                    && plain.starts_with(UPDATE_PREFIX)
                    && num_updates(plain) == 1
                    && commit.as_str() == "COMMIT"
        ),
        "the round should batch its outputs and plain updates before its error message update, \
         prepare that one, batch the plain update after it, and commit alone, got {round_trips:?}"
    );
    assert!(
        round_trips.len() - warm_round_trips.len() <= 1,
        "the round should prepare at most its error message update, got {round_trips:?}"
    );

    for (job_id, expected) in [
        (succeeded, (JobState::Succeeded, true, None)),
        (commit_ready, (JobState::CommitReady, true, None)),
        (cancelled, (JobState::Cancelled, false, None)),
        (
            failed_with_message,
            (JobState::Failed, false, Some("the task failed".to_owned())),
        ),
        (failed, (JobState::Failed, false, None)),
    ] {
        let (state, outputs, error_message): (JobState, Option<Vec<u8>>, Option<String>) =
            sqlx::query_as(
                "SELECT `state`, `serialized_job_outputs`, `error_message` FROM `jobs` WHERE `id` \
                 = ?;",
            )
            .bind(job_id)
            .fetch_one(&fixture.pool)
            .await?;
        assert_eq!(
            (state, outputs.is_some(), error_message),
            expected,
            "the committed row of job {job_id:?}"
        );
    }
    fixture.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_creations_colliding_job_row_or_token_fails_at_its_own_insert_and_commits_nothing()
-> anyhow::Result<()> {
    let fixture = Fixture::create(4).await?;
    let existing_id = fixture.running_job().await?;

    for (job_collides, token_collides, first_attempt, expected) in [
        (true, false, false, "the submitted job's row"),
        (true, false, true, "the submitted job's row"),
        (false, true, false, "the submitted job's submission token"),
        (true, true, false, "the submitted job's row"),
    ] {
        let what = format!(
            "job collides {job_collides}, token collides {token_collides}, first attempt \
             {first_attempt}"
        );
        let job_id = if job_collides {
            existing_id
        } else {
            fixture.reserve_job_id().await?
        };
        let token = SubmissionToken::generate();
        let dangling_id = fixture.reserve_job_id().await?;
        if token_collides {
            fixture
                .insert_dangling_token_row(token, dangling_id)
                .await?;
        }
        let result = fixture
            .create_root_job(job_id, token, first_attempt)
            .await?;

        assert!(
            matches!(
                &result,
                Err(DbError::CorruptedDbState(message))
                    if message.starts_with(&format!("inserting {expected} broke a key"))
            ),
            "{what}: the creation should fail at {expected}, got {result:?}"
        );
        let round_trips = fixture.last_transaction_round_trips();
        assert!(
            matches!(
                round_trips.as_slice(),
                [_, close] if close.starts_with(ROOT_JOB_INSERTION_PREFIX)
                    && close.ends_with("; COMMIT")
            ),
            "{what}: the creation should send its inserts and its commit in one batch, got \
             {round_trips:?}"
        );
        let expected_state = if job_collides {
            Some(JobState::Running)
        } else {
            None
        };
        assert_eq!(fixture.row_state(job_id).await?, expected_state, "{what}");
        let expected_token_job = token_collides.then_some(dangling_id);
        assert_eq!(
            fixture.token_job(token).await?,
            expected_token_job,
            "{what}"
        );
    }
    fixture.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_connection_cut_at_a_creations_close_batch_is_an_sql_error_and_commits_nothing()
-> anyhow::Result<()> {
    let fixture = Fixture::create(4).await?;
    for first_attempt in [false, true] {
        let job_id = fixture.reserve_job_id().await?;
        let token = SubmissionToken::generate();
        fixture
            .proxy
            .cut_connection_at_query(ROOT_JOB_INSERTION_PREFIX);

        let result = fixture
            .create_root_job(job_id, token, first_attempt)
            .await?;

        assert!(
            matches!(&result, Err(DbError::Sql(_))),
            "first attempt {first_attempt}: a connection cut at the close batch should be an SQL \
             error, got {result:?}"
        );
        assert_eq!(fixture.row_state(job_id).await?, None);
        assert_eq!(fixture.token_job(token).await?, None);
        fixture
            .create_root_job(job_id, token, first_attempt)
            .await??;
        assert_eq!(fixture.row_state(job_id).await?, Some(JobState::Running));
        assert_eq!(fixture.token_job(token).await?, Some(job_id));
    }
    fixture.finish().await;
    Ok(())
}
