//! The creation of a submitted root job: a first attempt's single fenced autocommit insert, or a
//! creation transaction, fenced and opened with the submission token's lookup, and the insert that
//! finishes it, which rides on its commit in text payload transport when its SQL text fits the
//! close budget. The creation of a job with aggregators of maps is always a transaction, since it
//! also inserts their rows.

use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use sqlx::mysql::MySqlQueryResult;

use crate::config::PayloadTransport;
use crate::db::DbError;
use crate::db::RootJobInsertion;
use crate::db::StartedRootCreation;
use crate::db::SubmissionLookup;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementLength;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::rendered_len;
use crate::db::mariadb::job::FENCED_INSERT_MISS_WHILE_HOLDING;
use crate::db::mariadb::job::map_aggregator_insertions;
use crate::db::mariadb::manual_transaction::COMMIT_STATEMENT;
use crate::db::mariadb::manual_transaction::ManualTransaction;
use crate::db::mariadb::merged_payload::MergedPayloadParameter;
use crate::db::mariadb::mysql_error::MYSQL_ER_BAD_NULL_ERROR;
use crate::db::mariadb::mysql_error::MYSQL_ER_FK_CONSTRAINT;
use crate::db::mariadb::mysql_error::has_mysql_error_number;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::db::mariadb::schema::STORAGE_FENCE_TABLE_NAME;
use crate::db::mariadb::slow_command::watch_command;

/// A submitted root job's creation that the service hands to the root's committer.
pub enum PendingRootCreation {
    /// The creation transaction is open and has found no job for the submission token.
    Open(OpenRootCreation),

    /// The creation of a first attempt, which is one fenced autocommit insert, or one fenced
    /// transaction if the job has aggregators of maps, once the root's committer runs the creation
    /// round.
    Deferred(RootJobInsertion),
}

/// The open creation transaction of a submitted root job, which holds this storage session's fence
/// and, unless the submission is a first attempt, has found no job for its submission token.
pub struct OpenRootCreation {
    transaction: ManualTransaction,
    insertion: RootJobInsertion,
}

/// The start of the insert of a submitted root job, up to its values.
const INSERT_JOB_QUERY_PREFIX: &str = formatcp!(
    "INSERT INTO `{JOBS_TABLE_NAME}` (`id`, `resource_group_id`, `state`, \
     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`, `payload`, \
     `submission_token`) VALUES ("
);

/// The SQL between the state and the merged payload of a submitted root job's insert: the empty
/// legacy payload columns.
const EMPTY_LEGACY_PAYLOADS: &str = ", '', '', ";

/// The commands that finish a creation transaction, whose last command commits it.
enum CreationClose {
    /// One batch that inserts the submitted job as a text statement, and on which the commit rides.
    Batched(Batch),

    /// The prepared insert of the submitted job, those of the rows of its aggregators of maps, and
    /// then the commit alone.
    PreparedJobInsertion,
}

impl MariaDbStorageConnector {
    /// Begins the creation transaction of `insertion` and checks this connector's session fence in
    /// it, in one round trip; unless `insertion` is a first attempt, looks `insertion`'s submission
    /// token up in the same round trip. A transaction that finds the token rolls back in the
    /// background, and a token of more than one job is logged as a warning. The transaction of a job
    /// with aggregators of maps has the isolation level `READ COMMITTED`, like every other one that
    /// writes their rows.
    ///
    /// # Returns
    ///
    /// What the transaction finds for the submission token, the job of the lowest ID whose row
    /// carries it, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::begin`]'s errors.
    /// * [`ManualTransaction::begin_read_committed`]'s errors.
    /// * [`BatchResults::next`]'s errors.
    /// * [`Self::check_fence_read`]'s errors.
    /// * [`crate::db::mariadb::batch::StatementResult::into_all`]'s errors.
    pub(super) async fn open_root_creation_transaction(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<PendingRootCreation>, DbError> {
        const SELECT_SUBMITTED_JOBS_QUERY_PREFIX: &str = formatcp!(
            "SELECT `id`, `resource_group_id` FROM `{JOBS_TABLE_NAME}` WHERE `submission_token` = "
        );

        let mut statements = vec![self.fence_read_statement()];
        if !insertion.first_attempt {
            statements.push(
                Statement::new(
                    StatementKind::ReadSubmittedJob,
                    SELECT_SUBMITTED_JOBS_QUERY_PREFIX,
                )
                .hex(insertion.submission_token.as_bytes())
                .sql(" ORDER BY `id` LIMIT 2"),
            );
        }
        let batch = Batch::new(statements);
        let read = |results: &mut BatchResults| {
            self.check_fence_read(results.next()?)?;
            if insertion.first_attempt {
                return Ok::<_, DbError>(Vec::new());
            }
            Ok(results.next()?.into_all::<(JobId, ResourceGroupId)>()?)
        };
        let (transaction, submitted_jobs) = if insertion.has_maps() {
            ManualTransaction::begin_read_committed(&self.pool, &batch, read).await?
        } else {
            ManualTransaction::begin(&self.pool, &batch, read).await?
        };
        let Some(&(job_id, resource_group_id)) = submitted_jobs.first() else {
            return Ok(SubmissionLookup::Unsubmitted(PendingRootCreation::Open(
                OpenRootCreation {
                    transaction,
                    insertion,
                },
            )));
        };
        transaction.roll_back_in_background();
        if let Some(&(other_job_id, _)) = submitted_jobs.get(1) {
            tracing::warn!(
                job_id = ? job_id,
                other_job_id = ? other_job_id,
                "The submission token of a repeated submission names more than one job; the job \
                 of the lowest ID answers it."
            );
        }
        Ok(SubmissionLookup::Submitted {
            job_id,
            resource_group_id,
        })
    }

    /// Starts `pending`: creates a deferred first attempt with [`Self::insert_first_attempt`], or in
    /// one transaction if the job has aggregators of maps, and leaves an open creation transaction
    /// open, without any I/O.
    ///
    /// # Returns
    ///
    /// Whether the creation is committed or still open on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::begin_fenced_read_committed_transaction`]'s errors.
    /// * [`Self::finish_open_root_creation`]'s errors.
    /// * [`Self::insert_first_attempt`]'s errors.
    pub(super) async fn start_pending_root_creation(
        &self,
        pending: PendingRootCreation,
    ) -> Result<StartedRootCreation<OpenRootCreation>, DbError> {
        let insertion = match pending {
            PendingRootCreation::Open(open) => return Ok(StartedRootCreation::Open(open)),
            PendingRootCreation::Deferred(insertion) => insertion,
        };
        if insertion.has_maps() {
            let transaction = self.begin_fenced_read_committed_transaction().await?;
            self.finish_open_root_creation(OpenRootCreation {
                transaction,
                insertion,
            })
            .await?;
        } else {
            self.insert_first_attempt(&insertion).await?;
        }
        Ok(StartedRootCreation::Committed)
    }

    /// Inserts the root job of `open` in [`JobState::Running`] with its merged payload and its
    /// submission token, and commits `open`'s transaction. With [`PayloadTransport::Text`], this
    /// takes one round trip if the SQL text of the insert and the commit fits the close budget of
    /// this connector's statement payload limit (see [`creation_close_budget`] and
    /// [`plan_creation_close`]). Otherwise, and always with [`PayloadTransport::Binary`] and for a
    /// job with aggregators of maps, the insert is a prepared statement before the commit, and the
    /// rows of the aggregators follow it.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::commit`]'s errors.
    /// * [`ManualTransaction::execute_prepared`]'s errors, which [`classify_insert_failure`] maps.
    pub(super) async fn finish_open_root_creation(
        &self,
        open: OpenRootCreation,
    ) -> Result<(), DbError> {
        const INSERT_JOB_QUERY: &str =
            formatcp!("{INSERT_JOB_QUERY_PREFIX}?, ?, ?{EMPTY_LEGACY_PAYLOADS}?, ?);");

        let OpenRootCreation {
            mut transaction,
            insertion,
        } = open;
        let close = match self.payload_transport {
            PayloadTransport::Binary => CreationClose::PreparedJobInsertion,
            PayloadTransport::Text if insertion.has_maps() => CreationClose::PreparedJobInsertion,
            PayloadTransport::Text => plan_creation_close(
                &insertion,
                creation_close_budget(self.max_statement_payload),
            ),
        };
        match close {
            CreationClose::Batched(close) => {
                transaction
                    .commit(Some(&close), read_batched_creation_close)
                    .await
            }
            CreationClose::PreparedJobInsertion => {
                transaction
                    .execute_prepared(
                        StatementKind::InsertJob,
                        sqlx::query(INSERT_JOB_QUERY)
                            .bind(insertion.job_id)
                            .bind(insertion.resource_group_id)
                            .bind(JobState::Running)
                            .bind(MergedPayloadParameter {
                                submission: &insertion.compressed_job_submission,
                            })
                            .bind(insertion.submission_token.as_bytes().as_slice()),
                    )
                    .await
                    .map_err(|e| classify_insert_failure(e.into()))?;
                let maps = [(
                    insertion.job_id,
                    insertion.compressed_job_submission.map_positions(),
                )];
                for mut insertion in map_aggregator_insertions(&maps) {
                    transaction
                        .execute_prepared(
                            StatementKind::InsertAggregators,
                            insertion.build().persistent(false),
                        )
                        .await?;
                }
                transaction.commit(None, |_| Ok::<(), DbError>(())).await
            }
        }
    }

    /// Inserts the root job of `insertion`, a first attempt, in [`JobState::Running`] with its
    /// merged payload and its submission token, in one prepared autocommit statement that writes
    /// only while the fence row holds this connector's session.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if:
    ///   * The insert reports another number of rows than one.
    ///   * The insert is fenced off while the fence still holds this connector's session.
    ///   * The job's resource group does not exist.
    ///   * A job with the job's ID exists already.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::acquire`]'s errors.
    /// * [`Self::probe_fence`]'s errors.
    /// * [`watch_command`]'s errors, as [`DbError::Sql`], for any error other than the ones above.
    async fn insert_first_attempt(&self, insertion: &RootJobInsertion) -> Result<(), DbError> {
        const QUERY: &str = formatcp!(
            "{INSERT_JOB_QUERY_PREFIX}?, (SELECT ? FROM `{STORAGE_FENCE_TABLE_NAME}` WHERE `id` = \
             ? AND `session_id` = ? LOCK IN SHARE MODE), {running}{EMPTY_LEGACY_PAYLOADS}?, ?);",
            running = JobState::Running.as_quoted_str(),
        );

        let job_id = insertion.job_id;
        let mut connection = self.pool.acquire().await?;
        let result = watch_command(
            "submit_job.insert",
            StatementKind::InsertJob,
            None,
            sqlx::query(QUERY)
                .bind(job_id)
                .bind(insertion.resource_group_id)
                .bind(self.fence_id)
                .bind(self.session_id)
                .bind(MergedPayloadParameter {
                    submission: &insertion.compressed_job_submission,
                })
                .bind(insertion.submission_token.as_bytes().as_slice())
                .execute(&mut *connection),
            |done: &MySqlQueryResult| Some(done.rows_affected()),
        )
        .await;
        match result {
            Ok(done) if done.rows_affected() == 1 => Ok(()),
            Ok(done) => Err(DbError::CorruptedDbState(format!(
                "the insert of submitted job `{job_id}` reported {} rows",
                done.rows_affected()
            ))),
            Err(e) if has_mysql_error_number(&e, &[MYSQL_ER_BAD_NULL_ERROR]) => {
                self.probe_fence(&mut connection).await?;
                Err(DbError::CorruptedDbState(
                    FENCED_INSERT_MISS_WHILE_HOLDING.to_owned(),
                ))
            }
            Err(e) if has_mysql_error_number(&e, &[MYSQL_ER_FK_CONSTRAINT]) => {
                Err(DbError::CorruptedDbState(format!(
                    "the resource group of submitted job `{job_id}` does not exist: {e}"
                )))
            }
            Err(e) if is_duplicate_entry(&e) => Err(DbError::CorruptedDbState(format!(
                "job `{job_id}` was handed out twice: {e}"
            ))),
            Err(e) => Err(e.into()),
        }
    }
}

/// The budget of the SQL text of a creation transaction's close batch: `max_statement_payload`
/// whole, which is above the batch budget of a tree transition's batches (see
/// [`crate::db::mariadb::batch::batch_budget`]), so that the close of a large submission takes one
/// round trip.
///
/// This is a temporary solution, until payloads move to a separate value store: hexadecimal text
/// doubles a payload on the wire and makes the database parse it.
///
/// # Returns
///
/// The budget.
fn creation_close_budget(max_statement_payload: u64) -> usize {
    usize::try_from(max_statement_payload).unwrap_or(usize::MAX)
}

/// Plans the commands that finish the creation transaction of `insertion`, from the length of the
/// SQL text of the submitted job's insert, without rendering it: one batch of the job's insert as a
/// text statement if its SQL text, with the commit that rides on it, fits `budget`; otherwise the
/// job's prepared insert.
///
/// # Returns
///
/// The planned commands, with their batch rendered.
fn plan_creation_close(insertion: &RootJobInsertion, budget: usize) -> CreationClose {
    let command_len = rendered_len(
        [
            write_root_job_insertion_text::<StatementLength>(insertion).get(),
            COMMIT_STATEMENT.len(),
        ]
        .into_iter(),
    );
    if command_len > budget {
        return CreationClose::PreparedJobInsertion;
    }
    let close = Batch::new(vec![write_root_job_insertion_text::<Statement>(insertion)]);
    debug_assert!(
        rendered_len([close.len(), COMMIT_STATEMENT.len()].into_iter()) == command_len,
        "a creation's close batch should have its planned length"
    );
    CreationClose::Batched(close)
}

/// Writes the insert of the submitted root job of `insertion` for a text batch: the prepared insert
/// of [`MariaDbStorageConnector::finish_open_root_creation`] with its IDs and state as literals and
/// its merged payload and submission token as hexadecimal literals.
///
/// # Type Parameters
///
/// * `TextType` - What the statement is written as: its text or only its length.
///
/// # Returns
///
/// The written statement.
fn write_root_job_insertion_text<TextType: StatementText>(
    insertion: &RootJobInsertion,
) -> TextType {
    TextType::new(StatementKind::InsertJob, INSERT_JOB_QUERY_PREFIX)
        .id(insertion.job_id)
        .sql(", ")
        .id(insertion.resource_group_id)
        .sql(", ")
        .job_state(JobState::Running)
        .sql(EMPTY_LEGACY_PAYLOADS)
        .hex_concat(&insertion.compressed_job_submission.merged_payload_pieces())
        .sql(", ")
        .hex(insertion.submission_token.as_bytes())
        .sql(")")
}

/// Reads `results`, the results of [`CreationClose::Batched`]'s batch: the submitted job's insert.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`BatchResults::next`]'s errors, which [`classify_insert_failure`] maps.
fn read_batched_creation_close(results: &mut BatchResults) -> Result<(), DbError> {
    results
        .next()
        .map_err(|e| classify_insert_failure(e.into()))?;
    Ok(())
}

/// Classifies `error`, the failure of the insert of a submitted job's row in its creation
/// transaction, whose ID the creation allocated and whose resource group the service found before.
///
/// # Returns
///
/// * [`DbError::CorruptedDbState`] if the insert found a row of the same key or no row that a
///   foreign key requires.
/// * `error` unchanged otherwise.
fn classify_insert_failure(error: DbError) -> DbError {
    match error {
        DbError::Sql(error)
            if is_duplicate_entry(&error)
                || has_mysql_error_number(&error, &[MYSQL_ER_FK_CONSTRAINT]) =>
        {
            DbError::CorruptedDbState(format!(
                "inserting the submitted job's row broke a key: {error}"
            ))
        }
        error => error,
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;
    use std::num::NonZeroU64;
    use std::time::Duration;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use spider_core::job::JobState;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SubmissionToken;
    use spider_core::types::io::TaskGraphInputBuilder;
    use sqlx::Row;
    use tracing::Level;

    use super::CreationClose;
    use super::plan_creation_close;
    use super::write_root_job_insertion_text;
    use crate::DatabaseConfig;
    use crate::PayloadTransport;
    use crate::db::DbError;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobIdRangeReservation;
    use crate::db::MariaDbStorageConnector;
    use crate::db::RootJobInsertion;
    use crate::db::StartedRootCreation;
    use crate::db::SubmissionLookup;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::batch::StatementLength;
    use crate::db::mariadb::job::FENCED_INSERT_MISS_WHILE_HOLDING;
    use crate::db_proxy_test_infra::CommandKind;
    use crate::db_proxy_test_infra::CutPoint;
    use crate::db_proxy_test_infra::DbProxy;
    use crate::job_submission::ValidatedCompressedJobSubmission;
    use crate::job_submission::create_validated_submission;
    use crate::log_capture_test_infra::CapturedLogs;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::mariadb_test_infra::has_mysql_error_number;
    use crate::mariadb_test_infra::root_credentials;
    use crate::state::test_utils::create_test_task_graph;

    const JOB_ID: JobId = JobId::from(7);

    /// `MySQL` error number of a syntax error.
    const MYSQL_ER_PARSE_ERROR: u16 = 1064;

    /// A committed root job's row, as [`committed_root_job`] reads it.
    type CommittedRootJob = (
        JobState,
        ResourceGroupId,
        Option<JobId>,
        Option<JobId>,
        u16,
        Vec<u8>,
        Vec<u8>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
    );

    /// How a test creates a submitted root job.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Creation {
        /// A repeated submission: its transaction is opened with the token's lookup.
        Repeat,

        /// A first attempt without early publication: its transaction is opened without a lookup.
        OpenedFirstAttempt,

        /// A first attempt with early publication: one fenced autocommit insert.
        DeferredFirstAttempt,
    }

    impl Creation {
        /// # Returns
        ///
        /// Whether the creation is of a first attempt.
        const fn first_attempt(self) -> bool {
            !matches!(self, Self::Repeat)
        }
    }

    #[tokio::test]
    async fn a_root_jobs_text_insert_holds_its_ids_state_merged_payload_and_token_and_its_length() {
        let token = SubmissionToken::from_bytes(std::array::from_fn(|index| {
            u8::try_from(index).expect("a token's byte index should fit in a byte")
        }));
        for (num_input_bytes, job_id, resource_group_id) in
            [(0, 1, u64::MAX), (20_000, u64::MAX, 9)]
        {
            let insertion = RootJobInsertion {
                job_id: JobId::from(job_id),
                resource_group_id: ResourceGroupId::from(resource_group_id),
                compressed_job_submission: incompressible_submission(num_input_bytes),
                submission_token: token,
                first_attempt: false,
            };
            let text = write_root_job_insertion_text::<Statement>(&insertion);

            assert_eq!(
                text.as_str(),
                format!(
                    "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
                     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`, \
                     `payload`, `submission_token`) VALUES ({job_id}, {resource_group_id}, \
                     'Running', '', '', {}, X'000102030405060708090A0B0C0D0E0F')",
                    hex_literal(
                        &insertion
                            .compressed_job_submission
                            .merged_payload_pieces()
                            .concat()
                    ),
                )
            );
            assert_eq!(text.kind(), StatementKind::InsertJob);
            assert_eq!(
                write_root_job_insertion_text::<StatementLength>(&insertion).get(),
                text.len()
            );
        }
    }

    #[test]
    fn a_creation_closes_in_one_batch_exactly_when_its_insert_and_its_commit_fit_the_budget()
    -> anyhow::Result<()> {
        for (num_input_bytes, first_attempt) in
            [(1, false), (1, true), (20_000, false), (20_000, true)]
        {
            let what = format!("{num_input_bytes} input bytes, first attempt {first_attempt}");
            let insertion = RootJobInsertion {
                job_id: JOB_ID,
                resource_group_id: ResourceGroupId::from(u64::MAX),
                compressed_job_submission: incompressible_submission(num_input_bytes),
                submission_token: SubmissionToken::generate(),
                first_attempt,
            };
            let insertion_text = write_root_job_insertion_text::<Statement>(&insertion)
                .as_str()
                .to_owned();
            let command_len = format!("{insertion_text}; COMMIT").len();

            let CreationClose::Batched(close) = plan_creation_close(&insertion, command_len) else {
                anyhow::bail!("{what}: a close of exactly the budget should be one batch");
            };
            assert_eq!(
                close
                    .statements()
                    .iter()
                    .map(|statement| statement.as_str().to_owned())
                    .collect::<Vec<_>>(),
                [insertion_text],
                "{what}"
            );
            assert!(
                matches!(
                    plan_creation_close(&insertion, command_len - 1),
                    CreationClose::PreparedJobInsertion
                ),
                "{what}: a close 1 byte over the budget should prepare the job's insert"
            );
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn each_creation_writes_its_job_merged_payload_and_token_in_its_round_trips()
    -> anyhow::Result<()> {
        const SMALL_STATEMENT_PAYLOAD: u64 = 16 * 1024;

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;

        let (text, binary) = (PayloadTransport::Text, PayloadTransport::Binary);
        let default_limit = storage.max_statement_payload;
        let over_default_close_budget = usize::try_from(default_limit / 2)? + 100_000;
        for (payload_transport, max_statement_payload, num_input_bytes, is_batched) in [
            (text, default_limit, 0, true),
            (text, default_limit, 40_000, true),
            (text, default_limit, over_default_close_budget, false),
            (text, SMALL_STATEMENT_PAYLOAD, 5_000, true),
            (text, SMALL_STATEMENT_PAYLOAD, 10_000, false),
            (binary, default_limit, 0, false),
            (binary, default_limit, 40_000, false),
        ] {
            for creation in [
                Creation::Repeat,
                Creation::OpenedFirstAttempt,
                Creation::DeferredFirstAttempt,
            ] {
                let what = format!(
                    "{payload_transport}, statement payload limit {max_statement_payload}, \
                     {num_input_bytes} input bytes, {creation:?}"
                );
                let limited = MariaDbStorageConnector {
                    max_statement_payload,
                    payload_transport,
                    ..storage.clone()
                };
                let job_id = reserve_job_id(&limited).await?;
                let token = SubmissionToken::generate();
                let submission = incompressible_submission(num_input_bytes);
                let insertion = RootJobInsertion {
                    job_id,
                    resource_group_id,
                    compressed_job_submission: incompressible_submission(num_input_bytes),
                    submission_token: token,
                    first_attempt: creation.first_attempt(),
                };

                let start = proxy.next_command_sequence();
                create_root_job(&limited, insertion, creation).await??;

                assert_creation_round_trips(
                    &callers_round_trips(&proxy, start),
                    creation,
                    is_batched,
                    &what,
                );
                assert_eq!(
                    committed_root_job(&raw_pool, job_id).await?,
                    (
                        JobState::Running,
                        resource_group_id,
                        None,
                        None,
                        0,
                        Vec::new(),
                        Vec::new(),
                        Some(submission.merged_payload_pieces().concat()),
                        Some(token.as_bytes().to_vec()),
                    ),
                    "{what}"
                );
            }
        }
        raw_pool.close().await;
        drop(storage);
        drop(proxy);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn adjacent_hex_literals_are_not_one_value() -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let raw_pool = create_raw_pool(&isolated_test_db.config()).await;

        let result = sqlx::raw_sql("SELECT X'01' X'0203'")
            .execute(&raw_pool)
            .await;

        assert!(
            matches!(&result, Err(error) if has_mysql_error_number(error, MYSQL_ER_PARSE_ERROR)),
            "adjacent hex literals gave {result:?}"
        );
        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_first_attempt_under_a_handed_out_job_id_is_corruption_and_writes_nothing()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let job_id = reserve_job_id(&storage).await?;
        let first_token = SubmissionToken::generate();
        create_root_job(
            &storage,
            insertion(job_id, resource_group_id, first_token, true),
            Creation::DeferredFirstAttempt,
        )
        .await??;

        let second_token = SubmissionToken::generate();
        let result = create_root_job(
            &storage,
            insertion(job_id, resource_group_id, second_token, true),
            Creation::DeferredFirstAttempt,
        )
        .await?;

        assert!(
            matches!(
                &result,
                Err(DbError::CorruptedDbState(message))
                    if message.starts_with(&format!("job `{job_id}` was handed out twice"))
            ),
            "a first attempt under a handed-out job ID gave {result:?}"
        );
        assert_eq!(token_jobs(&raw_pool, first_token).await?, [job_id]);
        assert_eq!(token_jobs(&raw_pool, second_token).await?, Vec::new());
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_first_attempt_that_writes_no_row_while_the_fence_holds_is_corruption()
    -> anyhow::Result<()> {
        const NULL_GROUP_TRIGGER: &str = "CREATE TRIGGER `null_group` BEFORE INSERT ON `jobs` FOR \
                                          EACH ROW SET NEW.`resource_group_id` = NULL";

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let job_id = reserve_job_id(&storage).await?;
        let token = SubmissionToken::generate();
        sqlx::raw_sql(NULL_GROUP_TRIGGER).execute(&raw_pool).await?;

        let result = create_root_job(
            &storage,
            insertion(job_id, resource_group_id, token, true),
            Creation::DeferredFirstAttempt,
        )
        .await?;

        assert!(
            matches!(
                &result,
                Err(DbError::CorruptedDbState(message))
                    if message == FENCED_INSERT_MISS_WHILE_HOLDING
            ),
            "a fenced insert's miss while the fence holds gave {result:?}"
        );
        assert_eq!(token_jobs(&raw_pool, token).await?, Vec::new());
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_first_attempt_at_read_committed_holds_the_fence_row_until_it_commits()
    -> anyhow::Result<()> {
        const SET_READ_COMMITTED: &str = "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED;";
        const SELECT_ISOLATION_LEVEL: &str = "SELECT @@SESSION.tx_isolation;";
        const LOCK_RESOURCE_GROUP: &str =
            "SELECT `id` FROM `resource_groups` WHERE `id` = ? FOR UPDATE;";
        const LOCK_FENCE_WITHOUT_WAITING: &str =
            "SELECT `session_id` FROM `storage_fence` WHERE `id` = ? FOR UPDATE NOWAIT;";
        const MYSQL_ER_LOCK_WAIT_TIMEOUT: u16 = 1205;

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&DatabaseConfig {
            max_connections: 1,
            ..config.clone()
        })
        .await?;
        let root_pool = create_raw_pool(&DatabaseConfig {
            credentials: root_credentials(),
            ..config.clone()
        })
        .await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let job_id = reserve_job_id(&storage).await?;
        let token = SubmissionToken::generate();
        sqlx::query(SET_READ_COMMITTED)
            .execute(&storage.pool)
            .await?;
        let isolation_level: String = sqlx::query_scalar(SELECT_ISOLATION_LEVEL)
            .fetch_one(&storage.pool)
            .await?;
        assert_eq!(isolation_level, "READ-COMMITTED");
        let mut holder_tx = root_pool.begin().await?;
        sqlx::query(LOCK_RESOURCE_GROUP)
            .bind(resource_group_id)
            .execute(&mut *holder_tx)
            .await?;
        let creating_storage = storage.clone();
        let creation_join_handle = tokio::spawn(async move {
            create_root_job(
                &creating_storage,
                insertion(job_id, resource_group_id, token, true),
                Creation::DeferredFirstAttempt,
            )
            .await
        });
        tokio::time::timeout(
            TEST_LOCK_WAIT_TIMEOUT,
            wait_for_blocked_job_insert(&root_pool),
        )
        .await
        .map_err(|_| anyhow::anyhow!("the first attempt should block on its resource group"))?;

        let mut prober_tx = root_pool.begin().await?;
        let probe_result = sqlx::query(LOCK_FENCE_WITHOUT_WAITING)
            .bind(storage.fence_id)
            .execute(&mut *prober_tx)
            .await;
        prober_tx.rollback().await?;
        assert!(
            probe_result
                .as_ref()
                .is_err_and(|e| has_mysql_error_number(e, MYSQL_ER_LOCK_WAIT_TIMEOUT)),
            "a blocked first attempt should hold the fence row, got {probe_result:?}"
        );
        holder_tx.commit().await?;
        tokio::time::timeout(TEST_LOCK_WAIT_TIMEOUT, creation_join_handle).await????;
        assert_eq!(token_jobs(&root_pool, token).await?, [job_id]);
        root_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_lying_first_attempt_adds_a_job_of_its_token_that_no_repeat_is_answered_with()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let token = SubmissionToken::generate();
        let first_job_id = reserve_job_id(&storage).await?;
        create_root_job(
            &storage,
            insertion(first_job_id, resource_group_id, token, true),
            Creation::DeferredFirstAttempt,
        )
        .await??;
        let second_job_id = reserve_job_id(&storage).await?;

        create_root_job(
            &storage,
            insertion(second_job_id, resource_group_id, token, true),
            Creation::DeferredFirstAttempt,
        )
        .await??;

        assert_eq!(
            token_jobs(&raw_pool, token).await?,
            [first_job_id, second_job_id]
        );
        let logs = CapturedLogs::default();
        let capture = logs.capture();
        let repeat_job_id = reserve_job_id(&storage).await?;
        let lookup = storage
            .open_root_creation(insertion(repeat_job_id, resource_group_id, token, false))
            .await?;
        drop(capture);
        assert!(
            matches!(
                lookup,
                SubmissionLookup::Submitted {
                    job_id,
                    resource_group_id: found_resource_group_id,
                } if job_id == first_job_id && found_resource_group_id == resource_group_id
            ),
            "a repeat of a token of two jobs should be answered with the first"
        );
        let warnings: Vec<_> = logs
            .events()
            .into_iter()
            .filter(|event| event.level == Level::WARN)
            .collect();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(
            (
                warnings[0].field("job_id"),
                warnings[0].field("other_job_id")
            ),
            (
                Some(format!("{first_job_id:?}").as_str()),
                Some(format!("{second_job_id:?}").as_str())
            )
        );
        assert_eq!(
            token_jobs(&raw_pool, token).await?,
            [first_job_id, second_job_id]
        );
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_first_attempt_whose_answer_is_lost_is_committed_once_and_answers_its_repeat()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;

        for (cut_point, is_committed) in [
            (CutPoint::AfterTheServersAnswer, true),
            (CutPoint::BeforeForwarding, false),
        ] {
            let what = format!("a connection cut {cut_point:?}");
            let token = SubmissionToken::generate();
            let job_id = reserve_job_id(&storage).await?;
            proxy.cut_connection_at_command(CommandKind::StmtExecute, cut_point);

            let result = create_root_job(
                &storage,
                insertion(job_id, resource_group_id, token, true),
                Creation::DeferredFirstAttempt,
            )
            .await?;

            assert!(
                matches!(&result, Err(DbError::Sql(_))),
                "{what}: the first attempt gave {result:?}"
            );
            let expected_jobs = if is_committed {
                vec![job_id]
            } else {
                Vec::new()
            };
            assert_eq!(token_jobs(&raw_pool, token).await?, expected_jobs, "{what}");
            let repeat_job_id = reserve_job_id(&storage).await?;
            let repeat = insertion(repeat_job_id, resource_group_id, token, false);
            match storage.open_root_creation(repeat).await? {
                SubmissionLookup::Submitted {
                    job_id: found_job_id,
                    ..
                } => assert!(
                    is_committed && found_job_id == job_id,
                    "{what}: the repeat found {found_job_id}"
                ),
                SubmissionLookup::Unsubmitted(pending) => {
                    assert!(!is_committed, "{what}: the repeat found no job");
                    let StartedRootCreation::Open(open) =
                        storage.start_root_creation(pending).await?
                    else {
                        anyhow::bail!("{what}: an opened creation should stay open");
                    };
                    storage.finish_root_creation(open).await?;
                    assert_eq!(
                        token_jobs(&raw_pool, token).await?,
                        [repeat_job_id],
                        "{what}"
                    );
                }
            }
        }
        raw_pool.close().await;
        drop(storage);
        drop(proxy);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    /// Creates the root job of `insertion` with `storage` as `creation` says: opens its creation
    /// transaction, unless the creation is a deferred first attempt, and starts and, if it is open,
    /// finishes it.
    ///
    /// # Returns
    ///
    /// The result of the creation's start and finish on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`anyhow::Error`] if the creation of a repeat finds a job for its token.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::open_root_creation`]'s errors.
    /// * [`InternalJobOrchestration::start_root_creation`]'s errors, inside the returned result.
    async fn create_root_job(
        storage: &MariaDbStorageConnector,
        insertion: RootJobInsertion,
        creation: Creation,
    ) -> anyhow::Result<Result<(), DbError>> {
        let pending = if creation == Creation::DeferredFirstAttempt {
            storage.defer_root_creation(insertion)
        } else {
            let SubmissionLookup::Unsubmitted(pending) =
                storage.open_root_creation(insertion).await?
            else {
                anyhow::bail!("a new token should find no job");
            };
            pending
        };
        Ok(match storage.start_root_creation(pending).await {
            Ok(StartedRootCreation::Committed) => Ok(()),
            Ok(StartedRootCreation::Open(open)) => storage.finish_root_creation(open).await,
            Err(e) => Err(e),
        })
    }

    /// Asserts that `round_trips`, the round trips of a creation described by `what`, are:
    ///
    /// * For a deferred first attempt: its one prepared insert.
    /// * If `is_batched`: its open and one text batch of its insert and its commit.
    /// * Otherwise: its open, its job's prepared insert and its commit.
    ///
    /// The open of a repeat looks the token up in the jobs table.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    fn assert_creation_round_trips(
        round_trips: &[(CommandKind, Option<String>)],
        creation: Creation,
        is_batched: bool,
        what: &str,
    ) {
        const JOB_INSERTION_PREFIX: &str =
            "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, ";
        const TOKEN_LOOKUP: &str =
            "; SELECT `id`, `resource_group_id` FROM `jobs` WHERE `submission_token` = X'";

        if creation == Creation::DeferredFirstAttempt {
            assert!(
                matches!(round_trips, [(CommandKind::StmtExecute, None)]),
                "{what}: the creation should take its one prepared insert, got {round_trips:?}"
            );
            return;
        }
        let is_open = |query: &Option<String>| {
            query.as_deref().is_some_and(|query| {
                query.starts_with("BEGIN; ")
                    && query.contains(TOKEN_LOOKUP) == (creation == Creation::Repeat)
            })
        };
        if is_batched {
            assert!(
                matches!(
                    round_trips,
                    [(CommandKind::Query, open), (CommandKind::Query, Some(close))]
                        if is_open(open)
                            && close.starts_with(JOB_INSERTION_PREFIX)
                            && close.ends_with("; COMMIT")
                ),
                "{what}: the creation should take its open and one text batch of its insert and \
                 its commit, got {round_trips:?}"
            );
            return;
        }
        assert!(
            matches!(
                round_trips,
                [
                    (CommandKind::Query, open),
                    (CommandKind::StmtExecute, None),
                    (CommandKind::Query, Some(commit)),
                ] if is_open(open) && commit == "COMMIT"
            ),
            "{what}: the creation should take its open, its job's prepared insert and its commit, \
             got {round_trips:?}"
        );
    }

    /// # Returns
    ///
    /// A tuple on success, containing the committed row of the root job `job_id` read through
    /// `pool`:
    ///
    /// * Its state.
    /// * Its resource group.
    /// * Its parent.
    /// * Its root.
    /// * Its depth.
    /// * Its legacy task graph column.
    /// * Its legacy inputs column.
    /// * Its merged payload.
    /// * Its submission token.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::fetch_one`]'s errors.
    async fn committed_root_job(
        pool: &sqlx::MySqlPool,
        job_id: JobId,
    ) -> anyhow::Result<CommittedRootJob> {
        const READ_JOB: &str = "SELECT `state`, `resource_group_id`, `parent_id`, `root_id`, \
                                `depth`, `compressed_serialized_task_graph`, \
                                `compressed_serialized_job_inputs`, `payload`, `submission_token` \
                                FROM `jobs` WHERE `id` = ?";

        let row = sqlx::query(READ_JOB).bind(job_id).fetch_one(pool).await?;
        Ok((
            row.get(0),
            row.get(1),
            row.get(2),
            row.get(3),
            row.get(4),
            row.get(5),
            row.get(6),
            row.get(7),
            row.get(8),
        ))
    }

    /// # Returns
    ///
    /// The jobs whose rows carry `token`, in ID order, read through `pool`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_all`]'s errors.
    async fn token_jobs(
        pool: &sqlx::MySqlPool,
        token: SubmissionToken,
    ) -> anyhow::Result<Vec<JobId>> {
        Ok(
            sqlx::query_scalar(
                "SELECT `id` FROM `jobs` WHERE `submission_token` = ? ORDER BY `id`",
            )
            .bind(token.as_bytes().as_slice())
            .fetch_all(pool)
            .await?,
        )
    }

    /// Waits until a transaction on a connection to `pool`'s database waits for a lock in an insert
    /// into the jobs table.
    ///
    /// # Panics
    ///
    /// Panics if the lock wait query fails, for example because `pool`'s user lacks the `PROCESS`
    /// privilege.
    async fn wait_for_blocked_job_insert(pool: &sqlx::MySqlPool) {
        const QUERY: &str = "SELECT COUNT(*) FROM `information_schema`.`INNODB_TRX` `t` JOIN \
                             `information_schema`.`PROCESSLIST` `p` ON `p`.`ID` = \
                             `t`.`trx_mysql_thread_id` WHERE `p`.`DB` = DATABASE() AND \
                             `t`.`trx_state` = 'LOCK WAIT' AND `p`.`INFO` LIKE 'INSERT INTO \
                             `jobs`%';";

        loop {
            let num_blocked_inserts: i64 = sqlx::query_scalar(QUERY)
                .fetch_one(pool)
                .await
                .expect("the lock wait query should succeed");
            if num_blocked_inserts > 0 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// # Returns
    ///
    /// A job ID that `storage` reserves for one job, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobIdRangeReservation::reserve_job_id_range`]'s errors.
    async fn reserve_job_id(storage: &MariaDbStorageConnector) -> anyhow::Result<JobId> {
        Ok(storage
            .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
            .await?
            .first())
    }

    /// # Returns
    ///
    /// The insertion of the root job `job_id` in `resource_group_id` with `token`, a first attempt
    /// if `first_attempt`, of a one-task job with 100 input bytes.
    fn insertion(
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        token: SubmissionToken,
        first_attempt: bool,
    ) -> RootJobInsertion {
        RootJobInsertion {
            job_id,
            resource_group_id,
            compressed_job_submission: incompressible_submission(100),
            submission_token: token,
            first_attempt,
        }
    }

    /// # Returns
    ///
    /// The kind and the SQL text, for a text query, of every round trip that `proxy` has seen from
    /// the command of sequence `start` on, in order, but the session setup of a new connection and
    /// a statement's prepare.
    fn callers_round_trips(proxy: &DbProxy, start: u64) -> Vec<(CommandKind, Option<String>)> {
        let mut commands: Vec<_> = proxy
            .connections()
            .into_iter()
            .flat_map(|connection| connection.commands)
            .filter(|command| {
                command.sequence >= start
                    && command.is_round_trip()
                    && command.kind != CommandKind::StmtPrepare
                    && !command
                        .query
                        .as_deref()
                        .is_some_and(|query| query.starts_with("SET SESSION wait_timeout"))
            })
            .collect();
        commands.sort_by_key(|command| command.sequence);
        commands
            .into_iter()
            .map(|command| (command.kind, command.query))
            .collect()
    }

    /// # Returns
    ///
    /// A submission of [`create_test_task_graph`]'s task graph whose only input is
    /// `num_input_bytes` pseudo-random bytes of a fixed seed, so that every call with the same
    /// `num_input_bytes` returns the same submission.
    fn incompressible_submission(num_input_bytes: usize) -> ValidatedCompressedJobSubmission {
        let mut input = vec![0_u8; num_input_bytes];
        StdRng::seed_from_u64(0).fill(input.as_mut_slice());
        let mut inputs = TaskGraphInputBuilder::new();
        inputs
            .append_task_input(&input)
            .expect("task input appending should succeed");
        create_validated_submission(create_test_task_graph(), inputs.build())
            .into_parts()
            .2
    }

    /// # Returns
    ///
    /// `bytes` as a hexadecimal literal.
    fn hex_literal(bytes: &[u8]) -> String {
        let mut literal = "X'".to_owned();
        for byte in bytes {
            write!(literal, "{byte:02X}").expect("writing into a `String` should succeed");
        }
        literal.push('\'');
        literal
    }
}
