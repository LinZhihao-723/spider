//! The creation transaction of a submitted root job: its fenced opening with the submission token's
//! lookup, or its deferred opening, and the inserts that finish it.

use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;

use crate::db::DbError;
use crate::db::RootJobInsertion;
use crate::db::SubmissionLookup;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::manual_transaction::ManualTransaction;
use crate::db::mariadb::mysql_error::MYSQL_ER_FK_CONSTRAINT;
use crate::db::mariadb::mysql_error::has_mysql_error_number;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::schema::JOB_SUBMISSION_TOKENS_TABLE_NAME;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::job_submission::ValidatedCompressedJobSubmission;

/// A submitted root job's creation that the service hands to the root's committer.
pub enum PendingRootCreation {
    /// The creation transaction is open and has found no job for the submission token.
    Open(OpenRootCreation),

    /// The creation transaction of a first attempt, which opens once the root's committer runs the
    /// creation round.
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
     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES ("
);

/// What the insert of a first attempt's submission token found.
enum TokenInsertion {
    /// The token's row is the created job's.
    Inserted,

    /// A row of the token names another job, so the created job has no token row.
    Duplicate { token_job_id: JobId },
}

impl MariaDbStorageConnector {
    /// Begins the creation transaction of `insertion` and checks this connector's session fence in
    /// it, in one round trip; unless `insertion` is a first attempt, looks `insertion`'s submission
    /// token up in the same round trip. A transaction that finds the token rolls back in the
    /// background.
    ///
    /// # Returns
    ///
    /// What the transaction finds for the submission token on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::begin`]'s errors.
    /// * [`BatchResults::next`]'s errors.
    /// * [`Self::check_fence_read`]'s errors.
    /// * [`crate::db::mariadb::batch::StatementResult::into_optional`]'s errors.
    pub(super) async fn open_root_creation_transaction(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<PendingRootCreation>, DbError> {
        const SELECT_SUBMITTED_JOB_QUERY_PREFIX: &str = formatcp!(
            "SELECT `token`.`job_id`, `job`.`resource_group_id` FROM `{tokens_table}` AS `token` \
             JOIN `{jobs_table}` AS `job` ON `job`.`id` = `token`.`job_id` WHERE `token`.`token` \
             = ",
            tokens_table = JOB_SUBMISSION_TOKENS_TABLE_NAME,
            jobs_table = JOBS_TABLE_NAME,
        );

        let mut statements = vec![self.fence_read_statement()];
        if !insertion.first_attempt {
            statements.push(
                Statement::new(
                    StatementKind::ReadSubmittedJob,
                    SELECT_SUBMITTED_JOB_QUERY_PREFIX,
                )
                .hex(insertion.submission_token.as_bytes()),
            );
        }
        let (transaction, submitted_job) =
            ManualTransaction::begin(&self.pool, &Batch::new(statements), |results| {
                self.check_fence_read(results.next()?)?;
                if insertion.first_attempt {
                    return Ok::<_, DbError>(None);
                }
                Ok(results
                    .next()?
                    .into_optional::<(JobId, ResourceGroupId)>()?)
            })
            .await?;
        let Some((job_id, resource_group_id)) = submitted_job else {
            return Ok(SubmissionLookup::Unsubmitted(PendingRootCreation::Open(
                OpenRootCreation {
                    transaction,
                    insertion,
                },
            )));
        };
        transaction.roll_back_in_background();
        Ok(SubmissionLookup::Submitted {
            job_id,
            resource_group_id,
        })
    }

    /// Opens `pending`'s creation transaction if its opening is deferred: begins it and checks this
    /// connector's session fence in it, in one round trip.
    ///
    /// # Returns
    ///
    /// The open creation transaction on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::begin_fenced_transaction`]'s errors.
    pub(super) async fn open_pending_root_creation(
        &self,
        pending: PendingRootCreation,
    ) -> Result<OpenRootCreation, DbError> {
        let insertion = match pending {
            PendingRootCreation::Open(open) => return Ok(open),
            PendingRootCreation::Deferred(insertion) => insertion,
        };
        let transaction = self.begin_fenced_transaction().await?;
        Ok(OpenRootCreation {
            transaction,
            insertion,
        })
    }

    /// Inserts the root job of `open` in [`JobState::Running`], then, in the round trip that
    /// commits `open`'s transaction, its submission token. The token of a first attempt is inserted
    /// only if no row of it exists; if one does, the job is committed without a token row and a
    /// warning is logged.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::execute_prepared`]'s errors, which [`classify_insert_failure`] maps.
    /// * [`ManualTransaction::commit`]'s errors.
    /// * [`read_token_insertion`]'s errors.
    pub(super) async fn finish_open_root_creation(
        &self,
        open: OpenRootCreation,
    ) -> Result<(), DbError> {
        const INSERT_JOB_QUERY: &str = formatcp!("{INSERT_JOB_QUERY_PREFIX}?, ?, ?, ?, ?);");

        let OpenRootCreation {
            mut transaction,
            insertion,
        } = open;
        let RootJobInsertion {
            job_id,
            resource_group_id,
            compressed_job_submission,
            submission_token,
            first_attempt,
        } = insertion;
        transaction
            .execute_prepared(
                StatementKind::InsertJob,
                sqlx::query(INSERT_JOB_QUERY)
                    .bind(job_id)
                    .bind(resource_group_id)
                    .bind(JobState::Running)
                    .bind(compressed_job_submission.compressed_serialized_task_graph())
                    .bind(compressed_job_submission.compressed_serialized_job_inputs()),
            )
            .await
            .map_err(|e| classify_insert_failure(e.into(), "the submitted job's row"))?;
        let close = token_insertion_batch(submission_token, job_id, first_attempt);
        let token_insertion = transaction
            .commit(Some(&close), |results| {
                read_token_insertion(results, job_id, first_attempt)
            })
            .await?;
        if let TokenInsertion::Duplicate { token_job_id } = token_insertion {
            tracing::warn!(
                job_id = ? job_id,
                token_job_id = ? token_job_id,
                "The submission token of a first attempt names another job; the job is created \
                 without a token row."
            );
        }
        Ok(())
    }
}

/// Writes the insert of the submitted root job `job_id` of `compressed_job_submission` in
/// `resource_group_id` for a text batch: the prepared insert of
/// [`MariaDbStorageConnector::finish_open_root_creation`] with its IDs and state as literals and
/// its payloads as hexadecimal literals.
///
/// # Type Parameters
///
/// * `TextType` - What the statement is written as: its text or only its length.
///
/// # Returns
///
/// The written statement.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the write plan of payload statements in text batches is not wired in yet"
    )
)]
fn write_root_job_insertion_text<TextType: StatementText>(
    job_id: JobId,
    resource_group_id: ResourceGroupId,
    compressed_job_submission: &ValidatedCompressedJobSubmission,
) -> TextType {
    TextType::new(StatementKind::InsertJob, INSERT_JOB_QUERY_PREFIX)
        .id(job_id)
        .sql(", ")
        .id(resource_group_id)
        .sql(", ")
        .job_state(JobState::Running)
        .sql(", ")
        .hex(compressed_job_submission.compressed_serialized_task_graph())
        .sql(", ")
        .hex(compressed_job_submission.compressed_serialized_job_inputs())
        .sql(")")
}

/// # Returns
///
/// The statements that insert `submission_token` for `job_id` before the creation transaction's
/// commit: an insert of its row and, for a first attempt, whose insert is a no-op on an existing
/// row of the token, a read of the token's row.
fn token_insertion_batch(
    submission_token: SubmissionToken,
    job_id: JobId,
    first_attempt: bool,
) -> Batch {
    const INSERT_TOKEN_QUERY_PREFIX: &str =
        formatcp!("INSERT INTO `{JOB_SUBMISSION_TOKENS_TABLE_NAME}` (`token`, `job_id`) VALUES (");
    const SELECT_TOKEN_JOB_QUERY_PREFIX: &str =
        formatcp!("SELECT `job_id` FROM `{JOB_SUBMISSION_TOKENS_TABLE_NAME}` WHERE `token` = ");

    let insert = Statement::new(StatementKind::InsertToken, INSERT_TOKEN_QUERY_PREFIX)
        .hex(submission_token.as_bytes())
        .sql(", ")
        .id(job_id)
        .sql(")");
    if !first_attempt {
        return Batch::new(vec![insert]);
    }
    Batch::new(vec![
        insert.sql(" ON DUPLICATE KEY UPDATE `token` = `token`"),
        Statement::new(StatementKind::ReadToken, SELECT_TOKEN_JOB_QUERY_PREFIX)
            .hex(submission_token.as_bytes()),
    ])
}

/// Reads `results`, the results of [`token_insertion_batch`] for `job_id`.
///
/// # Returns
///
/// What the token's insert found on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if a first attempt's token has no row visible after its insert.
///
/// ## Forwarded from calls
///
/// * [`BatchResults::next`]'s errors, which [`classify_insert_failure`] maps for the token's
///   insert.
/// * [`crate::db::mariadb::batch::StatementResult::into_optional_scalar`]'s errors.
fn read_token_insertion(
    results: &mut BatchResults,
    job_id: JobId,
    first_attempt: bool,
) -> Result<TokenInsertion, DbError> {
    results
        .next()
        .map_err(|e| classify_insert_failure(e.into(), "the submitted job's submission token"))?;
    if !first_attempt {
        return Ok(TokenInsertion::Inserted);
    }
    match results.next()?.into_optional_scalar::<JobId>()? {
        None => Err(DbError::CorruptedDbState(format!(
            "the submission token of job `{job_id}` has no row after its insert"
        ))),
        Some(token_job_id) if token_job_id == job_id => Ok(TokenInsertion::Inserted),
        Some(token_job_id) => Ok(TokenInsertion::Duplicate { token_job_id }),
    }
}

/// Classifies `error`, the failure of an insert of `what` in a creation transaction, whose keys the
/// creation checked or allocated and whose resource group the service found before.
///
/// # Returns
///
/// * [`DbError::CorruptedDbState`] if the insert found a row of the same key or no row that a
///   foreign key requires.
/// * `error` unchanged otherwise.
fn classify_insert_failure(error: DbError, what: &str) -> DbError {
    match error {
        DbError::Sql(error)
            if is_duplicate_entry(&error)
                || has_mysql_error_number(&error, &[MYSQL_ER_FK_CONSTRAINT]) =>
        {
            DbError::CorruptedDbState(format!("inserting {what} broke a key: {error}"))
        }
        error => error,
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;
    use std::num::NonZeroU64;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use spider_core::job::JobState;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SubmissionToken;
    use spider_core::types::io::TaskGraphInputBuilder;
    use sqlx::Row;

    use super::TokenInsertion;
    use super::read_token_insertion;
    use super::token_insertion_batch;
    use super::write_root_job_insertion_text;
    use crate::db::DbError;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobIdRangeReservation;
    use crate::db::MariaDbStorageConnector;
    use crate::db::RootJobInsertion;
    use crate::db::SubmissionLookup;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::batch::StatementLength;
    use crate::db::mariadb::batch::StatementResult;
    use crate::db::mariadb::batch::StreamOutcome;
    use crate::job_submission::ValidatedCompressedJobSubmission;
    use crate::job_submission::create_validated_submission;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::state::test_utils::create_test_incompressible_prepared_child;
    use crate::state::test_utils::create_test_prepared_child;
    use crate::state::test_utils::create_test_task_graph;

    const JOB_ID: JobId = JobId::from(7);

    #[test]
    fn only_a_first_attempts_token_insert_ignores_an_existing_row_and_reads_the_row_back() {
        let token = SubmissionToken::from_bytes(std::array::from_fn(|index| {
            u8::try_from(index).expect("a token's byte index should fit in a byte")
        }));
        let token_literal = "X'000102030405060708090A0B0C0D0E0F'";
        let insert = format!(
            "INSERT INTO `job_submission_tokens` (`token`, `job_id`) VALUES ({token_literal}, 7)"
        );

        assert_eq!(
            statement_texts(token_insertion_batch(token, JOB_ID, false).statements()),
            std::slice::from_ref(&insert)
        );
        assert_eq!(
            statement_texts(token_insertion_batch(token, JOB_ID, true).statements()),
            [
                format!("{insert} ON DUPLICATE KEY UPDATE `token` = `token`"),
                format!(
                    "SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = {token_literal}"
                ),
            ]
        );
    }

    #[tokio::test]
    async fn a_root_jobs_text_insert_holds_its_ids_state_and_hex_payloads_and_knows_its_length() {
        for (submission, job_id, resource_group_id) in [
            (create_test_prepared_child(0).await, 1, u64::MAX),
            (
                create_test_incompressible_prepared_child(20_000).await,
                u64::MAX,
                9,
            ),
        ] {
            let submission = submission.submission();
            let text = write_root_job_insertion_text::<Statement>(
                JobId::from(job_id),
                ResourceGroupId::from(resource_group_id),
                submission,
            );

            assert_eq!(
                text.as_str(),
                format!(
                    "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
                     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) \
                     VALUES ({job_id}, {resource_group_id}, 'Running', {}, {})",
                    hex_literal(submission.compressed_serialized_task_graph()),
                    hex_literal(submission.compressed_serialized_job_inputs()),
                )
            );
            assert_eq!(text.kind(), StatementKind::InsertJob);
            assert_eq!(
                write_root_job_insertion_text::<StatementLength>(
                    JobId::from(job_id),
                    ResourceGroupId::from(resource_group_id),
                    submission,
                )
                .get(),
                text.len()
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_root_jobs_text_insert_writes_the_same_row_as_its_prepared_insert()
    -> anyhow::Result<()> {
        const READ_JOB: &str = "SELECT `state`, `resource_group_id`, `parent_id`, `root_id`, \
                                `depth`, `compressed_serialized_task_graph`, \
                                `compressed_serialized_job_inputs` FROM `jobs` WHERE `id` = ?";

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let submission = incompressible_submission();
        let first = storage
            .reserve_job_id_range(
                NonZeroU64::new(2).expect("2 is not zero"),
                TEST_LOCK_WAIT_TIMEOUT,
            )
            .await?
            .first()
            .get();
        let job_ids = [first, first + 1].map(JobId::from);

        let SubmissionLookup::Unsubmitted(pending) = storage
            .open_root_creation(RootJobInsertion {
                job_id: job_ids[0],
                resource_group_id,
                compressed_job_submission: incompressible_submission(),
                submission_token: SubmissionToken::generate(),
                first_attempt: false,
            })
            .await?
        else {
            anyhow::bail!("a new token should find no job");
        };
        let open = storage.ensure_root_creation_open(pending).await?;
        storage.finish_root_creation(open).await?;
        let text =
            write_root_job_insertion_text::<Statement>(job_ids[1], resource_group_id, &submission);
        sqlx::raw_sql(text.as_str()).execute(&raw_pool).await?;

        let mut rows = Vec::new();
        for job_id in job_ids {
            let row = sqlx::query(READ_JOB)
                .bind(job_id)
                .fetch_one(&raw_pool)
                .await?;
            rows.push((
                row.get::<JobState, _>(0),
                row.get::<ResourceGroupId, _>(1),
                row.get::<Option<JobId>, _>(2),
                row.get::<Option<JobId>, _>(3),
                row.get::<u16, _>(4),
                row.get::<Vec<u8>, _>(5),
                row.get::<Vec<u8>, _>(6),
            ));
        }
        assert_eq!(rows[0], rows[1]);
        assert_eq!(
            rows[1],
            (
                JobState::Running,
                resource_group_id,
                None,
                None,
                0,
                submission.compressed_serialized_task_graph().to_vec(),
                submission.compressed_serialized_job_inputs().to_vec(),
            )
        );
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[test]
    fn a_first_attempts_token_without_a_row_after_its_insert_is_corruption_not_a_duplicate() {
        let result = read_close(
            vec![
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 0),
                StatementResult::new(Vec::new(), 0),
            ],
            None,
            true,
        );
        assert!(
            matches!(result, Err(DbError::CorruptedDbState(_))),
            "a token without a row after its insert gave {:?}",
            result.map(|_| ())
        );
    }

    #[test]
    fn a_failed_token_insert_keeps_its_error_and_a_repeats_insert_is_read_alone() {
        for first_attempt in [false, true] {
            let result = read_close(Vec::new(), Some(sqlx::Error::PoolTimedOut), first_attempt);
            assert!(
                matches!(result, Err(DbError::Sql(sqlx::Error::PoolTimedOut))),
                "first attempt {first_attempt}: a failed token insert gave {:?}",
                result.map(|_| ())
            );
        }
        let result = read_close(
            vec![
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 0),
            ],
            None,
            false,
        );
        assert!(matches!(result, Ok(TokenInsertion::Inserted)));
    }

    /// Reads `results`, the results of the token's insert batch of a first attempt if
    /// `first_attempt` and its commit, and then `failure`, as the guard's commit reads them.
    ///
    /// # Returns
    ///
    /// What [`read_token_insertion`] returns.
    fn read_close(
        results: Vec<StatementResult>,
        failure: Option<sqlx::Error>,
        first_attempt: bool,
    ) -> Result<TokenInsertion, DbError> {
        let num_statements = if first_attempt { 2 } else { 1 };
        StreamOutcome::new(results, failure).read(0, num_statements, 1, |results| {
            read_token_insertion(results, JOB_ID, first_attempt)
        })
    }

    /// # Returns
    ///
    /// The text of each of `statements`, in order.
    fn statement_texts(statements: &[Statement]) -> Vec<String> {
        statements
            .iter()
            .map(|statement| statement.as_str().to_owned())
            .collect()
    }

    /// # Returns
    ///
    /// A submission of [`create_test_task_graph`]'s task graph whose only input is 5,000
    /// pseudo-random bytes of a fixed seed, so that every call returns the same submission.
    fn incompressible_submission() -> ValidatedCompressedJobSubmission {
        let mut input = vec![0_u8; 5_000];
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
