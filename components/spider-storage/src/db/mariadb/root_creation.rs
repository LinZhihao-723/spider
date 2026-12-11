//! The creation transaction of a submitted root job: its fenced opening with the submission token's
//! lookup, or its deferred opening, and the inserts that finish it, which ride on its commit in text
//! payload transport when their SQL text fits the close budget.

use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;

use crate::config::PayloadTransport;
use crate::db::DbError;
use crate::db::RootJobInsertion;
use crate::db::SubmissionLookup;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementLength;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::rendered_len;
use crate::db::mariadb::manual_transaction::COMMIT_STATEMENT;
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

/// What a creation transaction's row of the submitted job is called in the errors of its insert.
const JOB_ROW: &str = "the submitted job's row";

/// The commands that finish a creation transaction, whose last command commits it.
enum CreationClose {
    /// One batch that inserts the submitted job as a text statement and then its submission token,
    /// and on which the commit rides.
    Batched(Batch),

    /// The prepared insert of the submitted job, and then the batch that inserts its submission
    /// token, on which the commit rides.
    PreparedJobInsertion(Batch),
}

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

    /// Inserts the root job of `open` in [`JobState::Running`] and then its submission token, and
    /// commits `open`'s transaction. With [`PayloadTransport::Text`], this takes one round trip if
    /// the SQL text of the inserts and the commit fits the close budget of this connector's
    /// statement payload limit (see [`creation_close_budget`] and [`plan_creation_close`]).
    /// Otherwise, and always with [`PayloadTransport::Binary`], the job's insert is a prepared
    /// statement before the round trip that inserts the token and commits. The token of a first
    /// attempt is inserted only if no row of it exists; if one does, the job is committed without a
    /// token row and a warning is logged.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::commit`]'s errors.
    /// * [`read_batched_creation_close`]'s errors.
    /// * [`read_token_insertion`]'s errors.
    /// * [`ManualTransaction::execute_prepared`]'s errors, which [`classify_insert_failure`] maps.
    pub(super) async fn finish_open_root_creation(
        &self,
        open: OpenRootCreation,
    ) -> Result<(), DbError> {
        const INSERT_JOB_QUERY: &str = formatcp!("{INSERT_JOB_QUERY_PREFIX}?, ?, ?, ?, ?);");

        let OpenRootCreation {
            mut transaction,
            insertion,
        } = open;
        let job_id = insertion.job_id;
        let first_attempt = insertion.first_attempt;
        let close = match self.payload_transport {
            PayloadTransport::Binary => CreationClose::PreparedJobInsertion(Batch::new(
                token_insertion_statements(insertion.submission_token, job_id, first_attempt),
            )),
            PayloadTransport::Text => plan_creation_close(
                &insertion,
                creation_close_budget(self.max_statement_payload),
            ),
        };
        let token_insertion = match close {
            CreationClose::Batched(close) => {
                transaction
                    .commit(Some(&close), |results| {
                        read_batched_creation_close(results, job_id, first_attempt)
                    })
                    .await?
            }
            CreationClose::PreparedJobInsertion(close) => {
                let submission = &insertion.compressed_job_submission;
                transaction
                    .execute_prepared(
                        StatementKind::InsertJob,
                        sqlx::query(INSERT_JOB_QUERY)
                            .bind(job_id)
                            .bind(insertion.resource_group_id)
                            .bind(JobState::Running)
                            .bind(submission.compressed_serialized_task_graph())
                            .bind(submission.compressed_serialized_job_inputs()),
                    )
                    .await
                    .map_err(|e| classify_insert_failure(e.into(), JOB_ROW))?;
                transaction
                    .commit(Some(&close), |results| {
                        read_token_insertion(results, job_id, first_attempt)
                    })
                    .await?
            }
        };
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
/// text statement and the statements of [`token_insertion_statements`] if their SQL text, with the
/// commit that rides on it, fits `budget`; otherwise the job's prepared insert and a batch of the
/// token's statements.
///
/// # Returns
///
/// The planned commands, with their batch rendered.
fn plan_creation_close(insertion: &RootJobInsertion, budget: usize) -> CreationClose {
    let token_statements = token_insertion_statements(
        insertion.submission_token,
        insertion.job_id,
        insertion.first_attempt,
    );
    let job_insertion_len = write_root_job_insertion_text::<StatementLength>(
        insertion.job_id,
        insertion.resource_group_id,
        &insertion.compressed_job_submission,
    )
    .get();
    let command_len = rendered_len(
        [
            job_insertion_len,
            rendered_len(token_statements.iter().map(Statement::len)),
            COMMIT_STATEMENT.len(),
        ]
        .into_iter(),
    );
    if command_len > budget {
        return CreationClose::PreparedJobInsertion(Batch::new(token_statements));
    }
    let close = Batch::new(
        std::iter::once(write_root_job_insertion_text::<Statement>(
            insertion.job_id,
            insertion.resource_group_id,
            &insertion.compressed_job_submission,
        ))
        .chain(token_statements)
        .collect(),
    );
    debug_assert!(
        rendered_len([close.len(), COMMIT_STATEMENT.len()].into_iter()) == command_len,
        "a creation's close batch should have its planned length"
    );
    CreationClose::Batched(close)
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
fn token_insertion_statements(
    submission_token: SubmissionToken,
    job_id: JobId,
    first_attempt: bool,
) -> Vec<Statement> {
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
        return vec![insert];
    }
    vec![
        insert.sql(" ON DUPLICATE KEY UPDATE `token` = `token`"),
        Statement::new(StatementKind::ReadToken, SELECT_TOKEN_JOB_QUERY_PREFIX)
            .hex(submission_token.as_bytes()),
    ]
}

/// Reads `results`, the results of [`CreationClose::Batched`]'s batch for `job_id`: the submitted
/// job's insert, and then the statements of [`token_insertion_statements`].
///
/// # Returns
///
/// What the token's insert found on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`read_token_insertion`]'s errors.
/// * [`BatchResults::next`]'s errors, which [`classify_insert_failure`] maps for the job's insert.
fn read_batched_creation_close(
    results: &mut BatchResults,
    job_id: JobId,
    first_attempt: bool,
) -> Result<TokenInsertion, DbError> {
    results
        .next()
        .map_err(|e| classify_insert_failure(e.into(), JOB_ROW))?;
    read_token_insertion(results, job_id, first_attempt)
}

/// Reads `results`, the results of the statements of [`token_insertion_statements`] for `job_id`.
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

    use super::CreationClose;
    use super::TokenInsertion;
    use super::plan_creation_close;
    use super::read_batched_creation_close;
    use super::read_token_insertion;
    use super::token_insertion_statements;
    use super::write_root_job_insertion_text;
    use crate::PayloadTransport;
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
    use crate::db_proxy_test_infra::CommandKind;
    use crate::db_proxy_test_infra::DbProxy;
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

    /// A committed root job's row and the job of its submission token's row, as
    /// [`committed_root_job`] reads them.
    type CommittedRootJob = (
        JobState,
        ResourceGroupId,
        Option<JobId>,
        Option<JobId>,
        u16,
        Vec<u8>,
        Vec<u8>,
        JobId,
    );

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
            statement_texts(&token_insertion_statements(token, JOB_ID, false)),
            std::slice::from_ref(&insert)
        );
        assert_eq!(
            statement_texts(&token_insertion_statements(token, JOB_ID, true)),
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

    #[test]
    fn a_creation_closes_in_one_batch_exactly_when_its_inserts_and_its_commit_fit_the_budget()
    -> anyhow::Result<()> {
        let token = SubmissionToken::generate();
        for (num_input_bytes, first_attempt) in
            [(1, false), (1, true), (20_000, false), (20_000, true)]
        {
            let what = format!("{num_input_bytes} input bytes, first attempt {first_attempt}");
            let insertion = RootJobInsertion {
                job_id: JOB_ID,
                resource_group_id: ResourceGroupId::from(u64::MAX),
                compressed_job_submission: incompressible_submission(num_input_bytes),
                submission_token: token,
                first_attempt,
            };
            let token_texts =
                statement_texts(&token_insertion_statements(token, JOB_ID, first_attempt));
            let batched_texts: Vec<String> = std::iter::once(
                write_root_job_insertion_text::<Statement>(
                    insertion.job_id,
                    insertion.resource_group_id,
                    &insertion.compressed_job_submission,
                )
                .as_str()
                .to_owned(),
            )
            .chain(token_texts.iter().cloned())
            .collect();
            let command_len = format!("{}; COMMIT", batched_texts.join("; ")).len();

            let CreationClose::Batched(close) = plan_creation_close(&insertion, command_len) else {
                anyhow::bail!("{what}: a close of exactly the budget should be one batch");
            };
            assert_eq!(statement_texts(close.statements()), batched_texts, "{what}");
            let CreationClose::PreparedJobInsertion(close) =
                plan_creation_close(&insertion, command_len - 1)
            else {
                anyhow::bail!(
                    "{what}: a close 1 byte over the budget should prepare the job's insert"
                );
            };
            assert_eq!(statement_texts(close.statements()), token_texts, "{what}");
        }
        Ok(())
    }

    #[test]
    fn a_batched_close_reads_the_jobs_insert_before_the_tokens_statements() {
        let result = read_batched(
            vec![
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 0),
            ],
            None,
            false,
        );
        assert!(
            matches!(result, Ok(TokenInsertion::Inserted)),
            "a repeat's batched close gave {:?}",
            result.map(|_| ())
        );
        let result = read_batched(
            vec![
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 1),
                StatementResult::new(Vec::new(), 0),
                StatementResult::new(Vec::new(), 0),
            ],
            None,
            true,
        );
        assert!(
            matches!(result, Err(DbError::CorruptedDbState(_))),
            "a first attempt's batched close without a token row gave {:?}",
            result.map(|_| ())
        );
        for (num_results, first_attempt) in [(0, false), (1, false), (0, true), (2, true)] {
            let result = read_batched(
                (0..num_results)
                    .map(|_| StatementResult::new(Vec::new(), 1))
                    .collect(),
                Some(sqlx::Error::PoolTimedOut),
                first_attempt,
            );
            assert!(
                matches!(result, Err(DbError::Sql(sqlx::Error::PoolTimedOut))),
                "first attempt {first_attempt}: a failure after {num_results} results gave {:?}",
                result.map(|_| ())
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_creation_batches_its_job_with_its_commit_only_within_its_text_close_budget()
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
            (text, default_limit, 5_000, true),
            (text, default_limit, 40_000, true),
            (text, default_limit, over_default_close_budget, false),
            (text, SMALL_STATEMENT_PAYLOAD, 5_000, true),
            (text, SMALL_STATEMENT_PAYLOAD, 10_000, false),
            (binary, default_limit, 5_000, false),
            (binary, default_limit, 40_000, false),
        ] {
            for first_attempt in [false, true] {
                let what = format!(
                    "{payload_transport}, statement payload limit {max_statement_payload}, \
                     {num_input_bytes} input bytes, first attempt {first_attempt}"
                );
                let limited = MariaDbStorageConnector {
                    max_statement_payload,
                    payload_transport,
                    ..storage.clone()
                };
                let job_id = limited
                    .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
                    .await?
                    .first();
                let token = SubmissionToken::generate();
                let submission = incompressible_submission(num_input_bytes);
                let insertion = RootJobInsertion {
                    job_id,
                    resource_group_id,
                    compressed_job_submission: incompressible_submission(num_input_bytes),
                    submission_token: token,
                    first_attempt,
                };
                let round_trips = create_root_job(&limited, &proxy, insertion).await?;
                assert_creation_round_trips(&round_trips, is_batched, &what);
                assert_eq!(
                    committed_root_job(&raw_pool, job_id, token).await?,
                    (
                        JobState::Running,
                        resource_group_id,
                        None,
                        None,
                        0,
                        submission.compressed_serialized_task_graph().to_vec(),
                        submission.compressed_serialized_job_inputs().to_vec(),
                        job_id,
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

    /// Asserts that `round_trips`, the round trips of a creation described by `what`, are its open
    /// and one text batch of its inserts and its commit if `is_batched`, or else its open, its
    /// job's prepared insert and a text batch of its token's insert and its commit.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    fn assert_creation_round_trips(
        round_trips: &[(CommandKind, Option<String>)],
        is_batched: bool,
        what: &str,
    ) {
        const JOB_INSERTION_PREFIX: &str =
            "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, ";
        const TOKEN_INSERTION_PREFIX: &str = "INSERT INTO `job_submission_tokens`";

        let is_open = |query: &Option<String>| {
            query
                .as_deref()
                .is_some_and(|query| query.starts_with("BEGIN; "))
        };
        let closes_with = |query: &Option<String>, prefix: &str| {
            query.as_deref().is_some_and(|query| {
                query.starts_with(prefix)
                    && query.contains(TOKEN_INSERTION_PREFIX)
                    && query.ends_with("; COMMIT")
            })
        };
        if is_batched {
            assert!(
                matches!(
                    round_trips,
                    [(CommandKind::Query, open), (CommandKind::Query, close)]
                        if is_open(open) && closes_with(close, JOB_INSERTION_PREFIX)
                ),
                "{what}: the creation should take its open and one text batch of its inserts and \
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
                    (CommandKind::Query, close),
                ] if is_open(open) && closes_with(close, TOKEN_INSERTION_PREFIX)
            ),
            "{what}: the creation should take its open, its job's prepared insert and a text \
             batch of its token's insert and its commit, got {round_trips:?}"
        );
    }

    /// Opens the creation of `insertion` with `storage`, which reaches its database through
    /// `proxy`, unless the creation is a deferred first attempt, and finishes it.
    ///
    /// # Returns
    ///
    /// The round trips of the creation, as [`callers_round_trips`] lists them, on success.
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
    /// * [`InternalJobOrchestration::ensure_root_creation_open`]'s errors.
    /// * [`InternalJobOrchestration::finish_root_creation`]'s errors.
    async fn create_root_job(
        storage: &MariaDbStorageConnector,
        proxy: &DbProxy,
        insertion: RootJobInsertion,
    ) -> anyhow::Result<Vec<(CommandKind, Option<String>)>> {
        let start = proxy.next_command_sequence();
        let pending = if insertion.first_attempt {
            storage.defer_root_creation(insertion)
        } else {
            let SubmissionLookup::Unsubmitted(pending) =
                storage.open_root_creation(insertion).await?
            else {
                anyhow::bail!("a new token should find no job");
            };
            pending
        };
        let open = storage.ensure_root_creation_open(pending).await?;
        storage.finish_root_creation(open).await?;
        Ok(callers_round_trips(proxy, start))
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
    /// * Its task graph.
    /// * Its inputs.
    /// * The job of `token`'s row.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::fetch_one`]'s errors.
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    async fn committed_root_job(
        pool: &sqlx::MySqlPool,
        job_id: JobId,
        token: SubmissionToken,
    ) -> anyhow::Result<CommittedRootJob> {
        const READ_JOB: &str = "SELECT `state`, `resource_group_id`, `parent_id`, `root_id`, \
                                `depth`, `compressed_serialized_task_graph`, \
                                `compressed_serialized_job_inputs` FROM `jobs` WHERE `id` = ?";
        const READ_TOKEN_JOB: &str =
            "SELECT `job_id` FROM `job_submission_tokens` WHERE `token` = ?";

        let row = sqlx::query(READ_JOB).bind(job_id).fetch_one(pool).await?;
        let token_job_id: JobId = sqlx::query_scalar(READ_TOKEN_JOB)
            .bind(token.as_bytes().as_slice())
            .fetch_one(pool)
            .await?;
        Ok((
            row.get(0),
            row.get(1),
            row.get(2),
            row.get(3),
            row.get(4),
            row.get(5),
            row.get(6),
            token_job_id,
        ))
    }

    /// Reads `results`, the results of a batched close of a first attempt if `first_attempt` and of
    /// a repeat otherwise, and its commit, and then `failure`, as the guard's commit reads them.
    ///
    /// # Returns
    ///
    /// What [`read_batched_creation_close`] returns.
    fn read_batched(
        results: Vec<StatementResult>,
        failure: Option<sqlx::Error>,
        first_attempt: bool,
    ) -> Result<TokenInsertion, DbError> {
        let num_statements = if first_attempt { 3 } else { 2 };
        StreamOutcome::new(results, failure).read(0, num_statements, 1, |results| {
            read_batched_creation_close(results, JOB_ID, first_attempt)
        })
    }

    /// # Returns
    ///
    /// The kind and the SQL text, for a text query, of every round trip that `proxy` has seen from
    /// the command of sequence `start` on, in order, but the session setup of a new connection.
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
    /// The text of each of `statements`, in order.
    fn statement_texts(statements: &[Statement]) -> Vec<String> {
        statements
            .iter()
            .map(|statement| statement.as_str().to_owned())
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
