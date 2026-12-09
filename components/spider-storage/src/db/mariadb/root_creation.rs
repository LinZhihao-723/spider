//! The creation transaction of a submitted root job: its fenced opening with the submission token's
//! lookup, and the inserts that finish it.

use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use sqlx::MySql;
use sqlx::Transaction;

use crate::db::DbError;
use crate::db::RootJobInsertion;
use crate::db::SubmissionLookup;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::mysql_error::MYSQL_ER_FK_CONSTRAINT;
use crate::db::mariadb::mysql_error::has_mysql_error_number;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::schema::JOB_SUBMISSION_TOKENS_TABLE_NAME;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::db::mariadb::schema::RESOURCE_GROUPS_TABLE_NAME;

/// The open creation transaction of a submitted root job, which holds this storage session's fence
/// and a shared lock on the job's resource group, and has found no job for its submission token.
pub struct OpenRootCreation {
    tx: Transaction<'static, MySql>,
    insertion: RootJobInsertion,
}

impl MariaDbStorageConnector {
    /// Begins the creation transaction of `insertion`, checks this connector's session fence in it,
    /// locks `insertion`'s resource group in share mode, and looks `insertion`'s submission token
    /// up. A transaction that finds the token rolls back.
    ///
    /// # Returns
    ///
    /// What the transaction finds for the submission token on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ResourceGroupNotFound`] if `insertion`'s resource group does not exist.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::begin`]'s errors.
    /// * [`Self::check_fence`]'s errors.
    /// * [`sqlx::query::QueryScalar::fetch_optional`]'s errors.
    /// * [`sqlx::query::QueryAs::fetch_optional`]'s errors.
    pub(super) async fn open_root_creation_transaction(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<OpenRootCreation>, DbError> {
        const LOCK_RESOURCE_GROUP_QUERY: &str = formatcp!(
            "SELECT `id` FROM `{table}` WHERE `id` = ? LOCK IN SHARE MODE;",
            table = RESOURCE_GROUPS_TABLE_NAME,
        );
        const SELECT_SUBMITTED_JOB_QUERY: &str = formatcp!(
            "SELECT `token`.`job_id`, `job`.`resource_group_id` FROM `{tokens_table}` AS `token` \
             JOIN `{jobs_table}` AS `job` ON `job`.`id` = `token`.`job_id` WHERE `token`.`token` \
             = ?;",
            tokens_table = JOB_SUBMISSION_TOKENS_TABLE_NAME,
            jobs_table = JOBS_TABLE_NAME,
        );

        let mut tx = self.pool.begin().await?;
        self.check_fence(&mut tx).await?;
        let resource_group_id = insertion.resource_group_id;
        sqlx::query_scalar::<_, ResourceGroupId>(LOCK_RESOURCE_GROUP_QUERY)
            .bind(resource_group_id)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or(DbError::ResourceGroupNotFound(resource_group_id))?;
        let submitted_job =
            sqlx::query_as::<_, (JobId, ResourceGroupId)>(SELECT_SUBMITTED_JOB_QUERY)
                .bind(insertion.submission_token.as_bytes().as_slice())
                .fetch_optional(&mut *tx)
                .await?;
        Ok(match submitted_job {
            Some((job_id, resource_group_id)) => SubmissionLookup::Submitted {
                job_id,
                resource_group_id,
            },
            None => SubmissionLookup::Unsubmitted(OpenRootCreation { tx, insertion }),
        })
    }

    /// Inserts the root job of `open` in [`JobState::Running`], then its submission token, and
    /// commits `open`'s transaction.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::execute`]'s errors, which [`classify_insert_failure`] maps into
    ///   [`DbError::CorruptedDbState`] if an insert finds a row of the same key (the root job's ID
    ///   or the submission token) or no row that a foreign key requires (the root job's resource
    ///   group), and into [`DbError::Sql`] otherwise.
    /// * [`sqlx::Transaction::commit`]'s errors.
    pub(super) async fn finish_open_root_creation(
        &self,
        open: OpenRootCreation,
    ) -> Result<(), DbError> {
        const INSERT_JOB_QUERY: &str = formatcp!(
            "INSERT INTO `{table}` (`id`, `resource_group_id`, `state`, \
             `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES (?, \
             ?, ?, ?, ?);",
            table = JOBS_TABLE_NAME,
        );
        const INSERT_TOKEN_QUERY: &str = formatcp!(
            "INSERT INTO `{table}` (`token`, `job_id`) VALUES (?, ?);",
            table = JOB_SUBMISSION_TOKENS_TABLE_NAME,
        );

        let OpenRootCreation { mut tx, insertion } = open;
        let RootJobInsertion {
            job_id,
            resource_group_id,
            compressed_job_submission,
            submission_token,
        } = insertion;
        sqlx::query(INSERT_JOB_QUERY)
            .bind(job_id)
            .bind(resource_group_id)
            .bind(JobState::Running)
            .bind(compressed_job_submission.compressed_serialized_task_graph())
            .bind(compressed_job_submission.compressed_serialized_job_inputs())
            .execute(&mut *tx)
            .await
            .map_err(|e| classify_insert_failure(e, "the submitted job's row"))?;
        sqlx::query(INSERT_TOKEN_QUERY)
            .bind(submission_token.as_bytes().as_slice())
            .bind(job_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| classify_insert_failure(e, "the submitted job's submission token"))?;
        tx.commit().await?;
        Ok(())
    }
}

/// Classifies `error`, the failure of an insert of `what` in a creation transaction, whose keys the
/// creation checked or allocated and whose resource group it holds locked.
///
/// # Returns
///
/// * [`DbError::CorruptedDbState`] if the insert found a row of the same key or no row that a
///   foreign key requires.
/// * [`DbError::Sql`] wrapping `error` otherwise.
fn classify_insert_failure(error: sqlx::Error, what: &str) -> DbError {
    if is_duplicate_entry(&error) || has_mysql_error_number(&error, &[MYSQL_ER_FK_CONSTRAINT]) {
        return DbError::CorruptedDbState(format!("inserting {what} broke a key: {error}"));
    }
    DbError::Sql(error)
}
