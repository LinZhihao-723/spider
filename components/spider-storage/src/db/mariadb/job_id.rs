//! The job ID counter: its startup raise and its fenced range reservations.

use std::num::NonZeroU64;
use std::time::Duration;

use async_trait::async_trait;
use const_format::formatcp;
use spider_core::types::id::JobId;
use sqlx::MySqlPool;

use crate::db::DbError;
use crate::db::JobIdRange;
use crate::db::JobIdRangeReservation;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::schema::JOB_ID_ALLOCATOR_TABLE_NAME;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;

/// Creates the job ID counter if it does not exist, then raises it above every job ID handed out
/// before, including the IDs that the `jobs` table's `AUTO_INCREMENT` counter has handed out to
/// rows that no longer exist.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::Query::execute`]'s errors.
/// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
pub(super) async fn raise_job_id_counter(pool: &MySqlPool) -> Result<(), DbError> {
    const INSERT_COUNTER_QUERY: &str = formatcp!(
        "INSERT IGNORE INTO `{table}` (`id`, `next_id`) VALUES ({JOB_ID_COUNTER_ROW_ID}, 1);",
        table = JOB_ID_ALLOCATOR_TABLE_NAME,
    );
    const SELECT_MAX_ID_FLOOR_QUERY: &str = formatcp!(
        "SELECT CAST(COALESCE(MAX(`id`), 0) + 1 AS UNSIGNED) FROM `{table}`;",
        table = JOBS_TABLE_NAME,
    );
    const SELECT_AUTO_INCREMENT_FLOOR_QUERY: &str = formatcp!(
        "SELECT CAST(COALESCE(`AUTO_INCREMENT`, 1) AS UNSIGNED) FROM \
         `information_schema`.`TABLES` WHERE `TABLE_SCHEMA` = DATABASE() AND `TABLE_NAME` = \
         '{table}';",
        table = JOBS_TABLE_NAME,
    );
    const RAISE_COUNTER_QUERY: &str = formatcp!(
        "UPDATE `{table}` SET `next_id` = GREATEST(`next_id`, ?, ?) WHERE `id` = \
         {JOB_ID_COUNTER_ROW_ID};",
        table = JOB_ID_ALLOCATOR_TABLE_NAME,
    );

    sqlx::query(INSERT_COUNTER_QUERY).execute(pool).await?;
    let max_id_floor: u64 = sqlx::query_scalar(SELECT_MAX_ID_FLOOR_QUERY)
        .fetch_one(pool)
        .await?;
    let auto_increment_floor: u64 = sqlx::query_scalar(SELECT_AUTO_INCREMENT_FLOOR_QUERY)
        .fetch_one(pool)
        .await?;
    sqlx::query(RAISE_COUNTER_QUERY)
        .bind(max_id_floor)
        .bind(auto_increment_floor)
        .execute(pool)
        .await?;
    Ok(())
}

#[async_trait]
impl JobIdRangeReservation for MariaDbStorageConnector {
    /// The wait for the counter's lock is bounded on the server, rounded up to whole seconds and at
    /// least one second, so that an abandoned reservation releases its pooled connection soon.
    async fn reserve_job_id_range(
        &self,
        num_ids: NonZeroU64,
        lock_wait_timeout: Duration,
    ) -> Result<JobIdRange, DbError> {
        const SELECT_COUNTER_QUERY_PREFIX: &str = formatcp!(
            "SELECT `next_id` FROM `{table}` WHERE `id` = {JOB_ID_COUNTER_ROW_ID} FOR UPDATE WAIT",
            table = JOB_ID_ALLOCATOR_TABLE_NAME,
        );
        const ADVANCE_COUNTER_QUERY: &str = formatcp!(
            "UPDATE `{table}` SET `next_id` = ? WHERE `id` = {JOB_ID_COUNTER_ROW_ID};",
            table = JOB_ID_ALLOCATOR_TABLE_NAME,
        );

        let lock_wait_sec = lock_wait_timeout.as_millis().div_ceil(1000).max(1);
        let select_counter_query = format!("{SELECT_COUNTER_QUERY_PREFIX} {lock_wait_sec};");
        let mut tx = self.pool.begin().await?;
        self.check_fence(&mut tx).await?;
        let first = sqlx::query_scalar::<_, JobId>(&select_counter_query)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or_else(|| {
                DbError::CorruptedDbState("the job ID counter does not exist".to_owned())
            })?;
        let range = JobIdRange::new(first, num_ids)?;
        let num_advanced_rows = sqlx::query(ADVANCE_COUNTER_QUERY)
            .bind(range.end())
            .execute(&mut *tx)
            .await?
            .rows_affected();
        if num_advanced_rows != 1 {
            return Err(DbError::CorruptedDbState(format!(
                "advancing the job ID counter changed {num_advanced_rows} rows"
            )));
        }
        tx.commit().await?;
        Ok(range)
    }
}

/// The key of the job ID counter's only row.
const JOB_ID_COUNTER_ROW_ID: u8 = 0;
