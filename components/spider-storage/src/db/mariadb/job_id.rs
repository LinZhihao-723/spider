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
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementResult;
use crate::db::mariadb::batch::StatementText;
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

/// # Returns
///
/// The batch that locks the job ID counter, waiting for its lock for `lock_wait_sec` seconds at
/// most, reads it, and advances it by `num_ids` unless the advance would go beyond the largest job
/// ID.
pub(super) fn counter_advance_batch(num_ids: NonZeroU64, lock_wait_sec: u64) -> Batch {
    const SELECT_COUNTER_QUERY_PREFIX: &str = formatcp!(
        "SELECT `next_id` FROM `{table}` WHERE `id` = {JOB_ID_COUNTER_ROW_ID} FOR UPDATE WAIT ",
        table = JOB_ID_ALLOCATOR_TABLE_NAME,
    );
    const ADVANCE_COUNTER_QUERY_PREFIX: &str = formatcp!(
        "UPDATE `{table}` SET `next_id` = `next_id` + ",
        table = JOB_ID_ALLOCATOR_TABLE_NAME,
    );
    const ADVANCE_COUNTER_QUERY_PREDICATE: &str =
        formatcp!(" WHERE `id` = {JOB_ID_COUNTER_ROW_ID} AND `next_id` <= ");

    Batch::new(vec![
        Statement::new(StatementKind::ReadCounter, SELECT_COUNTER_QUERY_PREFIX)
            .decimal(lock_wait_sec),
        Statement::new(StatementKind::AdvanceCounter, ADVANCE_COUNTER_QUERY_PREFIX)
            .decimal(num_ids.get())
            .sql(ADVANCE_COUNTER_QUERY_PREDICATE)
            .decimal(u64::MAX - num_ids.get()),
    ])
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
        let lock_wait_sec =
            u64::try_from(lock_wait_timeout.as_millis().div_ceil(1000).max(1)).unwrap_or(u64::MAX);
        let transaction = self.begin_fenced_transaction().await?;
        transaction
            .commit(
                Some(&counter_advance_batch(num_ids, lock_wait_sec)),
                |results| read_reserved_range(results, num_ids),
            )
            .await
    }
}

/// The key of the job ID counter's only row.
const JOB_ID_COUNTER_ROW_ID: u8 = 0;

/// Reads the results of [`counter_advance_batch`] for a reservation of `num_ids` IDs, and checks
/// them in statement order.
///
/// # Returns
///
/// The reserved range on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`BatchResults::next`]'s errors.
/// * [`StatementResult::into_optional_scalar`]'s errors.
/// * [`check_counter_advance`]'s errors.
fn read_reserved_range(
    results: &mut BatchResults,
    num_ids: NonZeroU64,
) -> Result<JobIdRange, DbError> {
    let first = results.next()?.into_optional_scalar::<JobId>()?;
    check_counter_advance(first, num_ids, results.next())
}

/// Checks a reservation of `num_ids` IDs: `first`, the job ID counter's value that it read, if the
/// counter exists, and then `advance`, the result of its advance of the counter.
///
/// # Returns
///
/// The range of the `num_ids` IDs from `first` on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if:
///   * `first` is `None`, that is, the job ID counter does not exist.
///   * The advance changed a number of rows other than one.
///
/// ## Forwarded from calls
///
/// * [`JobIdRange::new`]'s errors.
///
/// ## Forwarded from values
///
/// * `advance`'s error, as [`DbError::Sql`].
fn check_counter_advance(
    first: Option<JobId>,
    num_ids: NonZeroU64,
    advance: Result<StatementResult, sqlx::Error>,
) -> Result<JobIdRange, DbError> {
    let first = first
        .ok_or_else(|| DbError::CorruptedDbState("the job ID counter does not exist".to_owned()))?;
    let range = JobIdRange::new(first, num_ids)?;
    // yscope-linter: allow(errors-doc-opaque): the advance's error, which `# Errors` lists
    let num_advanced_rows = advance?.rows_affected();
    if num_advanced_rows != 1 {
        return Err(DbError::CorruptedDbState(format!(
            "advancing the job ID counter changed {num_advanced_rows} rows"
        )));
    }
    Ok(range)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use spider_core::types::id::JobId;

    use super::check_counter_advance;
    use super::counter_advance_batch;
    use super::read_reserved_range;
    use crate::db::DbError;
    use crate::db::JobIdRange;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementResult;
    use crate::db::mariadb::batch::StreamOutcome;

    const NUM_IDS: NonZeroU64 = NonZeroU64::new(4096).expect("4096 is not zero");

    #[test]
    fn a_reservation_advances_the_counter_relative_to_itself_only_within_the_largest_job_id() {
        for (num_ids, lock_wait_sec, expected) in [
            (
                NUM_IDS,
                5,
                [
                    "SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0 FOR UPDATE WAIT 5",
                    "UPDATE `job_id_allocator` SET `next_id` = `next_id` + 4096 WHERE `id` = 0 \
                     AND `next_id` <= 18446744073709547519",
                ],
            ),
            (
                NonZeroU64::MAX,
                1,
                [
                    "SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0 FOR UPDATE WAIT 1",
                    "UPDATE `job_id_allocator` SET `next_id` = `next_id` + 18446744073709551615 \
                     WHERE `id` = 0 AND `next_id` <= 0",
                ],
            ),
        ] {
            let batch = counter_advance_batch(num_ids, lock_wait_sec);
            let texts: Vec<&str> = batch.statements().iter().map(Statement::as_str).collect();
            assert_eq!(texts, expected);
        }
    }

    #[test]
    fn a_reservation_checks_the_counter_it_read_before_its_advance() {
        let overflowing = JobId::from(u64::MAX - 1);
        let expected_overflow =
            corruption_message(JobIdRange::new(overflowing, NUM_IDS).map(|_| ()));
        for advance in [Ok(StatementResult::new(Vec::new(), 0)), Err(failure())] {
            assert_eq!(
                corruption_message(check_counter_advance(Some(overflowing), NUM_IDS, advance)),
                expected_overflow,
                "an advance beyond the largest job ID should be reported by the range"
            );
        }
        for advance in [Ok(StatementResult::new(Vec::new(), 1)), Err(failure())] {
            assert_eq!(
                corruption_message(check_counter_advance(None, NUM_IDS, advance)),
                "the job ID counter does not exist"
            );
        }

        let first = JobId::from(10);
        assert!(matches!(
            check_counter_advance(Some(first), NUM_IDS, Err(failure())),
            Err(DbError::Sql(sqlx::Error::PoolTimedOut))
        ));
        for num_advanced_rows in [0, 2] {
            assert_eq!(
                corruption_message(check_counter_advance(
                    Some(first),
                    NUM_IDS,
                    Ok(StatementResult::new(Vec::new(), num_advanced_rows))
                )),
                format!("advancing the job ID counter changed {num_advanced_rows} rows")
            );
        }
        let range = check_counter_advance(
            Some(first),
            NUM_IDS,
            Ok(StatementResult::new(Vec::new(), 1)),
        )
        .expect("an advance of one row within the largest job ID should reserve the range");
        assert_eq!(
            (range.first(), range.end()),
            (first, JobId::from(10 + 4096))
        );
    }

    #[test]
    fn a_reservation_reads_its_batch_in_statement_order_and_keeps_its_commits_error_last() {
        let result = read_batch(Vec::new(), Some(failure()));
        assert!(
            matches!(result, Err(DbError::Sql(sqlx::Error::PoolTimedOut))),
            "a failed read of the counter gave {result:?}"
        );

        let result = read_batch(
            vec![
                StatementResult::new(Vec::new(), 0),
                StatementResult::new(Vec::new(), 0),
            ],
            Some(failure()),
        );
        assert_eq!(
            corruption_message(result.map(|_| ())),
            "the job ID counter does not exist",
            "a missing counter should win over the commit's error"
        );
    }

    /// Reads `results`, then `failure`, as the transaction guard's commit reads the results of
    /// [`counter_advance_batch`] and its `COMMIT`.
    ///
    /// # Returns
    ///
    /// What [`read_reserved_range`] returns.
    fn read_batch(
        results: Vec<StatementResult>,
        failure: Option<sqlx::Error>,
    ) -> Result<JobIdRange, DbError> {
        StreamOutcome::new(results, failure)
            .read(0, 2, 1, |results| read_reserved_range(results, NUM_IDS))
    }

    /// # Returns
    ///
    /// An error of a statement.
    const fn failure() -> sqlx::Error {
        sqlx::Error::PoolTimedOut
    }

    /// # Type Parameters
    ///
    /// * `Output` - The output type of `result`.
    ///
    /// # Returns
    ///
    /// The message of `result`'s [`DbError::CorruptedDbState`].
    ///
    /// # Panics
    ///
    /// Panics if `result` isn't a [`DbError::CorruptedDbState`].
    fn corruption_message<Output: std::fmt::Debug>(result: Result<Output, DbError>) -> String {
        match result {
            Err(DbError::CorruptedDbState(message)) => message,
            other => panic!("expected a corrupted database state, got {other:?}"),
        }
    }
}
