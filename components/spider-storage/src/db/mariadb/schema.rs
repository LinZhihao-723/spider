use const_format::formatcp;
use spider_core::job::JobState;
use sqlx::MySqlPool;

use crate::db::DbError;
use crate::db::mariadb::execution_manager::ExecutionManagerState;
use crate::db::mariadb::mysql_error::is_lock_wait_timeout;
use crate::limits::MAX_DEPTH;

pub(super) const RESOURCE_GROUPS_TABLE_NAME: &str = "resource_groups";
pub(super) const JOBS_TABLE_NAME: &str = "jobs";
pub(super) const EXECUTION_MANAGERS_TABLE_NAME: &str = "execution_managers";
pub(super) const SCHEDULERS_TABLE_NAME: &str = "schedulers";
pub(super) const SESSIONS_TABLE_NAME: &str = "sessions";
pub(super) const STORAGE_FENCE_TABLE_NAME: &str = "storage_fence";
pub(super) const AGGREGATORS_TABLE_NAME: &str = "aggregators";
pub(super) const UNIQUE_COUNTS_TABLE_NAME: &str = "unique_counts";
pub(super) const UNIQUE_COUNT_BATCHES_TABLE_NAME: &str = "unique_count_batches";
pub(super) const FINAL_UNIQUE_COUNTS_VIEW_NAME: &str = "final_unique_counts";

/// The Rust type of the jobs table's `depth` column.
pub(super) type DepthColumn = u16;

/// Creates every storage table and view that does not exist yet.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::Query::execute`]'s errors.
pub(super) async fn create_tables(pool: &MySqlPool) -> Result<(), DbError> {
    // MariaDB does not support transactions for DDL statements. All DDL statements are
    // automatically committed. Thus, each table creation query is executed separately, and
    // atomicity is not guaranteed.
    sqlx::query(resource_groups_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(jobs_creation_query()).execute(pool).await?;
    sqlx::query(sessions_creation_query()).execute(pool).await?;
    sqlx::query(execution_managers_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(schedulers_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(storage_fence_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(aggregators_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(unique_counts_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(unique_count_batches_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(final_unique_counts_creation_query())
        .execute(pool)
        .await?;
    Ok(())
}

/// Adds the columns that the tables of an older storage service lack.
///
/// Changing a table waits for every transaction that uses it, so this must run after the storage
/// fence has ended the transactions of older storage sessions. An attempt that times out waiting
/// for a lock is retried.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::Query::execute`]'s errors, as [`DbError`].
pub(super) async fn add_missing_columns(pool: &MySqlPool) -> Result<(), DbError> {
    const MAX_ATTEMPTS: usize = 5;
    const ADD_AGGREGATOR_STATE_QUERY: &str = formatcp!(
        "ALTER TABLE `{JOBS_TABLE_NAME}` WAIT 5 ADD COLUMN IF NOT EXISTS \
         `serialized_aggregator_state` LONGBLOB;"
    );

    let mut attempt = 1;
    loop {
        match sqlx::query(ADD_AGGREGATOR_STATE_QUERY).execute(pool).await {
            Ok(_) => return Ok(()),
            Err(e) if is_lock_wait_timeout(&e) && attempt < MAX_ATTEMPTS => {
                tracing::warn!(
                    attempt,
                    table = JOBS_TABLE_NAME,
                    "Timed out waiting to add missing columns. Retrying."
                );
                attempt += 1;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

const _: () = assert!(
    MAX_DEPTH >> DepthColumn::BITS == 0,
    "`MAX_DEPTH` must fit in the `depth` column"
);

#[must_use]
const fn resource_groups_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{RESOURCE_GROUPS_TABLE_NAME}` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `external_id` VARCHAR(256) NOT NULL,
  `password` VARBINARY(2048) NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE INDEX `external_resource_group_id` (`external_id`)
);"
    )
}

#[must_use]
const fn jobs_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{JOBS_TABLE_NAME}` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `resource_group_id` BIGINT UNSIGNED NOT NULL,
  `state` {state_enum} NOT NULL DEFAULT {default_state},
  `compressed_serialized_task_graph` LONGBLOB NOT NULL,
  `compressed_serialized_job_inputs` LONGBLOB NOT NULL,
  `serialized_job_outputs` LONGBLOB,
  `serialized_aggregator_state` LONGBLOB,
  `error_message` LONGTEXT,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  `ended_at` TIMESTAMP,
  `max_num_retries` INT UNSIGNED NOT NULL DEFAULT 0,
  `num_retries` INT UNSIGNED NOT NULL DEFAULT 0,
  `parent_id` BIGINT UNSIGNED DEFAULT NULL,
  `root_id` BIGINT UNSIGNED DEFAULT NULL,
  `depth` SMALLINT UNSIGNED NOT NULL DEFAULT 0,
  PRIMARY KEY (`id`),
  INDEX `job_state` (`state`),
  INDEX `job_parent` (`parent_id`),
  CONSTRAINT `job_resource_group` FOREIGN KEY (`resource_group_id`)
    REFERENCES `{RESOURCE_GROUPS_TABLE_NAME}` (`id`)
    ON UPDATE RESTRICT ON DELETE RESTRICT
);",
        state_enum = JobState::as_mysql_enum_decl(),
        default_state = JobState::Ready.as_quoted_str(),
    )
}

#[must_use]
const fn execution_managers_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{EXECUTION_MANAGERS_TABLE_NAME}` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `ip_address` VARCHAR(45) NOT NULL,
  `resource_group_id` BIGINT UNSIGNED,
  `state` {state_enum} NOT NULL DEFAULT {default_state},
  `last_heartbeat_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `death_confirmed_at` TIMESTAMP NULL DEFAULT NULL,
  PRIMARY KEY (`id`),
  INDEX `execution_manager_liveness` (`state`, `last_heartbeat_at`),
  CONSTRAINT `execution_manager_resource_group` FOREIGN KEY (`resource_group_id`)
    REFERENCES `{RESOURCE_GROUPS_TABLE_NAME}` (`id`)
    ON UPDATE RESTRICT ON DELETE RESTRICT
);",
        state_enum = ExecutionManagerState::as_mysql_enum_decl(),
        default_state = ExecutionManagerState::Alive.as_quoted_str(),
    )
}

#[must_use]
const fn schedulers_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{SCHEDULERS_TABLE_NAME}` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `host` VARCHAR(255) NOT NULL,
  `port` SMALLINT UNSIGNED NOT NULL,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`)
);"
    )
}

#[must_use]
const fn sessions_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{SESSIONS_TABLE_NAME}` (
  `session_id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  PRIMARY KEY (`session_id`)
);"
    )
}

#[must_use]
const fn storage_fence_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{STORAGE_FENCE_TABLE_NAME}` (
  `id` BIGINT UNSIGNED NOT NULL,
  `session_id` BIGINT UNSIGNED NOT NULL,
  PRIMARY KEY (`id`)
);"
    )
}

#[must_use]
const fn aggregators_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{AGGREGATORS_TABLE_NAME}` (
  `job_id` BIGINT UNSIGNED NOT NULL,
  `idx` SMALLINT UNSIGNED NOT NULL,
  `operation` VARCHAR(16) NOT NULL,
  `value_type` VARCHAR(16) NOT NULL,
  `is_final` BOOLEAN NOT NULL,
  `int_value` BIGINT,
  `double_value` DOUBLE,
  `state` MEDIUMBLOB,
  PRIMARY KEY (`job_id`, `idx`)
);"
    )
}

#[must_use]
const fn unique_counts_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{UNIQUE_COUNTS_TABLE_NAME}` (
  `job_id` BIGINT UNSIGNED NOT NULL,
  `idx` SMALLINT UNSIGNED NOT NULL,
  `k` VARBINARY(1000) NOT NULL,
  `contributor_id` BIGINT UNSIGNED NOT NULL,
  `n` BIGINT NOT NULL,
  PRIMARY KEY (`job_id`, `idx`, `k`, `contributor_id`)
);"
    )
}

#[must_use]
const fn unique_count_batches_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{UNIQUE_COUNT_BATCHES_TABLE_NAME}` (
  `session_id` BIGINT UNSIGNED NOT NULL,
  `writer` SMALLINT UNSIGNED NOT NULL,
  `seq` BIGINT UNSIGNED NOT NULL,
  PRIMARY KEY (`session_id`, `writer`)
);"
    )
}

#[must_use]
const fn final_unique_counts_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE VIEW IF NOT EXISTS `{FINAL_UNIQUE_COUNTS_VIEW_NAME}` AS
  SELECT `u`.`job_id`, `u`.`idx`, `u`.`k`, `u`.`contributor_id`, `u`.`n`
  FROM `{UNIQUE_COUNTS_TABLE_NAME}` `u` JOIN `{AGGREGATORS_TABLE_NAME}` `a`
    ON `a`.`job_id` = `u`.`job_id` AND `a`.`idx` = `u`.`idx`
  WHERE `a`.`is_final` AND `a`.`int_value` IS NULL AND `a`.`state` IS NULL;"
    )
}
