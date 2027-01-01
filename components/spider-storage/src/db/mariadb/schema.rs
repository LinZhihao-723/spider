use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::SubmissionToken;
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
pub(super) const JOB_ID_ALLOCATOR_TABLE_NAME: &str = "job_id_allocator";

/// The Rust type of the jobs table's `depth` column.
pub(super) type DepthColumn = u16;

/// Creates every storage table and view that does not exist yet, and upgrades a jobs table of an
/// earlier shape (see [`upgrade_jobs_table`]).
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::Query::execute`]'s errors.
/// * [`upgrade_jobs_table`]'s errors.
pub(super) async fn create_tables(pool: &MySqlPool) -> Result<(), DbError> {
    // MariaDB does not support transactions for DDL statements. All DDL statements are
    // automatically committed. Thus, each table creation query is executed separately, and
    // atomicity is not guaranteed.
    sqlx::query(resource_groups_creation_query())
        .execute(pool)
        .await?;
    sqlx::query(jobs_creation_query()).execute(pool).await?;
    upgrade_jobs_table(pool).await?;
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
    sqlx::query(job_id_allocator_creation_query())
        .execute(pool)
        .await?;
    Ok(())
}

/// Adds the columns that the tables of an older storage service lack. A table that has them is not
/// altered.
///
/// Changing a table waits for every transaction that uses it, so this must run after the storage
/// fence has ended the transactions of older storage sessions. An attempt that times out waiting
/// for a lock is retried.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
/// * [`sqlx::RawSql::execute`]'s errors, as [`DbError`].
pub(super) async fn add_missing_columns(pool: &MySqlPool) -> Result<(), DbError> {
    const MAX_ATTEMPTS: usize = 5;
    const COUNT_LATER_COLUMNS_QUERY: &str = formatcp!(
        "SELECT COUNT(*) FROM `information_schema`.`COLUMNS` WHERE `TABLE_SCHEMA` = DATABASE() AND \
         `TABLE_NAME` = '{JOBS_TABLE_NAME}' AND `COLUMN_NAME` IN ('serialized_aggregator_state', \
         'continuation_id');"
    );

    let num_columns: i64 = sqlx::query_scalar(COUNT_LATER_COLUMNS_QUERY)
        .fetch_one(pool)
        .await?;
    if num_columns == 2 {
        return Ok(());
    }
    let mut attempt = 1;
    loop {
        match sqlx::raw_sql(ADD_LATER_COLUMNS_QUERY)
            .execute(pool)
            .await
        {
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

/// How long an upgrade of the jobs table waits for the table's metadata lock at most, in seconds.
const JOBS_UPGRADE_LOCK_WAIT_SEC: u64 = 30;

/// The statement that adds the merged payload and submission token columns to the jobs table
/// without rebuilding it, after waiting for the table's metadata lock for
/// [`JOBS_UPGRADE_LOCK_WAIT_SEC`] seconds at most.
const ADD_JOBS_COLUMNS_QUERY: &str = formatcp!(
    "ALTER TABLE `{JOBS_TABLE_NAME}` WAIT {JOBS_UPGRADE_LOCK_WAIT_SEC} ADD COLUMN IF NOT EXISTS \
     `payload` LONGBLOB NULL DEFAULT NULL, ADD COLUMN IF NOT EXISTS `submission_token` \
     BINARY({token_len}) NULL DEFAULT NULL, ALGORITHM=INSTANT;",
    token_len = SubmissionToken::LEN,
);

/// The statement that adds the submission token's index to the jobs table in place and without
/// blocking its writers, after waiting for the table's metadata lock for
/// [`JOBS_UPGRADE_LOCK_WAIT_SEC`] seconds at most.
const ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY: &str = formatcp!(
    "ALTER TABLE `{JOBS_TABLE_NAME}` WAIT {JOBS_UPGRADE_LOCK_WAIT_SEC} ADD INDEX IF NOT EXISTS \
     `job_submission_token` (`submission_token`), ALGORITHM=NOCOPY, LOCK=NONE;"
);

/// The statement that adds the columns for the state of a job's aggregators and for its continuation
/// to the jobs table.
const ADD_LATER_COLUMNS_QUERY: &str = formatcp!(
    "ALTER TABLE `{JOBS_TABLE_NAME}` WAIT 5 ADD COLUMN IF NOT EXISTS `serialized_aggregator_state` \
     LONGBLOB, ADD COLUMN IF NOT EXISTS `continuation_id` BIGINT UNSIGNED DEFAULT NULL;"
);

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
  `payload` LONGBLOB NULL DEFAULT NULL,
  `submission_token` BINARY({token_len}) NULL DEFAULT NULL,
  `continuation_id` BIGINT UNSIGNED DEFAULT NULL,
  PRIMARY KEY (`id`),
  INDEX `job_state` (`state`),
  INDEX `job_parent` (`parent_id`),
  INDEX `job_submission_token` (`submission_token`),
  CONSTRAINT `job_resource_group` FOREIGN KEY (`resource_group_id`)
    REFERENCES `{RESOURCE_GROUPS_TABLE_NAME}` (`id`)
    ON UPDATE RESTRICT ON DELETE RESTRICT
);",
        state_enum = JobState::as_mysql_enum_decl(),
        default_state = JobState::Ready.as_quoted_str(),
        token_len = SubmissionToken::LEN,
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

/// The one row of the job ID counter, which counts the IDs of the one `jobs` table.
#[must_use]
const fn job_id_allocator_creation_query() -> &'static str {
    formatcp!(
        r"
CREATE TABLE IF NOT EXISTS `{JOB_ID_ALLOCATOR_TABLE_NAME}` (
  `id` TINYINT UNSIGNED NOT NULL,
  `next_id` BIGINT UNSIGNED NOT NULL,
  PRIMARY KEY (`id`)
);"
    )
}

/// Adds the merged payload and submission token columns and the submission token's index to the
/// jobs table if it lacks them, as it does when an earlier version created it: the columns in one
/// statement that changes the table's metadata only, and then the index in one statement that
/// builds it in place. Either statement fails rather than rebuild the table, and waits for the
/// table's metadata lock for [`JOBS_UPGRADE_LOCK_WAIT_SEC`] seconds at most. A table that has the
/// columns and the index is not altered.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryAs::fetch_one`]'s errors.
/// * [`sqlx::RawSql::execute`]'s errors.
async fn upgrade_jobs_table(pool: &MySqlPool) -> Result<(), DbError> {
    const SELECT_UPGRADE_STATE_QUERY: &str = formatcp!(
        "SELECT (SELECT COUNT(*) FROM `information_schema`.`COLUMNS` WHERE `TABLE_SCHEMA` = \
         DATABASE() AND `TABLE_NAME` = '{JOBS_TABLE_NAME}' AND `COLUMN_NAME` IN ('payload', \
         'submission_token')), (SELECT COUNT(DISTINCT `INDEX_NAME`) FROM \
         `information_schema`.`STATISTICS` WHERE `TABLE_SCHEMA` = DATABASE() AND `TABLE_NAME` = \
         '{JOBS_TABLE_NAME}' AND `INDEX_NAME` = 'job_submission_token');"
    );

    let (num_columns, num_indexes): (i64, i64) = sqlx::query_as(SELECT_UPGRADE_STATE_QUERY)
        .fetch_one(pool)
        .await?;
    if num_columns < 2 {
        sqlx::raw_sql(ADD_JOBS_COLUMNS_QUERY).execute(pool).await?;
    }
    if num_indexes == 0 {
        sqlx::raw_sql(ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY)
            .execute(pool)
            .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use spider_core::job::JobState;
    use sqlx::MySqlPool;

    use super::ADD_LATER_COLUMNS_QUERY;
    use super::ADD_JOBS_COLUMNS_QUERY;
    use super::ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY;
    use super::upgrade_jobs_table;
    use crate::DatabaseConfig;
    use crate::db::InternalJobOrchestration;
    use crate::db::MariaDbStorageConnector;
    use crate::db_proxy_test_infra::DbProxy;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::has_mysql_error_number;
    use crate::mariadb_test_infra::root_credentials;
    use crate::state::test_utils::create_test_incompressible_prepared_child;

    /// The number of rows of an earlier-shaped jobs table in the upgrade tests.
    const NUM_EARLIER_ROWS: u64 = 300;

    /// The number of bytes of each payload of an earlier-shaped jobs table's rows, enough to store
    /// them off-page.
    const EARLIER_PAYLOAD_LEN: usize = 20_000;

    /// `MySQL` error number of a lock wait timeout, which a metadata lock wait ends with.
    const MYSQL_ER_LOCK_WAIT_TIMEOUT: u16 = 1205;

    /// The resource groups table of the earlier version (`2cece138`), which the jobs table of that
    /// version references.
    const EARLIER_RESOURCE_GROUPS_TABLE: &str = r"
CREATE TABLE `resource_groups` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `external_id` VARCHAR(256) NOT NULL,
  `password` VARBINARY(2048) NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE INDEX `external_resource_group_id` (`external_id`)
);";

    #[test]
    fn each_upgrade_statement_names_its_algorithm_and_waits_for_the_metadata_lock() {
        assert_eq!(
            ADD_JOBS_COLUMNS_QUERY,
            "ALTER TABLE `jobs` WAIT 30 ADD COLUMN IF NOT EXISTS `payload` LONGBLOB NULL DEFAULT \
             NULL, ADD COLUMN IF NOT EXISTS `submission_token` BINARY(16) NULL DEFAULT NULL, \
             ALGORITHM=INSTANT;"
        );
        assert_eq!(
            ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY,
            "ALTER TABLE `jobs` WAIT 30 ADD INDEX IF NOT EXISTS `job_submission_token` \
             (`submission_token`), ALGORITHM=NOCOPY, LOCK=NONE;"
        );
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_fresh_database_gets_the_payload_and_token_columns_and_index_without_an_alter()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let raw_pool = create_raw_pool(&config).await;

        for startup in 0..2 {
            let start = proxy.next_command_sequence();
            let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
            assert_eq!(
                alters_since(&proxy, start),
                Vec::<String>::new(),
                "startup {startup}"
            );
            assert_upgraded(&raw_pool).await?;
            drop(storage);
        }

        raw_pool.close().await;
        drop(proxy);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn an_earlier_jobs_table_is_upgraded_in_place_once_and_keeps_its_rows()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let raw_pool = create_raw_pool(&config).await;
        let root_pool = create_root_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        fill_earlier_jobs_table(&raw_pool).await?;
        let rows_before = earlier_rows(&raw_pool).await?;
        let space_before = jobs_tablespace(&root_pool, &config).await?;

        let start = proxy.next_command_sequence();
        let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
        assert_eq!(
            alters_since(&proxy, start),
            [
                ADD_JOBS_COLUMNS_QUERY,
                ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY,
                ADD_LATER_COLUMNS_QUERY
            ]
        );
        assert_upgraded(&raw_pool).await?;
        let num_later_columns: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM `information_schema`.`COLUMNS` WHERE `TABLE_SCHEMA` = \
             DATABASE() AND `TABLE_NAME` = 'jobs' AND `COLUMN_NAME` IN \
             ('serialized_aggregator_state', 'continuation_id')",
        )
        .fetch_one(&raw_pool)
        .await?;
        assert_eq!(num_later_columns, 2);
        assert_eq!(jobs_tablespace(&root_pool, &config).await?, space_before);
        assert_eq!(earlier_rows(&raw_pool).await?, rows_before);
        let num_unset: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM `jobs` WHERE `payload` IS NULL AND `submission_token` IS NULL",
        )
        .fetch_one(&raw_pool)
        .await?;
        assert_eq!(u64::try_from(num_unset)?, NUM_EARLIER_ROWS);
        drop(storage);

        let start = proxy.next_command_sequence();
        let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
        assert_eq!(alters_since(&proxy, start), Vec::<String>::new());
        drop(storage);

        root_pool.close().await;
        raw_pool.close().await;
        drop(proxy);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn adding_the_columns_and_the_index_in_one_statement_would_rebuild_the_table()
    -> anyhow::Result<()> {
        const COMBINED_QUERY: &str = "ALTER TABLE `jobs` ADD COLUMN IF NOT EXISTS `payload` \
                                      LONGBLOB NULL DEFAULT NULL, ADD COLUMN IF NOT EXISTS \
                                      `submission_token` BINARY(16) NULL DEFAULT NULL, ADD INDEX \
                                      IF NOT EXISTS `job_submission_token` (`submission_token`);";

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;
        let root_pool = create_root_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        fill_earlier_jobs_table(&raw_pool).await?;
        let space_before = jobs_tablespace(&root_pool, &config).await?;

        sqlx::raw_sql(COMBINED_QUERY).execute(&raw_pool).await?;

        assert_upgraded(&raw_pool).await?;
        assert_ne!(jobs_tablespace(&root_pool, &config).await?, space_before);

        root_pool.close().await;
        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_startup_that_finds_the_columns_but_not_the_index_adds_only_the_index()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let raw_pool = create_raw_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        sqlx::raw_sql(ADD_JOBS_COLUMNS_QUERY)
            .execute(&raw_pool)
            .await?;

        let start = proxy.next_command_sequence();
        let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
        assert_eq!(
            alters_since(&proxy, start),
            [
                ADD_JOBS_SUBMISSION_TOKEN_INDEX_QUERY,
                ADD_LATER_COLUMNS_QUERY
            ]
        );
        assert_upgraded(&raw_pool).await?;

        drop(storage);
        raw_pool.close().await;
        drop(proxy);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn an_upgrade_behind_an_open_transaction_fails_at_its_metadata_lock_wait_limit()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        let mut reader = raw_pool.begin().await?;
        let _: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`")
            .fetch_one(&mut *reader)
            .await?;

        let result = upgrade_jobs_table(&raw_pool).await;
        assert!(
            matches!(
                &result,
                Err(crate::db::DbError::Sql(error))
                    if has_mysql_error_number(error, MYSQL_ER_LOCK_WAIT_TIMEOUT)
            ),
            "the upgrade behind an open transaction gave {result:?}"
        );
        assert_eq!(num_upgraded_columns(&raw_pool).await?, 0);

        reader.rollback().await?;
        upgrade_jobs_table(&raw_pool).await?;
        assert_upgraded(&raw_pool).await?;

        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn two_connectors_starting_together_on_an_earlier_jobs_table_start_and_upgrade_it()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        fill_earlier_jobs_table(&raw_pool).await?;

        let other_config = DatabaseConfig {
            fence_id: Some(rand::random()),
            ..config.clone()
        };
        let (first, second) = tokio::join!(
            MariaDbStorageConnector::connect(&config),
            MariaDbStorageConnector::connect(&other_config)
        );
        drop((first?, second?));
        assert_upgraded(&raw_pool).await?;

        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn the_earlier_versions_statements_write_rows_on_an_upgraded_table_that_recovery_loads()
    -> anyhow::Result<()> {
        const EARLIER_REGISTER_QUERY: &str =
            "INSERT INTO `jobs` (`resource_group_id`, `compressed_serialized_task_graph`, \
             `compressed_serialized_job_inputs`) VALUES ((SELECT ? FROM `storage_fence` WHERE \
             `id` = ? AND `session_id` = ? LOCK IN SHARE MODE), ?, ?);";
        const EARLIER_CHILD_INSERTION_QUERY: &str =
            "INSERT INTO `jobs` (`resource_group_id`, `parent_id`, `root_id`, `depth`, `state`, \
             `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES (?, \
             ?, ?, 1, 'Running', ?, ?)";
        const EARLIER_RECOVERY_QUERY: &str =
            "SELECT `id`, `resource_group_id`, `state`, `compressed_serialized_task_graph`, \
             `compressed_serialized_job_inputs`, `serialized_job_outputs`, `parent_id`, \
             `root_id`, `depth` FROM `jobs` WHERE `state` IN \
             ('Ready','Running','BlockingOnChildren','CommitReady','CleanupReady');";

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;
        create_earlier_tables(&raw_pool).await?;
        let storage = MariaDbStorageConnector::connect(&config).await?;
        assert_upgraded(&raw_pool).await?;
        let resource_group_id: u64 = sqlx::query(
            "INSERT INTO `resource_groups` (`external_id`, `password`) VALUES ('earlier', '')",
        )
        .execute(&raw_pool)
        .await?
        .last_insert_id();
        let session_id: u64 =
            sqlx::query_scalar("SELECT `session_id` FROM `storage_fence` WHERE `id` = ?")
                .bind(config.fence_id)
                .fetch_one(&raw_pool)
                .await?;
        let prepared = create_test_incompressible_prepared_child(100).await;
        let submission = prepared.submission();

        let root_id = sqlx::query(EARLIER_REGISTER_QUERY)
            .bind(resource_group_id)
            .bind(config.fence_id)
            .bind(session_id)
            .bind(submission.compressed_serialized_task_graph())
            .bind(submission.compressed_serialized_job_inputs())
            .execute(&raw_pool)
            .await?
            .last_insert_id();
        sqlx::query("UPDATE `jobs` SET `state` = 'Running' WHERE `id` = ?")
            .bind(root_id)
            .execute(&raw_pool)
            .await?;
        let child_id = sqlx::query(EARLIER_CHILD_INSERTION_QUERY)
            .bind(resource_group_id)
            .bind(root_id)
            .bind(root_id)
            .bind(submission.compressed_serialized_task_graph())
            .bind(submission.compressed_serialized_job_inputs())
            .execute(&raw_pool)
            .await?
            .last_insert_id();
        let num_earlier_recoverable = sqlx::query(EARLIER_RECOVERY_QUERY)
            .fetch_all(&raw_pool)
            .await?
            .len();
        assert_eq!(num_earlier_recoverable, 2);
        let num_unset: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM `jobs` WHERE `payload` IS NULL AND `submission_token` IS NULL",
        )
        .fetch_one(&raw_pool)
        .await?;
        assert_eq!(num_unset, 2);

        let recovered: HashSet<u64> = storage
            .get_recoverable_jobs()
            .await?
            .into_iter()
            .map(|job| job.into_parts().id.get())
            .collect();
        assert_eq!(recovered, HashSet::from([root_id, child_id]));

        drop(storage);
        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    /// Creates the resource groups and the jobs table of the earlier version (`2cece138`) in the
    /// database of `pool`.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::RawSql::execute`]'s errors.
    async fn create_earlier_tables(pool: &MySqlPool) -> anyhow::Result<()> {
        sqlx::raw_sql(EARLIER_RESOURCE_GROUPS_TABLE)
            .execute(pool)
            .await?;
        sqlx::raw_sql(&format!(
            r"
CREATE TABLE `jobs` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `resource_group_id` BIGINT UNSIGNED NOT NULL,
  `state` {state_enum} NOT NULL DEFAULT {default_state},
  `compressed_serialized_task_graph` LONGBLOB NOT NULL,
  `compressed_serialized_job_inputs` LONGBLOB NOT NULL,
  `serialized_job_outputs` LONGBLOB,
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
    REFERENCES `resource_groups` (`id`)
    ON UPDATE RESTRICT ON DELETE RESTRICT
);",
            state_enum = JobState::as_mysql_enum_decl(),
            default_state = JobState::Ready.as_quoted_str(),
        ))
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Inserts [`NUM_EARLIER_ROWS`] terminal jobs, each with two distinct payloads of
    /// [`EARLIER_PAYLOAD_LEN`] bytes, into the earlier jobs table of `pool`'s database.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::execute`]'s errors.
    async fn fill_earlier_jobs_table(pool: &MySqlPool) -> anyhow::Result<()> {
        let resource_group_id = sqlx::query(
            "INSERT INTO `resource_groups` (`external_id`, `password`) VALUES ('filler', '')",
        )
        .execute(pool)
        .await?
        .last_insert_id();
        for row in 0..NUM_EARLIER_ROWS {
            let mut graph = vec![0_u8; EARLIER_PAYLOAD_LEN];
            StdRng::seed_from_u64(row).fill(graph.as_mut_slice());
            let inputs: Vec<u8> = graph.iter().rev().copied().collect();
            sqlx::query(
                "INSERT INTO `jobs` (`resource_group_id`, `state`, \
                 `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES \
                 (?, 'Succeeded', ?, ?)",
            )
            .bind(resource_group_id)
            .bind(graph)
            .bind(inputs)
            .execute(pool)
            .await?;
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The ID and the checksums of the payloads of every job in `pool`'s database, in ID order, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryAs::fetch_all`]'s errors.
    async fn earlier_rows(pool: &MySqlPool) -> anyhow::Result<Vec<(u64, String, String)>> {
        Ok(sqlx::query_as(
            "SELECT `id`, SHA2(`compressed_serialized_task_graph`, 256), \
             SHA2(`compressed_serialized_job_inputs`, 256) FROM `jobs` ORDER BY `id`",
        )
        .fetch_all(pool)
        .await?)
    }

    /// Asserts that the jobs table of `pool`'s database has the merged payload and the submission
    /// token columns and the submission token's index, each once.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`num_upgraded_columns`]'s errors.
    /// * [`sqlx::query::QueryScalar::fetch_all`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the assertion fails.
    async fn assert_upgraded(pool: &MySqlPool) -> anyhow::Result<()> {
        assert_eq!(num_upgraded_columns(pool).await?, 2);
        let index_columns: Vec<String> = sqlx::query_scalar(
            "SELECT `COLUMN_NAME` FROM `information_schema`.`STATISTICS` WHERE `TABLE_SCHEMA` = \
             DATABASE() AND `TABLE_NAME` = 'jobs' AND `INDEX_NAME` = 'job_submission_token'",
        )
        .fetch_all(pool)
        .await?;
        assert_eq!(index_columns, ["submission_token"]);
        Ok(())
    }

    /// # Returns
    ///
    /// The number of the merged payload and submission token columns of the jobs table of `pool`'s
    /// database on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    async fn num_upgraded_columns(pool: &MySqlPool) -> anyhow::Result<i64> {
        Ok(sqlx::query_scalar(
            "SELECT COUNT(*) FROM `information_schema`.`COLUMNS` WHERE `TABLE_SCHEMA` = \
             DATABASE() AND `TABLE_NAME` = 'jobs' AND `COLUMN_NAME` IN ('payload', \
             'submission_token')",
        )
        .fetch_one(pool)
        .await?)
    }

    /// # Returns
    ///
    /// The tablespace ID of the jobs table of `config`'s database, which a rebuild of the table
    /// changes, read through `root_pool`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    async fn jobs_tablespace(
        root_pool: &MySqlPool,
        config: &DatabaseConfig,
    ) -> anyhow::Result<u64> {
        Ok(sqlx::query_scalar(
            "SELECT `SPACE` FROM `information_schema`.`INNODB_SYS_TABLES` WHERE `NAME` = ?",
        )
        .bind(format!("{}/jobs", config.name))
        .fetch_one(root_pool)
        .await?)
    }

    /// # Returns
    ///
    /// A pool connected to `config`'s database as `root`.
    async fn create_root_pool(config: &DatabaseConfig) -> MySqlPool {
        create_raw_pool(&DatabaseConfig {
            credentials: root_credentials(),
            ..config.clone()
        })
        .await
    }

    /// # Returns
    ///
    /// The SQL text of every `ALTER` that `proxy` has seen from the command of sequence `start` on,
    /// in order.
    fn alters_since(proxy: &DbProxy, start: u64) -> Vec<String> {
        let mut alters: Vec<_> = proxy
            .connections()
            .into_iter()
            .flat_map(|connection| connection.commands)
            .filter(|command| command.sequence >= start)
            .filter_map(|command| {
                let query = command.query?;
                query
                    .starts_with("ALTER ")
                    .then_some((command.sequence, query))
            })
            .collect();
        alters.sort_unstable_by_key(|(sequence, _)| *sequence);
        alters.into_iter().map(|(_, query)| query).collect()
    }
}
