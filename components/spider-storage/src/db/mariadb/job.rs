use std::collections::HashMap;

use async_trait::async_trait;
use const_format::formatcp;
use futures_util::TryStreamExt;
use spider_core::job::JobState;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::aggregator_map::MAX_PAGE_SIZE;
use spider_core::task::aggregator_map::PAGE_PAIR_OVERHEAD;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_map_aggregator::result::Outcome;
use spider_map_aggregator::result::pairs_from_bytes;
use spider_map_aggregator::result::pairs_to_bytes;
use spider_map_aggregator::result::stored_pairs;
use sqlx::Connection;
use sqlx::MySql;
use sqlx::MySqlConnection;
use sqlx::QueryBuilder;
use sqlx::mysql::MySqlArguments;
use sqlx::mysql::MySqlQueryResult;
use sqlx::query::Query;

use crate::aggregator::JobAggregatorState;
use crate::aggregator::StoredContribution;
use crate::db::ChildResult;
use crate::db::ChildStateCount;
use crate::db::DbError;
use crate::db::ExternalJobOrchestration;
use crate::db::InternalJobOrchestration;
use crate::db::JobLineage;
use crate::db::RecoverableJobContext;
use crate::db::RootJobInsertion;
use crate::db::StartedRootCreation;
use crate::db::SubmissionLookup;
use crate::db::StoredJobResults;
use crate::db::TreeTransition;
use crate::db::error::ExpectedStates;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::manual_transaction::ManualTransaction;
use crate::db::mariadb::mysql_error::MYSQL_ER_BAD_NULL_ERROR;
use crate::db::mariadb::mysql_error::MYSQL_ER_FK_CONSTRAINT;
use crate::db::mariadb::mysql_error::has_mysql_error_number;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::root_creation::OpenRootCreation;
use crate::db::mariadb::root_creation::PendingRootCreation;
use crate::db::mariadb::run_read_committed_tx;
use crate::db::mariadb::schema::AGGREGATORS_TABLE_NAME;
use crate::db::mariadb::schema::DepthColumn;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::db::mariadb::schema::STORAGE_FENCE_TABLE_NAME;
use crate::db::mariadb::slow_command::watch_command;
use crate::db::mariadb::tree_transition::BoundTreeTransition;
use crate::db::mariadb::tree_transition::OpenTreeTransition;
use crate::db::mariadb::tree_transition::PreparedTreeTransition;
use crate::db::mariadb::schema::UNIQUE_COUNTS_TABLE_NAME;
use crate::db::mariadb::tree_transition::IN_LIST_MAX_IDS;
use crate::job_submission::CompressedJobSubmission;
use crate::job_submission::ValidatedCompressedJobSubmission;
use crate::job_submission::ValidatedJobSubmission;
use crate::limits::MAX_DEPTH;
use crate::job_submission::split_merged_payload;

/// # Returns
///
/// The outputs of the succeeded job `job_id`, whose row holds `serialized_outputs`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if `serialized_outputs` is [`None`].
///
/// ## Forwarded from calls
///
/// * [`SerializedTaskOutputs::deserialize_from_raw`]'s errors, as
///   [`DbError::ValueDeserializationFailure`].
fn deserialize_outputs(
    job_id: JobId,
    serialized_outputs: Option<Vec<u8>>,
) -> Result<Vec<TaskOutput>, DbError> {
    let serialized_outputs = serialized_outputs.ok_or_else(|| {
        DbError::CorruptedDbState(format!(
            "job `{job_id}` succeeded but has no serialized outputs"
        ))
    })?;
    SerializedTaskOutputs::deserialize_from_raw(&serialized_outputs)
        .map_err(|e| DbError::ValueDeserializationFailure(Box::new(e)))
}

/// The error message of an insert with the fence in its statement that wrote no row although the
/// fence holds this connector's session.
pub(super) const FENCED_INSERT_MISS_WHILE_HOLDING: &str =
    "fenced insert wrote no row while the fence holds this session";

impl MariaDbStorageConnector {
    /// Builds the `jobs` insert of a registration with the fence in the statement. A fenced insert
    /// fails with [`MYSQL_ER_BAD_NULL_ERROR`].
    ///
    /// # Type Parameters
    ///
    /// * `'submission_lifetime` - The lifetime of `compressed_job_submission`, which the returned
    ///   insert borrows.
    ///
    /// # Returns
    ///
    /// The insert that registers `compressed_job_submission` as `job_id` in `resource_group_id`
    /// while the fence row holds this connector's session.
    pub(super) fn fenced_register_query<'submission_lifetime>(
        &self,
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        compressed_job_submission: &'submission_lifetime ValidatedCompressedJobSubmission,
    ) -> Query<'submission_lifetime, MySql, MySqlArguments> {
        const QUERY: &str = formatcp!(
            "INSERT INTO `{jobs_table}` (`id`, `resource_group_id`, \
             `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES (?, \
             (SELECT ? FROM `{fence_table}` WHERE `id` = ? AND `session_id` = ? LOCK IN SHARE \
             MODE), ?, ?);",
            jobs_table = JOBS_TABLE_NAME,
            fence_table = STORAGE_FENCE_TABLE_NAME,
        );

        sqlx::query(QUERY)
            .bind(job_id)
            .bind(resource_group_id)
            .bind(self.fence_id)
            .bind(self.session_id)
            .bind(compressed_job_submission.compressed_serialized_task_graph())
            .bind(compressed_job_submission.compressed_serialized_job_inputs())
    }

    /// Registers `compressed_job_submission` as `job_id` in `resource_group_id` with the fence in
    /// the `jobs` insert.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if:
    ///   * The insert is fenced off while the fence still holds this connector's session.
    ///   * A job with the ID `job_id` exists already.
    /// * [`DbError::ResourceGroupNotFound`] if `resource_group_id` does not exist.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::probe_fence`]'s errors.
    /// * [`watch_command`]'s errors, as [`DbError::Sql`], for any error other than the ones above.
    async fn insert_job_with_fence(
        &self,
        connection: &mut MySqlConnection,
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        compressed_job_submission: &ValidatedCompressedJobSubmission,
    ) -> Result<(), DbError> {
        let insertion = watch_command(
            "register_job.insert",
            StatementKind::InsertJob,
            None,
            self.fenced_register_query(job_id, resource_group_id, compressed_job_submission)
                .execute(&mut *connection),
            |done: &MySqlQueryResult| Some(done.rows_affected()),
        )
        .await;
        match insertion {
            Ok(_) => Ok(()),
            Err(e) if has_mysql_error_number(&e, &[MYSQL_ER_BAD_NULL_ERROR]) => {
                self.probe_fence(connection).await?;
                Err(DbError::CorruptedDbState(
                    FENCED_INSERT_MISS_WHILE_HOLDING.to_owned(),
                ))
            }
            Err(e) if has_mysql_error_number(&e, &[MYSQL_ER_FK_CONSTRAINT]) => {
                Err(DbError::ResourceGroupNotFound(resource_group_id))
            }
            Err(e) if is_duplicate_entry(&e) => Err(DbError::CorruptedDbState(format!(
                "job `{job_id}` was handed out twice: {e}"
            ))),
            Err(e) => Err(e.into()),
        }
    }

    /// Like [`Self::insert_job_with_fence`], in one transaction with the rows of the job's
    /// aggregators of maps.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`run_read_committed_tx`]'s errors.
    /// * [`Self::insert_job_with_fence`]'s errors.
    /// * [`sqlx::query::Query::execute`]'s errors.
    /// * [`sqlx::Transaction::commit`]'s errors.
    async fn insert_job_with_maps(
        &self,
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        compressed_job_submission: &ValidatedCompressedJobSubmission,
    ) -> Result<(), DbError> {
        run_read_committed_tx(self.pool.clone(), async |connection| {
            let mut tx = connection.begin().await?;
            self.insert_job_with_fence(
                &mut tx,
                job_id,
                resource_group_id,
                compressed_job_submission,
            )
            .await?;
            let maps = [(job_id, compressed_job_submission.map_positions())];
            for mut insertion in map_aggregator_insertions(&maps) {
                insertion
                    .build()
                    .persistent(false)
                    .execute(&mut *tx)
                    .await?;
            }
            tx.commit().await?;
            Ok(())
        })
        .await
    }

    /// Answers `query` from what a map left behind for `result`, which isn't
    /// [`MapResult::AllPairs`]. `position` is that of its aggregator among those that `job_id`
    /// defines.
    ///
    /// # Returns
    ///
    /// The same page that all pairs of the map would give on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::AggregatorMapNotFinal`] if the map isn't final.
    /// * [`DbError::CorruptedDbState`] if what is stored isn't `result`.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`check_answerable`]'s errors.
    /// * [`sqlx::query::QueryAs::fetch_optional`]'s errors.
    /// * [`narrow_pairs`]'s errors.
    async fn answer_from_map_outcome(
        &self,
        job_id: JobId,
        position: u16,
        result: MapResult,
        query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, DbError> {
        const OUTCOME_QUERY: &str = formatcp!(
            "SELECT `is_final`, `int_value`, `state` FROM `{table}` WHERE `job_id` = ? AND `idx` \
             = ?;",
            table = AGGREGATORS_TABLE_NAME,
        );

        check_answerable(job_id, position, result, query)?;
        let row: Option<(bool, Option<i64>, Option<Vec<u8>>)> = sqlx::query_as(OUTCOME_QUERY)
            .bind(job_id)
            .bind(position)
            .fetch_optional(&self.pool)
            .await?;
        let Some((true, int_value, state)) = row else {
            return Err(DbError::AggregatorMapNotFinal { job_id, position });
        };
        let (pairs, num_keys) = match (result, int_value, state) {
            (MapResult::KeyCount, Some(num_keys), None) => {
                (Some(Vec::new()), Some(num_keys.unsigned_abs()))
            }
            (MapResult::Top { .. }, None, Some(state)) => (pairs_from_bytes(&state), None),
            _ => (None, None),
        };
        let pairs = pairs.ok_or_else(|| {
            DbError::CorruptedDbState(format!(
                "aggregator {position} of those that job `{job_id}` defines didn't leave behind \
                 {result:?}"
            ))
        })?;
        Ok(AggregatorMapPage::collect(
            query,
            narrow_pairs(job_id, position, query, pairs)?,
            num_keys.filter(|_| query.with_num_keys),
        ))
    }

    /// Reads the pairs of a map that [`AggregatorMapPage::collect`] needs to answer `query`.
    /// `position` is that of its aggregator among those that `job_id` defines.
    ///
    /// # Returns
    ///
    /// The pairs, in the order of `query`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::QueryAs::fetch_all`]'s errors.
    /// * [`parse_pair`]'s errors.
    async fn read_map_pairs(
        connection: &mut MySqlConnection,
        job_id: JobId,
        position: u16,
        query: &AggregatorMapQuery,
    ) -> Result<Vec<(Vec<u8>, i128)>, DbError> {
        /// Enough for a page of the longest keys.
        const FIRST_NUM_ROWS: usize = 2_048;
        const MIN_NUM_ROWS: usize = 256;
        const MAX_NUM_ROWS: usize = 16_384;

        const PREFIX: &str = formatcp!(
            "SELECT `k`, CAST(SUM(`n`) AS CHAR) FROM `{table}` WHERE `job_id` = ? AND `idx` = ?",
            table = UNIQUE_COUNTS_TABLE_NAME,
        );
        const VALUE_ORDER_QUERY: &str =
            formatcp!("{PREFIX} GROUP BY `k` ORDER BY SUM(`n`) DESC, `k` LIMIT ?;");
        const FIRST_KEYS_QUERY: &str = formatcp!("{PREFIX} GROUP BY `k` ORDER BY `k` LIMIT ?;");
        const NEXT_KEYS_QUERY: &str =
            formatcp!("{PREFIX} AND `k` > ? GROUP BY `k` ORDER BY `k` LIMIT ?;");

        let num_pairs_to_read = query.num_pairs_to_read();
        let (statement, mut num_rows) = match query.order {
            PairOrder::ValueDescending => (VALUE_ORDER_QUERY, num_pairs_to_read),
            PairOrder::KeyAscending => (FIRST_KEYS_QUERY, FIRST_NUM_ROWS.min(num_pairs_to_read)),
        };
        let mut after_key = query.after_key.clone();
        let mut pairs: Vec<(Vec<u8>, i128)> = Vec::new();
        let mut size = 0;
        loop {
            let mut statement = sqlx::query_as::<_, (Vec<u8>, String)>(
                after_key.as_ref().map_or(statement, |_| NEXT_KEYS_QUERY),
            )
            .persistent(false)
            .bind(job_id)
            .bind(position);
            if let Some(after_key) = after_key.take() {
                statement = statement.bind(after_key);
            }
            let rows = statement
                .bind(num_rows as u64)
                .fetch_all(&mut *connection)
                .await?;
            let is_last = rows.len() < num_rows;
            for row in rows {
                size += row.0.len() + PAGE_PAIR_OVERHEAD;
                pairs.push(parse_pair(row)?);
            }
            if is_last || pairs.len() >= num_pairs_to_read || size > MAX_PAGE_SIZE {
                return Ok(pairs);
            }
            let average_size = size / pairs.len();
            num_rows = ((MAX_PAGE_SIZE - size) / average_size + 1)
                .clamp(MIN_NUM_ROWS, MAX_NUM_ROWS)
                .min(num_pairs_to_read - pairs.len());
            after_key = pairs.last().map(|(key, _)| key.clone());
        }
    }
}

#[async_trait]
impl ExternalJobOrchestration for MariaDbStorageConnector {
    async fn register(
        &self,
        job_id: JobId,
        resource_group_id: ResourceGroupId,
        compressed_job_submission: &ValidatedCompressedJobSubmission,
    ) -> Result<(), DbError> {
        if !compressed_job_submission.map_positions().is_empty() {
            return self
                .insert_job_with_maps(job_id, resource_group_id, compressed_job_submission)
                .await;
        }
        let mut connection = self.pool.acquire().await?;
        self.insert_job_with_fence(
            &mut connection,
            job_id,
            resource_group_id,
            compressed_job_submission,
        )
        .await
    }

    async fn get_state(&self, job_id: JobId) -> Result<JobState, DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `state` FROM `{table}` WHERE `id` = ?;",
            table = JOBS_TABLE_NAME,
        );

        let row: Option<(JobState,)> = sqlx::query_as(QUERY)
            .bind(job_id)
            .fetch_optional(&self.pool)
            .await?;

        let (state,) = row.ok_or(DbError::JobNotFound(job_id))?;
        Ok(state)
    }

    async fn get_state_and_parent(
        &self,
        job_id: JobId,
    ) -> Result<(JobState, Option<JobId>), DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `state`, `parent_id` FROM `{table}` WHERE `id` = ?;",
            table = JOBS_TABLE_NAME,
        );

        sqlx::query_as::<_, (JobState, Option<JobId>)>(QUERY)
            .bind(job_id)
            .fetch_optional(&self.pool)
            .await?
            .ok_or(DbError::JobNotFound(job_id))
    }

    async fn get_outputs(&self, job_id: JobId) -> Result<Vec<TaskOutput>, DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `state`, `continuation_id`, IF(`continuation_id` IS NULL, \
             `serialized_job_outputs`, NULL) FROM `{table}` WHERE `id` = ?;",
            table = JOBS_TABLE_NAME,
        );

        let mut result_job_id = job_id;
        let serialized_outputs = loop {
            let Some((state, continuation_id, serialized_outputs)) =
                sqlx::query_as::<_, (JobState, Option<JobId>, Option<Vec<u8>>)>(QUERY)
                    .bind(result_job_id)
                    .fetch_optional(&self.pool)
                    .await?
            else {
                return Err(DbError::JobNotFound(job_id));
            };

            if state != JobState::Succeeded {
                return Err(DbError::UnexpectedJobState {
                    current: state,
                    expected: ExpectedStates(vec![JobState::Succeeded]),
                });
            }
            let Some(continuation_id) = continuation_id else {
                break serialized_outputs;
            };
            if continuation_id.get() <= result_job_id.get() {
                return Err(DbError::CorruptedDbState(format!(
                    "job `{result_job_id}` has the continuation `{continuation_id}`, whose ID is \
                     not above its own"
                )));
            }
            result_job_id = continuation_id;
        };

        deserialize_outputs(result_job_id, serialized_outputs)
    }

    async fn get_aggregator_state(
        &self,
        job_id: JobId,
    ) -> Result<Option<JobAggregatorState>, DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `state`, `serialized_aggregator_state` FROM `{table}` WHERE `id` = ?;",
            table = JOBS_TABLE_NAME,
        );

        let Some((state, serialized_aggregator_state)) =
            sqlx::query_as::<_, (JobState, Option<Vec<u8>>)>(QUERY)
                .bind(job_id)
                .fetch_optional(&self.pool)
                .await?
        else {
            return Err(DbError::JobNotFound(job_id));
        };

        if state != JobState::Succeeded {
            return Err(DbError::UnexpectedJobState {
                current: state,
                expected: ExpectedStates(vec![JobState::Succeeded]),
            });
        }

        serialized_aggregator_state
            .as_deref()
            .map(deserialize_aggregator_state)
            .transpose()
    }

    async fn get_aggregator_map(
        &self,
        job_id: JobId,
        position: u16,
        result: MapResult,
        query: &AggregatorMapQuery,
    ) -> Result<AggregatorMapPage, DbError> {
        const IS_FINAL_QUERY: &str = formatcp!(
            "SELECT `is_final` FROM `{table}` WHERE `job_id` = ? AND `idx` = ?;",
            table = AGGREGATORS_TABLE_NAME,
        );
        const SET_REPEATABLE_READ: &str = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ";

        if result != MapResult::AllPairs {
            return self
                .answer_from_map_outcome(job_id, position, result, query)
                .await;
        }
        // The cleaner hides a map before it deletes the first pair, so a transaction that sees the
        // map as final has a snapshot with all pairs, if it keeps the same one for all queries.
        let mut connection = self.map_query_permits.acquire_to_read(&self.pool).await?;
        sqlx::query(SET_REPEATABLE_READ).execute(&mut *connection).await?;
        let mut tx = connection.begin().await?;
        let is_final: Option<bool> = sqlx::query_scalar(IS_FINAL_QUERY)
            .bind(job_id)
            .bind(position)
            .fetch_optional(&mut *tx)
            .await?;
        if is_final != Some(true) {
            tx.rollback().await?;
            connection.release();
            return Err(DbError::AggregatorMapNotFinal { job_id, position });
        }
        let num_keys = if query.with_num_keys {
            Some(count_map_keys(&mut tx, job_id, position).await?)
        } else {
            None
        };
        let pairs = Self::read_map_pairs(&mut tx, job_id, position, query).await?;
        tx.commit().await?;
        connection.release();
        Ok(AggregatorMapPage::collect(
            query,
            narrow_pairs(job_id, position, query, pairs)?,
            num_keys,
        ))
    }

    async fn get_child_ids(&self, job_id: JobId) -> Result<Vec<JobId>, DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `id` FROM `{table}` WHERE `parent_id` = ? ORDER BY `id`;",
            table = JOBS_TABLE_NAME,
        );

        let child_ids: Vec<JobId> = sqlx::query_scalar(QUERY)
            .bind(job_id)
            .fetch_all(&self.pool)
            .await?;
        if child_ids.is_empty() {
            self.get_state(job_id).await?;
        }
        Ok(child_ids)
    }

    async fn get_error(&self, job_id: JobId) -> Result<String, DbError> {
        const QUERY: &str = formatcp!(
            "SELECT `state`, `error_message` FROM `{table}` WHERE `id` = ?;",
            table = JOBS_TABLE_NAME,
        );

        let Some((state, error_message)) = sqlx::query_as::<_, (JobState, Option<String>)>(QUERY)
            .bind(job_id)
            .fetch_optional(&self.pool)
            .await?
        else {
            return Err(DbError::JobNotFound(job_id));
        };

        if state != JobState::Failed {
            return Err(DbError::UnexpectedJobState {
                current: state,
                expected: ExpectedStates(vec![JobState::Failed]),
            });
        }

        let message = error_message.ok_or_else(|| {
            DbError::CorruptedDbState(format!("job `{job_id}` failed but has no error message"))
        })?;
        Ok(message)
    }
}

#[async_trait]
impl InternalJobOrchestration for MariaDbStorageConnector {
    type BoundTreeTransition = BoundTreeTransition;
    type OpenRootCreation = OpenRootCreation;
    type OpenTreeTransition = OpenTreeTransition;
    type PendingRootCreation = PendingRootCreation;
    type PreparedTreeTransition = PreparedTreeTransition;

    fn prepare_tree_transition(
        &self,
        transition: TreeTransition,
    ) -> Result<PreparedTreeTransition, DbError> {
        PreparedTreeTransition::new(
            transition,
            self.max_statement_payload,
            self.max_row_payload,
            self.payload_transport,
        )
    }

    fn bind_tree_transition(
        &self,
        prepared: PreparedTreeTransition,
        child_ids: &[JobId],
    ) -> Result<BoundTreeTransition, DbError> {
        prepared.bind_child_ids(child_ids)
    }

    async fn open_tree_transition(
        &self,
        bound: BoundTreeTransition,
    ) -> Result<OpenTreeTransition, DbError> {
        self.open_bound_tree_transition(bound).await
    }

    async fn write_tree_transition(&self, open: OpenTreeTransition) -> Result<(), DbError> {
        self.write_open_tree_transition(open).await
    }

    async fn open_root_creation(
        &self,
        insertion: RootJobInsertion,
    ) -> Result<SubmissionLookup<PendingRootCreation>, DbError> {
        self.open_root_creation_transaction(insertion).await
    }

    fn defer_root_creation(&self, insertion: RootJobInsertion) -> PendingRootCreation {
        PendingRootCreation::Deferred(insertion)
    }

    async fn start_root_creation(
        &self,
        pending: PendingRootCreation,
    ) -> Result<StartedRootCreation<OpenRootCreation>, DbError> {
        self.start_pending_root_creation(pending).await
    }

    async fn finish_root_creation(&self, open: OpenRootCreation) -> Result<(), DbError> {
        self.finish_open_root_creation(open).await
    }

    fn max_statement_payload(&self) -> u64 {
        self.max_statement_payload
    }

    async fn compute_map_outcome(
        &self,
        job_id: JobId,
        position: u16,
        result: MapResult,
    ) -> Result<Outcome, DbError> {
        let mut connection = self.map_query_permits.acquire_to_compute(&self.pool).await?;
        let outcome = match result {
            MapResult::AllPairs => {
                return Err(DbError::CorruptedDbState(format!(
                    "aggregator {position} of those that job `{job_id}` defines leaves behind all \
                     pairs"
                )));
            }
            MapResult::KeyCount => {
                Outcome::KeyCount(count_map_keys(&mut connection, job_id, position).await?)
            }
            MapResult::Top { n, by } => {
                let n = n.get();
                let query = AggregatorMapQuery {
                    order: by,
                    limit: Some(n),
                    after_key: None,
                    with_num_keys: false,
                };
                let mut pairs =
                    Self::read_map_pairs(&mut connection, job_id, position, &query).await?;
                pairs.truncate(stored_pairs(usize::try_from(n).unwrap_or(usize::MAX), by));
                Outcome::Top(pairs)
            }
        };
        connection.release();
        crate::test_hooks::step("outcome:computed");
        Ok(outcome)
    }

    fn max_row_payload(&self) -> u64 {
        self.max_row_payload
    }

    async fn ensure_resource_group_exists(
        &self,
        resource_group_id: ResourceGroupId,
    ) -> Result<(), DbError> {
        self.known_resource_groups
            .ensure_exists(&self.pool, resource_group_id)
            .await
    }

    async fn delete_expired_terminated_jobs(
        &self,
        expire_after_sec: u64,
    ) -> Result<Vec<JobId>, DbError> {
        const DELETE_BATCH_SIZE: usize = 1000;

        const SELECT_CANDIDATES_QUERY: &str = formatcp!(
            "SELECT `job`.`id` FROM `{table}` `job` LEFT JOIN `{table}` `root` ON `root`.`id` = \
             `job`.`root_id` WHERE `job`.`state` IN \
             ('{succeeded_state}','{failed_state}','{cancelled_state}') AND `job`.`ended_at` < \
             NOW() - INTERVAL ? SECOND AND (`root`.`id` IS NULL OR (`root`.`state` IN \
             ('{succeeded_state}','{failed_state}','{cancelled_state}') AND `root`.`ended_at` < \
             NOW() - INTERVAL ? SECOND)) LIMIT {DELETE_BATCH_SIZE};",
            table = JOBS_TABLE_NAME,
            succeeded_state = JobState::Succeeded.as_str(),
            failed_state = JobState::Failed.as_str(),
            cancelled_state = JobState::Cancelled.as_str(),
        );

        // The maps' pairs are left for the cleaner, which finds that their jobs are gone.
        const DELETE_AGGREGATORS_PREFIX: &str = formatcp!(
            "DELETE FROM `{table}` WHERE `job_id` IN ",
            table = AGGREGATORS_TABLE_NAME,
        );

        run_read_committed_tx(self.pool.clone(), async |connection| {
            let mut deleted_job_ids: Vec<JobId> = Vec::new();
            let mut tx = connection.begin().await?;
            self.check_fence(&mut tx).await?;

            loop {
                let candidate_ids: Vec<JobId> = sqlx::query_scalar(SELECT_CANDIDATES_QUERY)
                    .bind(expire_after_sec)
                    .bind(expire_after_sec)
                    .fetch_all(&mut *tx)
                    .await?;

                if candidate_ids.is_empty() {
                    break;
                }

                let candidate_count = candidate_ids.len();
                let placeholders = std::iter::repeat_n("?", candidate_count)
                    .collect::<Vec<_>>()
                    .join(",");
                let delete_stmt = format!(
                    "DELETE FROM `{table}` WHERE `id` IN ({placeholders}) AND `state` IN \
                     ('{succeeded_state}','{failed_state}','{cancelled_state}');",
                    table = JOBS_TABLE_NAME,
                    succeeded_state = JobState::Succeeded.as_str(),
                    failed_state = JobState::Failed.as_str(),
                    cancelled_state = JobState::Cancelled.as_str(),
                );
                let mut delete_query = sqlx::query(&delete_stmt);
                for job_id in &candidate_ids {
                    delete_query = delete_query.bind(job_id);
                }
                let rows_affected = delete_query.execute(&mut *tx).await?.rows_affected();

                if rows_affected != candidate_count as u64 {
                    return Err(DbError::CorruptedDbState(format!(
                        "expected to delete {candidate_count} rows but only {rows_affected} rows \
                         deleted"
                    )));
                }

                let delete_aggregators_stmt = format!("{DELETE_AGGREGATORS_PREFIX}({placeholders});");
                let mut delete_aggregators_query = sqlx::query(&delete_aggregators_stmt);
                for job_id in &candidate_ids {
                    delete_aggregators_query = delete_aggregators_query.bind(job_id);
                }
                delete_aggregators_query.execute(&mut *tx).await?;

                deleted_job_ids.extend(candidate_ids);

                if candidate_count < DELETE_BATCH_SIZE {
                    break;
                }
            }

            tx.commit().await?;
            Ok(deleted_job_ids)
        })
        .await
    }

    async fn get_recoverable_jobs(&self) -> Result<Vec<RecoverableJobContext>, DbError> {
        const SELECT_QUERY: &str = formatcp!(
            "SELECT `id`, `resource_group_id`, `state`, `compressed_serialized_task_graph`, \
             `compressed_serialized_job_inputs`, `payload`, `serialized_job_outputs`, \
             `serialized_aggregator_state`, `parent_id`, `root_id`, `depth`, `continuation_id` \
             FROM `{table}` WHERE `state` IN \
             ('{ready_state}','{running_state}','{blocking_on_children_state}','\
             {commit_ready_state}','{cleanup_ready_state}');",
            table = JOBS_TABLE_NAME,
            ready_state = JobState::Ready.as_str(),
            running_state = JobState::Running.as_str(),
            blocking_on_children_state = JobState::BlockingOnChildren.as_str(),
            commit_ready_state = JobState::CommitReady.as_str(),
            cleanup_ready_state = JobState::CleanupReady.as_str(),
        );

        sqlx::query_as::<_, RecoverableJobRowProjection>(SELECT_QUERY)
            .fetch_all(&self.pool)
            .await?
            .into_iter()
            .map(RecoverableJobContext::try_from)
            .collect()
    }

    async fn count_children_by_state(
        &self,
        parent_ids: &[JobId],
    ) -> Result<HashMap<JobId, Vec<ChildStateCount>>, DbError> {
        const QUERY_PREFIX: &str = formatcp!(
            "SELECT `parent_id`, `state`, COUNT(*) AS `num_children` FROM `{table}` WHERE \
             `parent_id` IN (",
            table = JOBS_TABLE_NAME,
        );

        let mut unique_parent_ids = parent_ids.to_vec();
        unique_parent_ids.sort_unstable_by_key(JobId::get);
        unique_parent_ids.dedup();

        let mut child_state_counts: HashMap<JobId, Vec<ChildStateCount>> = HashMap::new();
        for parent_id_chunk in unique_parent_ids.chunks(IN_LIST_MAX_IDS) {
            let mut query_builder = QueryBuilder::<MySql>::new(QUERY_PREFIX);
            let mut separated_parent_ids = query_builder.separated(",");
            for parent_id in parent_id_chunk {
                separated_parent_ids.push_bind(parent_id);
            }
            query_builder.push(") GROUP BY `parent_id`, `state`;");
            // A prepared statement that the database first planned against a small table can run
            // the same query many times slower.
            let rows = query_builder
                .build_query_as::<ChildStateCountRowProjection>()
                .persistent(false)
                .fetch_all(&self.pool)
                .await?;
            for row in rows {
                child_state_counts
                    .entry(row.parent_id)
                    .or_default()
                    .push(ChildStateCount::try_from(row)?);
            }
        }
        Ok(child_state_counts)
    }

    async fn get_succeeded_descendant_contributions(
        &self,
        ancestor_ids: &[JobId],
    ) -> Result<Vec<StoredContribution>, DbError> {
        const QUERY_PREFIX: &str = formatcp!(
            "SELECT `id`, `serialized_aggregator_state` FROM `{table}` WHERE `state` = \
             '{succeeded_state}' AND `parent_id` IN (",
            table = JOBS_TABLE_NAME,
            succeeded_state = JobState::Succeeded.as_str(),
        );

        let mut contributions = Vec::new();
        let mut parent_ids = ancestor_ids.to_vec();
        for _ in 0..MAX_DEPTH {
            let mut child_ids = Vec::new();
            for parent_id_chunk in parent_ids.chunks(IN_LIST_MAX_IDS) {
                let mut query_builder = QueryBuilder::<MySql>::new(QUERY_PREFIX);
                let mut separated_parent_ids = query_builder.separated(",");
                for parent_id in parent_id_chunk {
                    separated_parent_ids.push_bind(parent_id);
                }
                query_builder.push(");");
                let rows = query_builder
                    .build_query_as::<(JobId, Option<Vec<u8>>)>()
                    .persistent(false)
                    .fetch_all(&self.pool)
                    .await?;
                for (child_id, serialized_aggregator_state) in rows {
                    let serialized_aggregator_state =
                        serialized_aggregator_state.ok_or_else(|| {
                            DbError::CorruptedDbState(format!(
                                "job `{child_id}` has succeeded without an aggregator state"
                            ))
                        })?;
                    child_ids.push(child_id);
                    contributions.extend(
                        deserialize_aggregator_state(&serialized_aggregator_state)?.contributions,
                    );
                }
            }
            if child_ids.is_empty() {
                break;
            }
            parent_ids = child_ids;
        }
        Ok(contributions)
    }

    async fn get_child_results(&self, parent_id: JobId) -> Result<Vec<ChildResult>, DbError> {
        const COLUMNS: &str = formatcp!(
            "SELECT `id`, `state`, `continuation_id`, IF(`state` = '{succeeded_state}' AND \
             `continuation_id` IS NULL, `serialized_job_outputs`, NULL) FROM `{table}`",
            table = JOBS_TABLE_NAME,
            succeeded_state = JobState::Succeeded.as_str(),
        );
        const CHILDREN_QUERY: &str = formatcp!(
            "{COLUMNS} FORCE INDEX (`job_parent`) WHERE `parent_id` = ? ORDER BY `id`;"
        );
        const CONTINUATIONS_QUERY_PREFIX: &str =
            formatcp!("{COLUMNS} FORCE INDEX (PRIMARY) WHERE `id` IN (");

        type Row = (JobId, JobState, Option<JobId>, Option<Vec<u8>>);

        let mut results = Vec::new();
        // The child whose result is that of each job of the next query.
        let mut awaited: HashMap<JobId, usize> = HashMap::new();
        let mut rows = sqlx::query_as::<_, Row>(CHILDREN_QUERY)
            .bind(parent_id)
            .fetch(&self.pool);
        while let Some((job_id, state, continuation_id, serialized_outputs)) =
            rows.try_next().await?
        {
            let mut result = ChildResult {
                job_id,
                outputs: None,
            };
            if state == JobState::Succeeded {
                if let Some(continuation_id) = continuation_id {
                    awaited.insert(continuation_id, results.len());
                } else {
                    result.outputs = Some(deserialize_outputs(job_id, serialized_outputs)?);
                }
            }
            results.push(result);
        }
        drop(rows);

        for _ in 0..MAX_DEPTH {
            let job_ids: Vec<JobId> = awaited.keys().copied().collect();
            let mut awaited_next = HashMap::new();
            for job_id_chunk in job_ids.chunks(IN_LIST_MAX_IDS) {
                let mut query_builder = QueryBuilder::<MySql>::new(CONTINUATIONS_QUERY_PREFIX);
                let mut separated_job_ids = query_builder.separated(",");
                for job_id in job_id_chunk {
                    separated_job_ids.push_bind(job_id);
                }
                query_builder.push(");");
                let mut rows = query_builder
                    .build_query_as::<Row>()
                    .persistent(false)
                    .fetch(&self.pool);
                while let Some((job_id, state, continuation_id, serialized_outputs)) =
                    rows.try_next().await?
                {
                    if state != JobState::Succeeded {
                        return Err(DbError::CorruptedDbState(format!(
                            "job `{job_id}` is {state}, but the job that it continues has \
                             succeeded"
                        )));
                    }
                    let Some(index) = awaited.remove(&job_id) else {
                        continue;
                    };
                    if let Some(continuation_id) = continuation_id {
                        awaited_next.insert(continuation_id, index);
                    } else {
                        results[index].outputs =
                            Some(deserialize_outputs(job_id, serialized_outputs)?);
                    }
                }
            }
            if let Some(job_id) = awaited.keys().next() {
                return Err(DbError::CorruptedDbState(format!(
                    "job `{job_id}` is missing, but the job that it continues has succeeded"
                )));
            }
            awaited = awaited_next;
            if awaited.is_empty() {
                break;
            }
        }
        if let Some(job_id) = awaited.keys().next() {
            return Err(DbError::CorruptedDbState(format!(
                "job `{job_id}` ends a chain of continuations of more than {MAX_DEPTH} jobs"
            )));
        }
        Ok(results)
    }
}

/// # Returns
///
/// The statements that insert the rows of the aggregators of maps of each job in `jobs`, whose
/// positions among the aggregators that the job defines come with it.
pub(super) fn map_aggregator_insertions(
    jobs: &[(JobId, &[u16])],
) -> Vec<QueryBuilder<'static, MySql>> {
    const MAX_ROWS_PER_STATEMENT: usize = 5_000;
    const INSERT_PREFIX: &str = formatcp!(
        "INSERT INTO `{table}` (`job_id`, `idx`, `operation`, `value_type`, `is_final`) ",
        table = AGGREGATORS_TABLE_NAME,
    );

    let rows: Vec<_> = jobs
        .iter()
        .flat_map(|(job_id, positions)| positions.iter().map(|position| (*job_id, *position)))
        .collect();
    rows.chunks(MAX_ROWS_PER_STATEMENT)
        .map(|chunk| {
            let mut query_builder = QueryBuilder::<MySql>::new(INSERT_PREFIX);
            query_builder.push_values(chunk, |mut row, (job_id, position)| {
                row.push_bind(*job_id)
                    .push_bind(*position)
                    .push("'map_sum'")
                    .push("'int64'")
                    .push("FALSE");
            });
            query_builder.push(";");
            query_builder
        })
        .collect()
}

/// Makes the maps of `job_id` final whose aggregators have the given `positions` among those that
/// the job defines.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if one of the aggregators has no row.
///
/// ## Forwarded from calls
///
/// * [`ManualTransaction::execute_prepared`]'s errors.
pub(super) async fn make_maps_final(
    transaction: &mut ManualTransaction,
    job_id: JobId,
    positions: &[u16],
) -> Result<(), DbError> {
    const UPDATE_PREFIX: &str = formatcp!(
        "UPDATE `{table}` SET `is_final` = TRUE WHERE `job_id` = ",
        table = AGGREGATORS_TABLE_NAME,
    );

    let mut query_builder = QueryBuilder::<MySql>::new(UPDATE_PREFIX);
    query_builder.push_bind(job_id).push(" AND `idx` IN (");
    let mut separated_positions = query_builder.separated(",");
    for position in positions {
        separated_positions.push_bind(position);
    }
    query_builder.push(");");
    let num_matched_rows = transaction
        .execute_prepared(StatementKind::UpdateAggregators, query_builder.build())
        .await?
        .rows_affected();
    if num_matched_rows != positions.len() as u64 {
        return Err(DbError::CorruptedDbState(format!(
            "job `{job_id}` has rows for only {num_matched_rows} of its {} aggregators of maps",
            positions.len()
        )));
    }
    Ok(())
}

/// Stores `outcome`, what a map leaves behind instead of its pairs. `position` is that of its
/// aggregator among those that `job_id` defines.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if the aggregator has no row, or if there are more keys than fit
///   in [`i64`].
///
/// ## Forwarded from calls
///
/// * [`ManualTransaction::execute_prepared`]'s errors.
pub(super) async fn store_map_outcome(
    transaction: &mut ManualTransaction,
    job_id: JobId,
    position: u16,
    outcome: &Outcome,
) -> Result<(), DbError> {
    const UPDATE_QUERY: &str = formatcp!(
        "UPDATE `{table}` SET `int_value` = ?, `state` = ? WHERE `job_id` = ? AND `idx` = ?;",
        table = AGGREGATORS_TABLE_NAME,
    );

    let (int_value, state) = match outcome {
        Outcome::KeyCount(num_keys) => {
            let num_keys = i64::try_from(*num_keys).map_err(|_| {
                DbError::CorruptedDbState(format!("a map of job `{job_id}` has {num_keys} keys"))
            })?;
            (Some(num_keys), None)
        }
        Outcome::Top(pairs) => (None, Some(pairs_to_bytes(pairs))),
    };
    let num_matched_rows = transaction
        .execute_prepared(
            StatementKind::UpdateAggregators,
            sqlx::query(UPDATE_QUERY)
                .bind(int_value)
                .bind(state)
                .bind(job_id)
                .bind(position),
        )
        .await?
        .rows_affected();
    if num_matched_rows != 1 {
        return Err(DbError::CorruptedDbState(format!(
            "job `{job_id}` has no row for its aggregator of maps {position}"
        )));
    }
    Ok(())
}

/// # Returns
///
/// The number of different keys among the stored pairs of a map on success. `position` is that of
/// its aggregator among those that `job_id` defines.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
async fn count_map_keys(
    connection: &mut MySqlConnection,
    job_id: JobId,
    position: u16,
) -> Result<u64, DbError> {
    const NUM_KEYS_QUERY: &str = formatcp!(
        "SELECT COUNT(*) FROM (SELECT `k` FROM `{table}` WHERE `job_id` = ? AND `idx` = ? GROUP BY \
         `k`) `keys`;",
        table = UNIQUE_COUNTS_TABLE_NAME,
    );

    let num_keys: i64 = sqlx::query_scalar(NUM_KEYS_QUERY)
        .persistent(false)
        .bind(job_id)
        .bind(position)
        .fetch_one(connection)
        .await?;
    Ok(num_keys.unsigned_abs())
}

/// Checks that `result`, what a map leaves behind instead of its pairs, answers `query` whatever
/// the map has.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::AggregatorMapUnanswerable`] if it doesn't.
fn check_answerable(
    job_id: JobId,
    position: u16,
    result: MapResult,
    query: &AggregatorMapQuery,
) -> Result<(), DbError> {
    let reason = match result {
        MapResult::AllPairs => return Ok(()),
        MapResult::KeyCount if query.limit != Some(0) => {
            "only the number of keys is stored, so the limit must be 0"
        }
        MapResult::KeyCount => return Ok(()),
        MapResult::Top { .. } if query.with_num_keys => "the number of keys isn't stored",
        MapResult::Top { by, .. } if query.order != by => "the pairs are stored in another order",
        MapResult::Top { .. } if query.after_key.is_some() => {
            "the pairs can only be read from the first one on"
        }
        MapResult::Top { n, .. } if query.limit.is_none_or(|limit| limit > n.get()) => {
            "the limit must be set and at most the stored number of pairs"
        }
        MapResult::Top { .. } => return Ok(()),
    };
    Err(DbError::AggregatorMapUnanswerable {
        job_id,
        position,
        result,
        reason,
    })
}

/// # Returns
///
/// The pair of `key` and `sum`, a decimal number, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if `sum` isn't a number.
fn parse_pair((key, sum): (Vec<u8>, String)) -> Result<(Vec<u8>, i128), DbError> {
    let sum = sum
        .parse()
        .map_err(|_| DbError::CorruptedDbState(format!("the sum `{sum}` of a map is no number")))?;
    Ok((key, sum))
}

/// # Returns
///
/// `pairs`, those read for `query`, with sums of 64 bits on success. Pairs beyond the limit of
/// `query` only tell that there are more, so their sums become 0.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::AggregatorMapOverflow`] if a sum doesn't fit in [`i64`]. The contributions of each
///   job fit, but not always those of several jobs of a tree together.
fn narrow_pairs(
    job_id: JobId,
    position: u16,
    query: &AggregatorMapQuery,
    pairs: Vec<(Vec<u8>, i128)>,
) -> Result<Vec<(Vec<u8>, i64)>, DbError> {
    (0_u64..)
        .zip(pairs)
        .map(|(index, (key, sum))| -> Result<(Vec<u8>, i64), DbError> {
            if query.limit.is_some_and(|limit| index >= limit) {
                return Ok((key, 0));
            }
            let sum = i64::try_from(sum)
                .map_err(|_| DbError::AggregatorMapOverflow { job_id, position })?;
            Ok((key, sum))
        })
        .collect()
}

/// A raw row of the number of child rows of one job in one state.
#[derive(sqlx::FromRow)]
struct ChildStateCountRowProjection {
    parent_id: JobId,
    state: JobState,
    num_children: i64,
}

impl TryFrom<ChildStateCountRowProjection> for ChildStateCount {
    type Error = DbError;

    fn try_from(row: ChildStateCountRowProjection) -> Result<Self, Self::Error> {
        let num_children = u64::try_from(row.num_children).map_err(|_| {
            DbError::CorruptedDbState(format!(
                "job `{}` has a negative number of child rows: {}",
                row.parent_id, row.num_children
            ))
        })?;
        Ok(Self {
            state: row.state,
            num_children,
        })
    }
}

/// A raw row selected from the job table representing a recoverable job, whose task graph and
/// inputs are in its merged payload if it has one, and in their own columns otherwise.
#[derive(sqlx::FromRow)]
struct RecoverableJobRowProjection {
    id: JobId,
    resource_group_id: ResourceGroupId,
    state: JobState,
    compressed_serialized_task_graph: Vec<u8>,
    compressed_serialized_job_inputs: Vec<u8>,
    payload: Option<Vec<u8>>,
    serialized_job_outputs: Option<Vec<u8>>,
    serialized_aggregator_state: Option<Vec<u8>>,
    parent_id: Option<JobId>,
    root_id: Option<JobId>,
    depth: DepthColumn,
    continuation_id: Option<JobId>,
}

impl TryFrom<RecoverableJobRowProjection> for RecoverableJobContext {
    type Error = DbError;

    /// Converts a [`RecoverableJobRowProjection`] into [`RecoverableJobContext`].
    ///
    /// # Returns
    ///
    /// The context of the recoverable job on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if the row has only one of a parent and a root.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`RecoverableJobContext::create`]'s errors.
    /// * [`deserialize_aggregator_state`]'s errors.
    /// * [`split_merged_payload`]'s errors, as [`DbError::CorruptedDbState`].
    /// * [`ValidatedJobSubmission::create`]'s errors, as [`DbError::CorruptedDbState`].
    /// * [`SerializedTaskOutputs::deserialize_from_raw`]'s errors, as
    ///   [`DbError::ValueDeserializationFailure`].
    fn try_from(row: RecoverableJobRowProjection) -> Result<Self, Self::Error> {
        let job_id = row.id;
        let corrupted = |what: &str| DbError::CorruptedDbState(format!("job `{job_id}` {what}"));
        let lineage = match (row.parent_id, row.root_id) {
            (None, None) => None,
            (Some(parent_id), Some(root_id)) => Some(JobLineage { parent_id, root_id }),
            (Some(parent_id), None) => {
                return Err(corrupted(&format!(
                    "has the parent `{parent_id}` but no root"
                )));
            }
            (None, Some(root_id)) => {
                return Err(corrupted(&format!(
                    "has the root `{root_id}` but no parent"
                )));
            }
        };
        let compressed_job_submission = match row.payload {
            Some(payload) => split_merged_payload(payload)
                .map_err(|e| DbError::CorruptedDbState(format!("job `{job_id}`: {e}")))?,
            None => CompressedJobSubmission {
                compressed_serialized_task_graph: row.compressed_serialized_task_graph,
                compressed_serialized_job_inputs: row.compressed_serialized_job_inputs,
            },
        };
        let submission = ValidatedJobSubmission::create(compressed_job_submission)
            .map_err(|e| DbError::CorruptedDbState(e.to_string()))?;
        let outputs = row
            .serialized_job_outputs
            .map(|outputs| {
                SerializedTaskOutputs::deserialize_from_raw(&outputs)
                    .map_err(|e| DbError::ValueDeserializationFailure(Box::new(e)))
            })
            .transpose()?;
        let aggregator_state = row
            .serialized_aggregator_state
            .as_deref()
            .map(deserialize_aggregator_state)
            .transpose()?;
        Self::create(
            job_id,
            row.resource_group_id,
            row.state,
            submission,
            StoredJobResults {
                outputs,
                aggregator_state,
                continuation_id: row.continuation_id,
            },
            lineage,
            u32::from(row.depth),
        )
    }
}

/// # Returns
///
/// The aggregator state stored as `serialized_aggregator_state` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`JobAggregatorState::from_bytes`]'s errors, as [`DbError::ValueDeserializationFailure`].
fn deserialize_aggregator_state(
    serialized_aggregator_state: &[u8],
) -> Result<JobAggregatorState, DbError> {
    JobAggregatorState::from_bytes(serialized_aggregator_state)
        .map_err(|e| DbError::ValueDeserializationFailure(Box::new(e)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU64;

    use spider_core::job::JobState;
    use spider_core::task::TdlContext;
    use spider_core::task::TerminationTaskDescriptor;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::id::SubmissionToken;
    use spider_core::types::io::SerializedTaskOutputs;
    use spider_core::types::io::TaskOutput;

    use super::RecoverableJobRowProjection;
    use crate::db::DbError;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobIdRangeReservation;
    use crate::db::JobLineage;
    use crate::db::MariaDbStorageConnector;
    use crate::db::RecoverableJobContext;
    use crate::db::RecoverableJobParts;
    use crate::db::RecoverableJobState;
    use crate::job_submission::CompressedJobSubmission;
    use crate::job_submission::ValidatedJobSubmission;
    use crate::job_submission::compress_job_inputs;
    use crate::job_submission::compress_task_graph;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::state::test_utils::create_test_incompressible_prepared_child;
    use crate::state::test_utils::create_test_task_graph_input;
    use crate::state::test_utils::create_test_task_graph_with_termination_tasks;

    const JOB_ID: JobId = JobId::from(3);

    /// A recovered job's compressed task graph, its compressed inputs and its parent.
    type RecoveredPayload = (Vec<u8>, Vec<u8>, Option<JobId>);

    fn termination_task(task_func: &str) -> TerminationTaskDescriptor {
        TerminationTaskDescriptor {
            tdl_context: TdlContext {
                package: "test_pkg".to_owned(),
                task_func: task_func.to_owned(),
            },
            execution_policy: None,
        }
    }

    fn outputs() -> Vec<TaskOutput> {
        vec![vec![7u8; 4]]
    }

    /// # Returns
    ///
    /// The row of the job [`JOB_ID`] in `state` under the job 2 at depth 2 in the tree of the job
    /// 1, with [`outputs`], and with a commit task and a cleanup task.
    ///
    /// # Panics
    ///
    /// Panics if the outputs fail to serialize.
    fn row(state: JobState) -> RecoverableJobRowProjection {
        RecoverableJobRowProjection {
            id: JOB_ID,
            resource_group_id: ResourceGroupId::random(),
            state,
            compressed_serialized_task_graph: compress_task_graph(
                &create_test_task_graph_with_termination_tasks(
                    Some(termination_task("commit")),
                    Some(termination_task("cleanup")),
                ),
            ),
            compressed_serialized_job_inputs: compress_job_inputs(&create_test_task_graph_input()),
            payload: None,
            serialized_job_outputs: Some(
                SerializedTaskOutputs::serialize_with_size_hint(&outputs())
                    .expect("the outputs should serialize")
                    .to_raw(),
            ),
            serialized_aggregator_state: None,
            parent_id: Some(JobId::from(2)),
            root_id: Some(JobId::from(1)),
            depth: 2,
            continuation_id: None,
        }
    }

    #[test]
    fn a_row_is_parsed_into_its_lineage_and_the_data_that_its_state_needs() -> anyhow::Result<()> {
        for (description, row, expected_lineage, expected_depth, expected_state) in [
            (
                "a running root",
                RecoverableJobRowProjection {
                    parent_id: None,
                    root_id: None,
                    depth: 0,
                    ..row(JobState::Running)
                },
                None,
                0,
                RecoverableJobState::Running,
            ),
            (
                "a ready root",
                RecoverableJobRowProjection {
                    parent_id: None,
                    root_id: None,
                    serialized_job_outputs: None,
                    depth: 0,
                    ..row(JobState::Ready)
                },
                None,
                0,
                RecoverableJobState::Ready,
            ),
            (
                "a blocking child",
                row(JobState::BlockingOnChildren),
                Some(JobLineage {
                    parent_id: JobId::from(2),
                    root_id: JobId::from(1),
                }),
                2,
                RecoverableJobState::BlockingOnChildren {
                    outputs: outputs(),
                    aggregator_state: None,
                },
            ),
            (
                "a commit-ready child",
                row(JobState::CommitReady),
                Some(JobLineage {
                    parent_id: JobId::from(2),
                    root_id: JobId::from(1),
                }),
                2,
                RecoverableJobState::CommitReady {
                    commit_task: termination_task("commit"),
                    outputs: outputs(),
                    aggregator_state: None,
                },
            ),
        ] {
            let RecoverableJobParts {
                id,
                state,
                lineage,
                depth,
                ..
            } = RecoverableJobContext::try_from(row)?.into_parts();
            assert_eq!(
                (id, lineage, depth, state),
                (JOB_ID, expected_lineage, expected_depth, expected_state),
                "{description}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_row_with_a_merged_payload_is_read_from_it_and_not_from_the_legacy_columns()
    -> anyhow::Result<()> {
        let legacy = row(JobState::Running);
        let submission = ValidatedJobSubmission::create(CompressedJobSubmission {
            compressed_serialized_task_graph: legacy.compressed_serialized_task_graph.clone(),
            compressed_serialized_job_inputs: legacy.compressed_serialized_job_inputs.clone(),
        })?;
        let merged = RecoverableJobRowProjection {
            compressed_serialized_task_graph: Vec::new(),
            compressed_serialized_job_inputs: Vec::new(),
            payload: Some(submission.compressed().merged_payload_pieces().concat()),
            ..row(JobState::Running)
        };

        let legacy = RecoverableJobContext::try_from(legacy)?.into_parts();
        let merged = RecoverableJobContext::try_from(merged)?.into_parts();

        assert_eq!(
            merged.submission.compressed(),
            legacy.submission.compressed()
        );
        assert_eq!(
            (merged.id, merged.state, merged.lineage, merged.depth),
            (legacy.id, legacy.state, legacy.lineage, legacy.depth)
        );
        Ok(())
    }

    #[test]
    fn a_row_with_an_undecodable_merged_payload_is_corrupted_and_named() {
        let graph_len_beyond_end = [1, 6, 0, 0, 0, 0xaa, 0xbb, 0xcc, 0xdd, 0xee];
        for (payload, reason) in [
            (
                vec![1, 0, 0, 0],
                "the merged payload of 4 bytes is shorter than its header",
            ),
            (
                vec![2, 0, 0, 0, 0],
                "the merged payload has the unknown format version 2",
            ),
            (
                graph_len_beyond_end.to_vec(),
                "the merged payload of 10 bytes has a task graph of 6 bytes after its header",
            ),
        ] {
            let error = RecoverableJobContext::try_from(RecoverableJobRowProjection {
                payload: Some(payload),
                ..row(JobState::Running)
            })
            .err();
            let expected_message = format!("job `{JOB_ID}`: {reason}");
            assert!(
                matches!(
                    &error,
                    Some(DbError::CorruptedDbState(message)) if *message == expected_message
                ),
                "expected `{expected_message}`, got {error:?}"
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn recovery_loads_roots_and_children_with_merged_and_legacy_payloads_as_written()
    -> anyhow::Result<()> {
        const INSERT_MERGED: &str = "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
                                     `compressed_serialized_task_graph`, \
                                     `compressed_serialized_job_inputs`, `payload`, \
                                     `submission_token`, `parent_id`, `root_id`, `depth`) VALUES \
                                     (?, ?, 'Running', '', '', ?, ?, ?, ?, ?)";
        const INSERT_LEGACY: &str = "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, \
                                     `compressed_serialized_task_graph`, \
                                     `compressed_serialized_job_inputs`, `parent_id`, `root_id`, \
                                     `depth`) VALUES (?, ?, 'Running', ?, ?, ?, ?, ?)";

        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let range = storage
            .reserve_job_id_range(
                NonZeroU64::new(4).expect("4 is not 0"),
                TEST_LOCK_WAIT_TIMEOUT,
            )
            .await?;
        let ids: Vec<JobId> = (range.first().get()..range.end().get())
            .map(JobId::from)
            .collect();
        let [merged_root, merged_child, legacy_root, legacy_child] = ids.as_slice() else {
            anyhow::bail!("the reservation should hold 4 IDs, got {ids:?}");
        };
        let mut expected = HashMap::new();
        for (index, (job_id, lineage, is_merged)) in [
            (*merged_root, None, true),
            (*merged_child, Some(*merged_root), true),
            (*legacy_root, None, false),
            (*legacy_child, Some(*legacy_root), false),
        ]
        .into_iter()
        .enumerate()
        {
            let prepared =
                create_test_incompressible_prepared_child(10 * u64::try_from(index)? + 1).await;
            let submission = prepared.submission();
            let depth = u16::from(lineage.is_some());
            if is_merged {
                let token = lineage.is_none().then(SubmissionToken::generate);
                sqlx::query(INSERT_MERGED)
                    .bind(job_id)
                    .bind(resource_group_id)
                    .bind(submission.merged_payload_pieces().concat())
                    .bind(token.map(|token| token.as_bytes().to_vec()))
                    .bind(lineage)
                    .bind(lineage)
                    .bind(depth)
                    .execute(&raw_pool)
                    .await?;
            } else {
                sqlx::query(INSERT_LEGACY)
                    .bind(job_id)
                    .bind(resource_group_id)
                    .bind(submission.compressed_serialized_task_graph())
                    .bind(submission.compressed_serialized_job_inputs())
                    .bind(lineage)
                    .bind(lineage)
                    .bind(depth)
                    .execute(&raw_pool)
                    .await?;
            }
            expected.insert(
                job_id,
                (
                    submission.compressed_serialized_task_graph().to_vec(),
                    submission.compressed_serialized_job_inputs().to_vec(),
                    lineage,
                ),
            );
        }

        let recovered: HashMap<JobId, RecoveredPayload> = storage
            .get_recoverable_jobs()
            .await?
            .into_iter()
            .map(|job| {
                let parts = job.into_parts();
                let compressed = parts.submission.compressed();
                (
                    parts.id,
                    (
                        compressed.compressed_serialized_task_graph().to_vec(),
                        compressed.compressed_serialized_job_inputs().to_vec(),
                        parts.lineage.map(|lineage| lineage.parent_id),
                    ),
                )
            })
            .collect();
        assert_eq!(recovered, expected);

        drop(storage);
        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[test]
    fn a_corrupted_row_is_rejected() {
        for (row, expected_message) in [
            (
                RecoverableJobRowProjection {
                    root_id: None,
                    ..row(JobState::Running)
                },
                "has the parent `2` but no root",
            ),
            (
                RecoverableJobRowProjection {
                    parent_id: None,
                    ..row(JobState::Running)
                },
                "has the root `1` but no parent",
            ),
            (
                RecoverableJobRowProjection {
                    serialized_job_outputs: None,
                    ..row(JobState::BlockingOnChildren)
                },
                "blocks on its children without outputs",
            ),
            (
                RecoverableJobRowProjection {
                    serialized_job_outputs: None,
                    ..row(JobState::CommitReady)
                },
                "is commit-ready without outputs",
            ),
        ] {
            let expected_message = format!("job `{JOB_ID}` {expected_message}");
            let error = RecoverableJobContext::try_from(row).err();
            assert!(
                matches!(
                    &error,
                    Some(DbError::CorruptedDbState(message)) if *message == expected_message
                ),
                "expected `{expected_message}`, got {error:?}"
            );
        }
    }
}
