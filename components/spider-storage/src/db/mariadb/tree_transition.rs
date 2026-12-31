use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_map_aggregator::result::Outcome;
use spider_map_aggregator::result::pairs_to_bytes;
use sqlx::Connection;
use sqlx::MySql;
use sqlx::MySqlConnection;
use sqlx::QueryBuilder;

use crate::db::ChildJobInsertion;
use crate::db::DbError;
use crate::db::JobStateUpdate;
use crate::db::TreeTransition;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::SELECT_MAX_ALLOWED_PACKET_QUERY;
use crate::db::mariadb::fence::FencePredicate;
use crate::db::mariadb::job::insert_map_aggregator_rows;
use crate::db::mariadb::job::make_maps_final;
use crate::db::mariadb::job::store_map_outcome;
use crate::db::mariadb::mysql_error::is_connection_loss;
use crate::db::mariadb::mysql_error::is_payload_rejection;
use crate::db::mariadb::run_read_committed_tx;
use crate::db::mariadb::schema::DepthColumn;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::db::mariadb::schema::STORAGE_FENCE_TABLE_NAME;

impl MariaDbStorageConnector {
    /// Atomically writes job state updates guarded by their expected states and this connector's
    /// session fence, then inserts the transition's child jobs, and the rows of their aggregators
    /// of maps, stores what maps leave behind instead of their pairs, and makes the maps final that
    /// the updates name.
    ///
    /// A transition with maps runs under `READ COMMITTED`, because the gap locks of two concurrent
    /// transitions on the rows of their aggregators could deadlock otherwise.
    ///
    /// # Returns
    ///
    /// The IDs of the inserted child jobs, in the order of `transition.child_insertions`, on
    /// success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::OutputsTooLarge`] if what a map leaves behind is too large for one statement.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`UpdateStatement::group`]'s errors.
    /// * [`chunk_child_insertions`]'s errors.
    /// * [`Self::apply_single_row_update_in_statement`]'s errors.
    /// * [`sqlx::Pool::acquire`]'s errors.
    /// * [`run_read_committed_tx`]'s errors.
    /// * [`Self::write_in_tx`]'s errors.
    /// * [`insert_child_job_rows`]'s errors, which [`Self::classify_child_insertion_failure`] maps:
    ///   a [`DbError::Sql`] into [`DbError::PayloadRejected`] if the database rejects a child
    ///   insertion's payload as too large, or if the connection breaks during a child insertion
    ///   whose payload exceeds the database's current `max_allowed_packet`, and into
    ///   [`DbError::Sql`] otherwise. [`DbError::CorruptedDbState`] is forwarded unchanged.
    pub(super) async fn write_tree_transition(
        &self,
        mut transition: TreeTransition<'_>,
    ) -> Result<Vec<JobId>, DbError> {
        let final_maps: Vec<(JobId, Vec<u16>)> = transition
            .updates
            .iter_mut()
            .filter(|update| !update.final_map_positions.is_empty())
            .map(|update| (update.job_id, std::mem::take(&mut update.final_map_positions)))
            .collect();
        let map_outcomes: Vec<(JobId, u16, Outcome)> = transition
            .updates
            .iter_mut()
            .flat_map(|update| {
                let job_id = update.job_id;
                std::mem::take(&mut update.map_outcomes)
                    .into_iter()
                    .map(move |(position, outcome)| (job_id, position, outcome))
            })
            .collect();
        for (job_id, _, outcome) in &map_outcomes {
            let size = match outcome {
                Outcome::KeyCount(_) => 0,
                Outcome::Top(pairs) => pairs_to_bytes(pairs).len() as u64,
            };
            if size > self.max_row_payload {
                return Err(DbError::OutputsTooLarge {
                    job_id: *job_id,
                    size,
                    limit: self.max_row_payload,
                });
            }
        }
        let has_maps = !final_maps.is_empty()
            || !map_outcomes.is_empty()
            || transition.child_insertions.iter().any(|insertion| {
                !insertion
                    .compressed_job_submission
                    .map_positions()
                    .is_empty()
            });
        let statements = UpdateStatement::group(
            transition.updates,
            self.max_statement_payload,
            self.max_row_payload,
        )?;
        let insert_chunks = chunk_child_insertions(
            &transition.child_insertions,
            self.max_statement_payload,
            self.max_row_payload,
        )?;
        if !has_maps
            && insert_chunks.is_empty()
            && let [statement] = statements.as_slice()
            && statement.rows.len() == 1
        {
            self.apply_single_row_update_in_statement(statement).await?;
            return Ok(Vec::new());
        }

        let insertion_result = if has_maps {
            run_read_committed_tx(self.pool.clone(), async |connection| {
                self.write_in_tx(
                    connection,
                    &statements,
                    &insert_chunks,
                    &map_outcomes,
                    &final_maps,
                )
                .await
            })
            .await?
        } else {
            let mut connection = self.pool.acquire().await?;
            self.write_in_tx(&mut connection, &statements, &insert_chunks, &[], &[])
                .await?
        };
        match insertion_result {
            Ok(child_ids) => Ok(child_ids),
            Err(ChildInsertionFailure { chunk_index, error }) => Err(self
                .classify_child_insertion_failure(insert_chunks[chunk_index], error)
                .await),
        }
    }

    /// Writes the following in one transaction:
    ///
    /// * `statements`.
    /// * The child jobs of `insert_chunks`.
    /// * `map_outcomes`, what maps leave behind instead of their pairs, with the job that defines
    ///   their aggregator and its position.
    /// * `final_maps`, the jobs whose maps become final and the positions of their aggregators.
    ///
    /// # Returns
    ///
    /// The IDs of the inserted child jobs, or the failure of a child insertion, which rolls back
    /// the transaction, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Connection::begin`]'s errors.
    /// * [`Self::check_fence`]'s errors.
    /// * [`Self::execute_update_statement`]'s errors.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors.
    /// * [`insert_map_aggregator_rows`]'s errors.
    /// * [`store_map_outcome`]'s errors.
    /// * [`make_maps_final`]'s errors.
    /// * [`sqlx::Transaction::commit`]'s errors.
    async fn write_in_tx(
        &self,
        connection: &mut MySqlConnection,
        statements: &[UpdateStatement],
        insert_chunks: &[&[ChildJobInsertion<'_>]],
        map_outcomes: &[(JobId, u16, Outcome)],
        final_maps: &[(JobId, Vec<u16>)],
    ) -> Result<Result<Vec<JobId>, ChildInsertionFailure>, DbError> {
        let mut tx = connection.begin().await?;
        self.check_fence(&mut tx).await?;
        for statement in statements {
            let matched_rows = self
                .execute_update_statement(&mut tx, statement, false)
                .await?;
            statement.ensure_every_row_matched(matched_rows)?;
        }
        let mut child_ids = Vec::new();
        for (chunk_index, chunk) in insert_chunks.iter().enumerate() {
            match insert_child_job_rows(&mut tx, chunk).await {
                Ok(chunk_child_ids) => child_ids.extend(chunk_child_ids),
                Err(error) => return Ok(Err(ChildInsertionFailure { chunk_index, error })),
            }
        }
        let child_maps: Vec<_> = child_ids
            .iter()
            .copied()
            .zip(insert_chunks.iter().copied().flatten())
            .map(|(child_id, insertion)| {
                (child_id, insertion.compressed_job_submission.map_positions())
            })
            .collect();
        insert_map_aggregator_rows(&mut tx, &child_maps).await?;
        for (job_id, position, outcome) in map_outcomes {
            store_map_outcome(&mut tx, *job_id, *position, outcome).await?;
        }
        for (job_id, positions) in final_maps {
            make_maps_final(&mut tx, *job_id, positions).await?;
        }
        crate::test_hooks::step("transition:before-commit");
        tx.commit().await?;
        crate::test_hooks::step("transition:committed");
        Ok(Ok(child_ids))
    }

    /// Classifies `error`, the failure of inserting `chunk`, as a payload rejection or not. If the
    /// connection broke, this re-reads the database's `max_allowed_packet` on another pooled
    /// connection to decide whether the database rejected `chunk` as too large.
    ///
    /// # Returns
    ///
    /// * [`DbError::PayloadRejected`] wrapping `error`'s [`sqlx::Error`] if:
    ///   * The database rejected `chunk`'s payload as too large.
    ///   * The connection broke and `chunk`'s payload exceeds the re-read `max_allowed_packet`.
    /// * `error` unchanged otherwise, including if re-reading `max_allowed_packet` fails.
    async fn classify_child_insertion_failure(
        &self,
        chunk: &[ChildJobInsertion<'_>],
        error: DbError,
    ) -> DbError {
        let DbError::Sql(error) = error else {
            return error;
        };
        if is_payload_rejection(&error) {
            return DbError::PayloadRejected(error);
        }
        if !is_connection_loss(&error) {
            return DbError::Sql(error);
        }
        match sqlx::query_scalar::<_, u64>(SELECT_MAX_ALLOWED_PACKET_QUERY)
            .fetch_one(&self.pool)
            .await
        {
            Ok(max_allowed_packet) if exceeds_max_allowed_packet(chunk, max_allowed_packet) => {
                DbError::PayloadRejected(error)
            }
            _ => DbError::Sql(error),
        }
    }

    /// Writes `statement`, a guarded update of one row, as one autocommit statement with the fence
    /// in the statement.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::acquire`]'s errors.
    /// * [`Self::execute_update_statement`]'s errors.
    /// * [`Self::probe_fence`]'s errors, if the statement matched no row.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors, if the statement matched no row
    ///   while the fence holds this connector's session.
    async fn apply_single_row_update_in_statement(
        &self,
        statement: &UpdateStatement,
    ) -> Result<(), DbError> {
        let mut connection = self.pool.acquire().await?;
        let matched_rows = self
            .execute_update_statement(&mut connection, statement, true)
            .await?;
        let Err(guard_miss) = statement.ensure_every_row_matched(matched_rows) else {
            return Ok(());
        };

        self.probe_fence(&mut connection).await?;
        Err(guard_miss)
    }

    /// Runs `statement` on `connection`. If `is_fence_check_needed`, the statement also requires
    /// that the fence row holds this connector's session, and takes a shared lock on that row.
    ///
    /// # Returns
    ///
    /// The number of rows that the statement matched on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::execute`]'s errors.
    async fn execute_update_statement(
        &self,
        connection: &mut MySqlConnection,
        statement: &UpdateStatement,
        is_fence_check_needed: bool,
    ) -> Result<u64, DbError> {
        let mut query_builder = statement.build_query(is_fence_check_needed.then(|| self.fence()));
        Ok(query_builder
            .build()
            .execute(connection)
            .await?
            .rows_affected())
    }
}

/// The failure of the insertion of a chunk of child jobs.
struct ChildInsertionFailure {
    chunk_index: usize,
    error: DbError,
}

/// The maximum batching target for a statement's payload. A single row may exceed this target.
pub(super) const MAX_STATEMENT_PAYLOAD: u64 = 4 * 1024 * 1024;

/// The bytes reserved for an `UPDATE` statement's SQL, IDs, states, and protocol overhead.
pub(super) const MAX_STATEMENT_OVERHEAD: u64 = 64 * 1024;

/// The maximum number of IDs in one statement's `IN` list.
pub(super) const IN_LIST_MAX_IDS: usize = 500;

/// One guarded `UPDATE` statement of a tree transition: every row moves from the same state to the
/// same state and gets the same error message.
#[derive(Debug)]
struct UpdateStatement {
    from: JobState,
    to: JobState,
    error_message: Option<String>,
    rows: Vec<UpdateRow>,
}

impl UpdateStatement {
    /// Groups `updates` into guarded statements.
    ///
    /// Updates are grouped by their `from` and `to` states, whether they carry outputs, and their
    /// error message. Groups that carry outputs come first. Each group is cut into statements of at
    /// most [`IN_LIST_MAX_IDS`] rows. Serialized outputs, serialized aggregator states and the
    /// shared error message count toward `max_payload`, capped at `max_row_payload`. A single row
    /// may exceed `max_payload` provided its outputs, aggregator state and error message together
    /// fit `max_row_payload`.
    ///
    /// # Returns
    ///
    /// The statements, in the order they must run, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ErrorMessageTooLarge`] if any error message exceeds `max_row_payload`.
    /// * [`DbError::OutputsTooLarge`] if any serialized outputs and aggregator state together
    ///   exceed the space remaining in `max_row_payload` after their error message.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`SerializedTaskOutputs::serialize_with_size_hint`]'s errors, as
    ///   [`DbError::ValueSerializationFailure`], if any outputs fail to serialize.
    fn group(
        updates: Vec<JobStateUpdate>,
        max_payload: u64,
        max_row_payload: u64,
    ) -> Result<Vec<Self>, DbError> {
        let max_payload = max_payload.min(max_row_payload);
        let mut outputs_groups = Vec::new();
        let mut plain_groups = Vec::new();
        for update in updates {
            let error_size = update
                .error_message
                .as_ref()
                .map_or(0, |message| message.len() as u64);
            if error_size > max_row_payload {
                return Err(DbError::ErrorMessageTooLarge {
                    job_id: update.job_id,
                    size: error_size,
                    limit: max_row_payload,
                });
            }

            let serialized_outputs = update
                .outputs
                .map(|outputs| {
                    SerializedTaskOutputs::serialize_with_size_hint(&outputs)
                        .map(|serialized| serialized.to_raw())
                        .map_err(|e| DbError::ValueSerializationFailure(Box::new(e)))
                })
                .transpose()?;
            let row = UpdateRow {
                job_id: update.job_id,
                serialized_outputs,
                serialized_aggregator_state: update
                    .aggregator_state
                    .map(|aggregator_state| aggregator_state.to_bytes()),
            };
            let max_row_size = max_row_payload - error_size;
            if row.payload_size() > max_row_size {
                return Err(DbError::OutputsTooLarge {
                    job_id: row.job_id,
                    size: row.payload_size(),
                    limit: max_row_size,
                });
            }

            let groups = if row.serialized_outputs.is_some() {
                &mut outputs_groups
            } else {
                &mut plain_groups
            };
            UpdateGroup::add(groups, update.from, update.to, update.error_message, row);
        }

        Ok(outputs_groups
            .into_iter()
            .chain(plain_groups)
            .flat_map(|group| group.into_statements(max_payload))
            .collect())
    }

    /// Builds the statement's SQL text and binds in one pass. With `fence`, the statement also
    /// requires that the fence row holds `fence`'s session, and takes a shared lock on that row.
    ///
    /// # Returns
    ///
    /// The query builder holding the statement's SQL text and binds.
    fn build_query(&self, fence: Option<FencePredicate>) -> QueryBuilder<'_, MySql> {
        const UPDATE_PREFIX: &str = formatcp!(
            "UPDATE `{table}` FORCE INDEX (PRIMARY) SET `state` = ",
            table = JOBS_TABLE_NAME,
        );
        const OUTPUTS_COLUMN: &str = "`serialized_job_outputs`";
        const AGGREGATOR_STATE_COLUMN: &str = "`serialized_aggregator_state`";
        const FENCE_PREDICATE_PREFIX: &str = formatcp!(
            " AND EXISTS (SELECT 1 FROM `{table}` WHERE `id` = ",
            table = STORAGE_FENCE_TABLE_NAME,
        );

        let mut query_builder = QueryBuilder::new(UPDATE_PREFIX);
        query_builder.push_bind(self.to);
        self.push_column_assignment(&mut query_builder, OUTPUTS_COLUMN, " END", |row| {
            row.serialized_outputs.as_deref()
        });
        self.push_column_assignment(
            &mut query_builder,
            AGGREGATOR_STATE_COLUMN,
            formatcp!(" ELSE {AGGREGATOR_STATE_COLUMN} END"),
            |row| row.serialized_aggregator_state.as_deref(),
        );
        if let Some(error_message) = &self.error_message {
            query_builder
                .push(", `error_message` = ")
                .push_bind(error_message);
        }
        if self.to.is_terminal() {
            query_builder.push(", `ended_at` = CURRENT_TIMESTAMP");
        }
        query_builder.push(" WHERE `id` IN (");
        let mut job_ids = query_builder.separated(",");
        for row in &self.rows {
            job_ids.push_bind(row.job_id);
        }
        query_builder.push(") AND `state` = ").push_bind(self.from);
        if let Some(fence) = fence {
            query_builder
                .push(FENCE_PREDICATE_PREFIX)
                .push_bind(fence.fence_id)
                .push(" AND `session_id` = ")
                .push_bind(fence.session_id)
                .push(" LOCK IN SHARE MODE)");
        }
        query_builder.push(';');
        query_builder
    }

    /// Appends an assignment to `column`, whose value is a `CASE` with an arm for every row that
    /// has a `payload` and the end `case_end`. Appends nothing if no row has a `payload`.
    ///
    /// # Type Parameters
    ///
    /// * `'statement` - The lifetime of the statement, whose payloads `query_builder` borrows.
    fn push_column_assignment<'statement>(
        &'statement self,
        query_builder: &mut QueryBuilder<'statement, MySql>,
        column: &str,
        case_end: &str,
        payload: impl Fn(&'statement UpdateRow) -> Option<&'statement [u8]>,
    ) {
        let mut has_payload = false;
        for row in &self.rows {
            let Some(payload) = payload(row) else {
                continue;
            };
            if !has_payload {
                query_builder.push(format_args!(", {column} = CASE `id`"));
                has_payload = true;
            }
            query_builder
                .push(" WHEN ")
                .push_bind(row.job_id)
                .push(" THEN ")
                .push_bind(payload);
        }
        if has_payload {
            query_builder.push(case_end);
        }
    }

    /// Checks that `matched_rows`, the number of rows that the statement matched, covers every one
    /// of its rows.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if fewer rows matched than the statement updates, that is,
    ///   if a row is missing or not in the statement's `from` state.
    fn ensure_every_row_matched(&self, matched_rows: u64) -> Result<(), DbError> {
        if matched_rows == self.rows.len() as u64 {
            return Ok(());
        }
        let job_ids: Vec<JobId> = self.rows.iter().map(|row| row.job_id).collect();
        Err(DbError::CorruptedDbState(format!(
            "expected jobs {job_ids:?} in state {from} to move to {to}, but only {matched_rows} \
             of them matched",
            from = self.from,
            to = self.to,
        )))
    }
}

/// A row of an [`UpdateStatement`]. Either every row of a statement carries outputs or none does.
#[derive(Debug)]
struct UpdateRow {
    job_id: JobId,
    serialized_outputs: Option<Vec<u8>>,
    serialized_aggregator_state: Option<Vec<u8>>,
}

impl UpdateRow {
    /// # Returns
    ///
    /// The total size of the row's serialized outputs and aggregator state.
    fn payload_size(&self) -> u64 {
        [&self.serialized_outputs, &self.serialized_aggregator_state]
            .into_iter()
            .flatten()
            .map(|payload| payload.len() as u64)
            .sum()
    }
}

/// The updates of a tree transition that share their `from` and `to` states and their error
/// message, before they are cut into [`UpdateStatement`]s.
struct UpdateGroup {
    from: JobState,
    to: JobState,
    error_message: Option<String>,
    rows: Vec<UpdateRow>,
}

impl UpdateGroup {
    /// Adds `row` to the group in `groups` with the given `from`, `to`, and `error_message`,
    /// creating that group at the end of `groups` if none exists.
    fn add(
        groups: &mut Vec<Self>,
        from: JobState,
        to: JobState,
        error_message: Option<String>,
        row: UpdateRow,
    ) {
        // A transition has few distinct groups, so a linear scan is cheap, and it keeps the groups
        // in the order their first update arrived.
        if let Some(group) = groups.iter_mut().find(|group| {
            group.from == from && group.to == to && group.error_message == error_message
        }) {
            group.rows.push(row);
        } else {
            groups.push(Self {
                from,
                to,
                error_message,
                rows: vec![row],
            });
        }
    }

    /// Cuts the group into statements of at most [`IN_LIST_MAX_IDS`] rows. A statement's payload is
    /// the group's error message plus each row's [`UpdateRow::payload_size`], and a statement takes
    /// no further row once that row would push its payload past `max_payload`, but always takes its
    /// first row.
    ///
    /// # Returns
    ///
    /// The statements, in row order.
    fn into_statements(self, max_payload: u64) -> Vec<UpdateStatement> {
        let base_payload = self
            .error_message
            .as_ref()
            .map_or(0, |message| message.len() as u64);
        let mut statements = Vec::new();
        let mut rows = self.rows.into_iter().peekable();
        while rows.peek().is_some() {
            let mut chunk = Vec::new();
            let mut payload = base_payload;
            while let Some(row) = rows.peek() {
                let row_payload = row.payload_size();
                if !chunk.is_empty()
                    && (chunk.len() == IN_LIST_MAX_IDS || payload + row_payload > max_payload)
                {
                    break;
                }
                payload += row_payload;
                chunk.push(rows.next().expect("a peeked row should exist"));
            }
            statements.push(UpdateStatement {
                from: self.from,
                to: self.to,
                error_message: self.error_message.clone(),
                rows: chunk,
            });
        }
        statements
    }
}

/// Cuts `insertions` into the chunks of one multi-row child job `INSERT` each, by
/// [`chunk_by_rows_and_payload`] over each insertion's [`ChildJobInsertion::payload_size`].
///
/// # Type Parameters
///
/// * `'insertion_lifetime` - The lifetime of `insertions`, which the returned chunks borrow.
/// * `'buffer_lifetime` - The lifetime of the compressed job submissions that the insertions
///   borrow.
///
/// # Returns
///
/// The chunks, in the order of `insertions`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::ChildTooLarge`] if any insertion's payload exceeds `max_row_payload`.
fn chunk_child_insertions<'insertion_lifetime, 'buffer_lifetime>(
    insertions: &'insertion_lifetime [ChildJobInsertion<'buffer_lifetime>],
    max_payload: u64,
    max_row_payload: u64,
) -> Result<Vec<&'insertion_lifetime [ChildJobInsertion<'buffer_lifetime>]>, DbError> {
    if let Some(insertion) = insertions
        .iter()
        .find(|insertion| insertion.payload_size() > max_row_payload)
    {
        return Err(DbError::ChildTooLarge {
            parent_id: insertion.parent_id,
            size: insertion.payload_size(),
            limit: max_row_payload,
        });
    }
    Ok(chunk_by_rows_and_payload(
        insertions,
        max_payload,
        ChildJobInsertion::payload_size,
    ))
}

/// Cuts `rows` into chunks of at most [`IN_LIST_MAX_IDS`] rows. A chunk takes no further row once
/// that row would push the sum of the chunk's `row_payload` past `max_payload`, but always takes
/// its first row.
///
/// # Type Parameters
///
/// * `RowType` - The type of the rows.
/// * `RowPayloadType` - The type of `row_payload`, which returns a row's payload size.
///
/// # Returns
///
/// The chunks, in the order of `rows`.
fn chunk_by_rows_and_payload<RowType, RowPayloadType: Fn(&RowType) -> u64>(
    rows: &[RowType],
    max_payload: u64,
    row_payload: RowPayloadType,
) -> Vec<&[RowType]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut payload: u64 = 0;
    for (index, row) in rows.iter().enumerate() {
        let row_payload = row_payload(row);
        if index > start
            && (index - start == IN_LIST_MAX_IDS || payload + row_payload > max_payload)
        {
            chunks.push(&rows[start..index]);
            start = index;
            payload = 0;
        }
        payload += row_payload;
    }
    if start < rows.len() {
        chunks.push(&rows[start..]);
    }
    chunks
}

/// # Returns
///
/// Whether the child job `INSERT` of `chunk` exceeds what a database whose `max_allowed_packet` is
/// `max_allowed_packet` accepts, that is, whether the sum of the insertions'
/// [`ChildJobInsertion::payload_size`] exceeds `max_allowed_packet` less
/// [`MAX_STATEMENT_OVERHEAD`].
fn exceeds_max_allowed_packet(chunk: &[ChildJobInsertion<'_>], max_allowed_packet: u64) -> bool {
    let payload: u64 = chunk.iter().map(ChildJobInsertion::payload_size).sum();
    payload > max_allowed_packet.saturating_sub(MAX_STATEMENT_OVERHEAD)
}

/// Inserts `chunk` as child jobs in [`JobState::Running`] with one multi-row
/// `INSERT ... RETURNING`.
///
/// # Returns
///
/// The IDs of the inserted jobs, in the order of `chunk`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if the database returns a different number of IDs than rows.
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryScalar::fetch_all`]'s errors.
/// * [`DepthColumn::try_from`]'s errors, as [`DbError::CorruptedDbState`], if an insertion's depth
///   doesn't fit in the `depth` column.
async fn insert_child_job_rows(
    connection: &mut MySqlConnection,
    chunk: &[ChildJobInsertion<'_>],
) -> Result<Vec<JobId>, DbError> {
    const INSERT_PREFIX: &str = formatcp!(
        "INSERT INTO `{table}` (`resource_group_id`, `parent_id`, `root_id`, `depth`, `state`, \
         `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) ",
        table = JOBS_TABLE_NAME,
    );

    let depths = chunk
        .iter()
        .map(|insertion| {
            DepthColumn::try_from(insertion.depth).map_err(|_| {
                DbError::CorruptedDbState(format!(
                    "a child of job `{}` has the depth {}, which doesn't fit in the `depth` column",
                    insertion.parent_id, insertion.depth
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut query_builder = QueryBuilder::<MySql>::new(INSERT_PREFIX);
    query_builder.push_values(chunk.iter().zip(depths), |mut row, (insertion, depth)| {
        row.push_bind(insertion.resource_group_id)
            .push_bind(insertion.parent_id)
            .push_bind(insertion.root_id)
            .push_bind(depth)
            .push_bind(JobState::Running)
            .push_bind(
                insertion
                    .compressed_job_submission
                    .compressed_serialized_task_graph(),
            )
            .push_bind(
                insertion
                    .compressed_job_submission
                    .compressed_serialized_job_inputs(),
            );
    });
    query_builder.push(" RETURNING `id`;");
    let child_ids: Vec<JobId> = query_builder
        .build_query_scalar()
        .fetch_all(connection)
        .await?;
    if child_ids.len() != chunk.len() {
        return Err(DbError::CorruptedDbState(format!(
            "inserted {} child jobs, but the database returned {} IDs",
            chunk.len(),
            child_ids.len()
        )));
    }
    Ok(child_ids)
}

#[cfg(test)]
mod tests {
    use spider_core::job::JobState;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorOperation;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::io::SerializedTaskOutputs;

    use super::IN_LIST_MAX_IDS;
    use super::MAX_STATEMENT_OVERHEAD;
    use super::UpdateStatement;
    use super::chunk_by_rows_and_payload;
    use super::chunk_child_insertions;
    use super::exceeds_max_allowed_packet;
    use crate::aggregator::JobAggregatorState;
    use crate::aggregator::StoredAggregatorState;
    use crate::db::ChildJobInsertion;
    use crate::db::DbError;
    use crate::db::ExternalJobOrchestration;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobStateUpdate;
    use crate::db::MariaDbStorageConnector;
    use crate::db::TreeTransition;
    use crate::db::mariadb::fence::FencePredicate;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::state::test_utils::create_test_incompressible_prepared_child;
    use crate::state::test_utils::create_test_prepared_child;

    #[test]
    fn updates_are_grouped_by_edge_with_outputs_groups_first() -> anyhow::Result<()> {
        let updates = vec![
            JobStateUpdate::new(JobId::from(1), JobState::Running, JobState::Cancelled),
            JobStateUpdate {
                outputs: Some(vec![vec![1]]),
                ..JobStateUpdate::new(JobId::from(2), JobState::Running, JobState::Succeeded)
            },
            JobStateUpdate::new(JobId::from(3), JobState::Running, JobState::Cancelled),
            JobStateUpdate {
                error_message: Some("a".to_owned()),
                ..JobStateUpdate::new(JobId::from(4), JobState::Running, JobState::Failed)
            },
            JobStateUpdate {
                error_message: Some("b".to_owned()),
                ..JobStateUpdate::new(JobId::from(5), JobState::Running, JobState::Failed)
            },
        ];
        let statements = UpdateStatement::group(updates, 1024, u64::MAX)?;
        assert_eq!(
            statements
                .iter()
                .map(|statement| (statement.from, statement.to, statement.rows.len()))
                .collect::<Vec<_>>(),
            vec![
                (JobState::Running, JobState::Succeeded, 1),
                (JobState::Running, JobState::Cancelled, 2),
                (JobState::Running, JobState::Failed, 1),
                (JobState::Running, JobState::Failed, 1),
            ]
        );
        for statement in &statements {
            for fence in [
                None,
                Some(FencePredicate {
                    fence_id: 0,
                    session_id: 0,
                }),
            ] {
                assert!(
                    statement
                        .build_query(fence)
                        .sql()
                        .contains("FORCE INDEX (PRIMARY)")
                );
            }
        }
        for count in [IN_LIST_MAX_IDS, IN_LIST_MAX_IDS + 1] {
            let updates = (0..count)
                .map(|id| {
                    JobStateUpdate::new(
                        JobId::from(id as u64),
                        JobState::Running,
                        JobState::Cancelled,
                    )
                })
                .collect();
            let statements = UpdateStatement::group(updates, 1024, u64::MAX)?;
            let mut expected = vec![IN_LIST_MAX_IDS];
            if count > IN_LIST_MAX_IDS {
                expected.push(1);
            }
            assert_eq!(
                statements
                    .iter()
                    .map(|statement| statement.rows.len())
                    .collect::<Vec<_>>(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn shared_error_message_counts_once_per_statement() -> anyhow::Result<()> {
        let outputs = vec![vec![1, 2, 3]];
        let output_size = SerializedTaskOutputs::serialize_with_size_hint(&outputs)?
            .to_raw()
            .len() as u64;
        for error_message in [None, Some("é".repeat(10))] {
            let error_size = error_message
                .as_ref()
                .map_or(0, |message| message.len() as u64);
            let two_row_payload = error_size + 2 * output_size;
            let updates: Vec<_> = (0..3)
                .map(|id| JobStateUpdate {
                    outputs: Some(outputs.clone()),
                    error_message: error_message.clone(),
                    ..JobStateUpdate::new(JobId::from(id), JobState::Running, JobState::Failed)
                })
                .collect();
            for (target, hard_limit) in [(two_row_payload, u64::MAX), (u64::MAX, two_row_payload)] {
                let statements = UpdateStatement::group(updates.clone(), target, hard_limit)?;
                assert_eq!(
                    statements
                        .iter()
                        .map(|statement| statement.rows.len())
                        .collect::<Vec<_>>(),
                    vec![2, 1]
                );
            }
            let statements = UpdateStatement::group(updates, 0, error_size + output_size)?;
            assert_eq!(
                statements
                    .iter()
                    .map(|statement| statement.rows.len())
                    .collect::<Vec<_>>(),
                vec![1, 1, 1],
                "a row that fits the hard limit may exceed the batching target"
            );
        }
        Ok(())
    }

    #[test]
    fn error_messages_and_outputs_share_the_hard_payload_limit() -> anyhow::Result<()> {
        let job_id = JobId::from(3);
        let error_message = "é".to_owned();
        let error_size = error_message.len() as u64;
        let mut update = JobStateUpdate {
            error_message: Some(error_message),
            ..JobStateUpdate::new(job_id, JobState::Running, JobState::Failed)
        };
        let result = UpdateStatement::group(vec![update.clone()], u64::MAX, error_size - 1);
        assert!(
            matches!(
                result,
                Err(DbError::ErrorMessageTooLarge { job_id: culprit, size, limit })
                    if culprit == job_id && size == error_size && limit == error_size - 1
            ),
            "unexpected result {result:?}"
        );
        UpdateStatement::group(vec![update.clone()], 0, error_size)?;

        let outputs = vec![vec![1, 2, 3]];
        let output_size = SerializedTaskOutputs::serialize_with_size_hint(&outputs)?
            .to_raw()
            .len() as u64;
        update.outputs = Some(outputs);
        for error_size in [error_size, 0] {
            if error_size == 0 {
                update.error_message = None;
            }
            let combined_size = error_size + output_size;
            let updates = vec![
                JobStateUpdate::new(JobId::from(2), JobState::Ready, JobState::Running),
                update.clone(),
            ];
            let result = UpdateStatement::group(updates.clone(), u64::MAX, combined_size - 1);
            assert!(
                matches!(
                    result,
                    Err(DbError::OutputsTooLarge { job_id: culprit, size, limit })
                        if culprit == job_id && size == output_size && limit == output_size - 1
                ),
                "unexpected result {result:?}"
            );
            UpdateStatement::group(updates, 0, combined_size)?;
        }
        Ok(())
    }

    #[test]
    fn aggregator_states_count_toward_the_payload_limits_of_their_rows() -> anyhow::Result<()> {
        let outputs = vec![vec![1, 2, 3]];
        let output_size = SerializedTaskOutputs::serialize_with_size_hint(&outputs)?
            .to_raw()
            .len() as u64;
        let aggregator_state = sum_states(1);
        let row_size = output_size + aggregator_state.to_bytes().len() as u64;
        let updates: Vec<_> = (0..3)
            .map(|id| JobStateUpdate {
                outputs: Some(outputs.clone()),
                aggregator_state: Some(aggregator_state.clone()),
                ..JobStateUpdate::new(JobId::from(id), JobState::Running, JobState::Succeeded)
            })
            .collect();

        let statements = UpdateStatement::group(updates.clone(), 2 * row_size, u64::MAX)?;
        assert_eq!(
            statements
                .iter()
                .map(|statement| statement.rows.len())
                .collect::<Vec<_>>(),
            vec![2, 1]
        );
        UpdateStatement::group(updates.clone(), 0, row_size)?;
        let result = UpdateStatement::group(updates, 0, row_size - 1);
        assert!(
            matches!(
                result,
                Err(DbError::OutputsTooLarge { job_id, size, limit })
                    if job_id == JobId::from(0) && size == row_size && limit == row_size - 1
            ),
            "unexpected result {result:?}"
        );
        Ok(())
    }

    #[test]
    fn only_rows_with_an_aggregator_state_change_the_text_of_their_statement() -> anyhow::Result<()>
    {
        const FENCE: FencePredicate = FencePredicate {
            fence_id: 0,
            session_id: 0,
        };

        let blocking_to_succeeded = |id: u64, num_aggregators: Option<usize>| JobStateUpdate {
            aggregator_state: num_aggregators.map(sum_states),
            ..JobStateUpdate::new(
                JobId::from(id),
                JobState::BlockingOnChildren,
                JobState::Succeeded,
            )
        };
        let running_to_succeeded = |num_aggregators: Option<usize>| JobStateUpdate {
            outputs: Some(vec![vec![1]]),
            aggregator_state: num_aggregators.map(sum_states),
            ..JobStateUpdate::new(JobId::from(1), JobState::Running, JobState::Succeeded)
        };
        for (updates, expected_sql) in [
            (
                vec![running_to_succeeded(None)],
                "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ?, `serialized_job_outputs` = \
                 CASE `id` WHEN ? THEN ? END, `ended_at` = CURRENT_TIMESTAMP WHERE `id` IN (?) \
                 AND `state` = ? AND EXISTS (SELECT 1 FROM `storage_fence` WHERE `id` = ? AND \
                 `session_id` = ? LOCK IN SHARE MODE);",
            ),
            (
                vec![running_to_succeeded(Some(1))],
                "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ?, `serialized_job_outputs` = \
                 CASE `id` WHEN ? THEN ? END, `serialized_aggregator_state` = CASE `id` WHEN ? \
                 THEN ? ELSE `serialized_aggregator_state` END, `ended_at` = CURRENT_TIMESTAMP \
                 WHERE `id` IN (?) AND `state` = ? AND EXISTS (SELECT 1 FROM `storage_fence` \
                 WHERE `id` = ? AND `session_id` = ? LOCK IN SHARE MODE);",
            ),
            (
                vec![
                    blocking_to_succeeded(1, None),
                    blocking_to_succeeded(2, None),
                ],
                "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ?, `ended_at` = \
                 CURRENT_TIMESTAMP WHERE `id` IN (?,?) AND `state` = ? AND EXISTS (SELECT 1 FROM \
                 `storage_fence` WHERE `id` = ? AND `session_id` = ? LOCK IN SHARE MODE);",
            ),
            (
                vec![
                    blocking_to_succeeded(1, None),
                    blocking_to_succeeded(2, Some(1)),
                    blocking_to_succeeded(3, Some(2)),
                ],
                "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ?, \
                 `serialized_aggregator_state` = CASE `id` WHEN ? THEN ? WHEN ? THEN ? ELSE \
                 `serialized_aggregator_state` END, `ended_at` = CURRENT_TIMESTAMP WHERE `id` IN \
                 (?,?,?) AND `state` = ? AND EXISTS (SELECT 1 FROM `storage_fence` WHERE `id` = ? \
                 AND `session_id` = ? LOCK IN SHARE MODE);",
            ),
        ] {
            let statements = UpdateStatement::group(updates, u64::MAX, u64::MAX)?;
            let sqls: Vec<String> = statements
                .iter()
                .map(|statement| statement.build_query(Some(FENCE)).sql().to_string())
                .collect();
            assert_eq!(sqls, [expected_sql]);
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn an_update_keeps_the_aggregator_state_of_the_rows_that_it_gives_none()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let job = create_test_prepared_child(0).await;
        let mut job_ids = Vec::new();
        for _ in 0..3 {
            job_ids.push(
                storage
                    .register(resource_group_id, job.submission())
                    .await?,
            );
        }
        for (from, to, states) in [
            (JobState::Ready, JobState::Running, [None, None, None]),
            (
                JobState::Running,
                JobState::BlockingOnChildren,
                [Some(1), Some(2), None],
            ),
            (
                JobState::BlockingOnChildren,
                JobState::Succeeded,
                [None, Some(3), None],
            ),
        ] {
            storage
                .apply_tree_transition(TreeTransition {
                    updates: job_ids
                        .iter()
                        .zip(states)
                        .map(|(job_id, num_aggregators)| JobStateUpdate {
                            aggregator_state: num_aggregators.map(sum_states),
                            ..JobStateUpdate::new(*job_id, from, to)
                        })
                        .collect(),
                    child_insertions: Vec::new(),
                })
                .await?;
        }

        let stored_states: Vec<Option<Vec<u8>>> =
            sqlx::query_scalar("SELECT `serialized_aggregator_state` FROM `jobs` ORDER BY `id`;")
                .fetch_all(&raw_pool)
                .await?;
        assert_eq!(
            stored_states,
            [Some(1), Some(3), None]
                .map(|num_aggregators| Some(sum_states(num_aggregators?).to_bytes()))
        );
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[test]
    fn rows_are_cut_by_rows_and_by_payload() {
        let chunk_sizes = |num_rows: usize, max_payload: u64| {
            let row_payloads = vec![100u64; num_rows];
            chunk_by_rows_and_payload(&row_payloads, max_payload, |row_payload| *row_payload)
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>()
        };

        assert_eq!(
            chunk_sizes(1_200, u64::MAX),
            vec![IN_LIST_MAX_IDS, IN_LIST_MAX_IDS, 200]
        );
        assert_eq!(chunk_sizes(5, 250), vec![2, 2, 1]);
        assert_eq!(
            chunk_sizes(3, 50),
            vec![1, 1, 1],
            "every chunk should carry at least one row"
        );
        assert_eq!(chunk_sizes(0, 50), Vec::<usize>::new());
    }

    #[tokio::test]
    async fn the_first_child_insertion_over_the_row_payload_is_too_large() -> anyhow::Result<()> {
        let child = create_test_prepared_child(0).await;
        let size = child.submission().size();
        let insertions: Vec<_> = (1..=2)
            .map(|parent_id| ChildJobInsertion {
                parent_id: JobId::from(parent_id),
                root_id: JobId::from(1),
                depth: 1,
                resource_group_id: ResourceGroupId::random(),
                compressed_job_submission: child.submission(),
            })
            .collect();

        let result = chunk_child_insertions(&insertions, u64::MAX, size - 1);
        assert!(
            matches!(
                result,
                Err(DbError::ChildTooLarge { parent_id, size: reported_size, limit })
                    if parent_id == JobId::from(1) && reported_size == size && limit == size - 1
            ),
            "unexpected result {result:?}"
        );
        assert_eq!(
            chunk_child_insertions(&insertions, 0, size)?
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>(),
            vec![1, 1],
            "a child that fits the row payload may exceed the batching target"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_chunk_exceeds_the_max_allowed_packet_by_its_total_payload_and_the_overhead() {
        let child = create_test_prepared_child(0).await;
        let size = child.submission().size();
        let chunk: Vec<_> = (1..=2)
            .map(|parent_id| ChildJobInsertion {
                parent_id: JobId::from(parent_id),
                root_id: JobId::from(1),
                depth: 1,
                resource_group_id: ResourceGroupId::random(),
                compressed_job_submission: child.submission(),
            })
            .collect();

        assert!(!exceeds_max_allowed_packet(
            &chunk,
            2 * size + MAX_STATEMENT_OVERHEAD
        ));
        assert!(exceeds_max_allowed_packet(
            &chunk,
            2 * size + MAX_STATEMENT_OVERHEAD - 1
        ));
        assert!(
            exceeds_max_allowed_packet(&chunk, size + MAX_STATEMENT_OVERHEAD),
            "the chunk's insertions should count together"
        );
        assert!(
            exceeds_max_allowed_packet(&chunk[..1], MAX_STATEMENT_OVERHEAD - 1),
            "a packet smaller than the overhead should fit no insertion"
        );
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_child_insertion_that_the_database_rejects_is_a_payload_rejection_and_writes_nothing()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let mut storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let parent = create_test_prepared_child(0).await;
        let parent_id = storage
            .register(resource_group_id, parent.submission())
            .await?;
        storage
            .apply_tree_transition(TreeTransition {
                updates: vec![JobStateUpdate::new(
                    parent_id,
                    JobState::Ready,
                    JobState::Running,
                )],
                child_insertions: Vec::new(),
            })
            .await?;
        let max_allowed_packet: u64 = sqlx::query_scalar("SELECT @@max_allowed_packet;")
            .fetch_one(&raw_pool)
            .await?;
        let oversized = create_test_incompressible_prepared_child(max_allowed_packet).await;
        // Emulates a server whose `max_allowed_packet` was lowered after the connector read it.
        storage.max_row_payload = u64::MAX;

        let result = storage
            .apply_tree_transition(TreeTransition {
                updates: vec![JobStateUpdate::new(
                    parent_id,
                    JobState::Running,
                    JobState::BlockingOnChildren,
                )],
                child_insertions: vec![ChildJobInsertion {
                    parent_id,
                    root_id: parent_id,
                    depth: 1,
                    resource_group_id,
                    compressed_job_submission: oversized.submission(),
                }],
            })
            .await;

        assert!(
            matches!(result, Err(DbError::PayloadRejected(_))),
            "a child insertion over the packet size should be a payload rejection, got {result:?}"
        );
        assert_eq!(storage.get_state(parent_id).await?, JobState::Running);
        let num_jobs: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
            .fetch_one(&raw_pool)
            .await?;
        assert_eq!(num_jobs, 1);
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    /// # Returns
    ///
    /// The stored state of a job that defines `num_aggregators` SUM aggregators without values.
    fn sum_states(num_aggregators: usize) -> JobAggregatorState {
        JobAggregatorState {
            first_aggregator_id: AggregatorId::new(0),
            owned: vec![StoredAggregatorState::new(AggregatorOperation::Sum); num_aggregators],
            contributions: Vec::new(),
        }
    }
}

#[cfg(test)]
mod fence_tests {
    //! Checks in-statement fencing against concurrent fence bumps and older transaction snapshots.

    use std::time::Duration;

    use spider_core::job::JobState;
    use spider_core::task::ExecutionPolicy;
    use spider_core::task::TaskDescriptor;
    use spider_core::task::TaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::types::id::SessionId;
    use spider_core::types::io::TaskGraphInputBuilder;
    use sqlx::Acquire;
    use sqlx::MySql;
    use sqlx::MySqlConnection;
    use sqlx::MySqlPool;
    use sqlx::Transaction;

    use super::UpdateStatement;
    use crate::DatabaseConfig;
    use crate::db::DbError;
    use crate::db::ExternalJobOrchestration;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobStateUpdate;
    use crate::db::MariaDbStorageConnector;
    use crate::db::SessionManagement;
    use crate::db::TreeTransition;
    use crate::job_submission::ValidatedJobSubmission;
    use crate::job_submission::create_validated_submission;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::mariadb_test_infra::has_mysql_error_number;
    use crate::mariadb_test_infra::test_fence_id;
    use crate::mariadb_test_infra::wait_for_queued_fence_bump;

    /// A write issued by a superseded session from an older transaction snapshot.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum StaleWrite {
        Register,
        Start,
        SucceedWithOutputs,
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn in_statement_updates_hold_the_fence_until_commit() -> anyhow::Result<()> {
        let job_submission = flat_submission();
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;

        for isolation_level in ["REPEATABLE READ", "READ COMMITTED"] {
            for has_outputs in [false, true] {
                let holder = connect(&config).await;
                let rg_id = create_test_resource_group(&holder).await;
                let job_id = holder.register(rg_id, job_submission.compressed()).await?;
                let update = if has_outputs {
                    holder
                        .apply_tree_transition(TreeTransition {
                            updates: vec![JobStateUpdate::new(
                                job_id,
                                JobState::Ready,
                                JobState::Running,
                            )],
                            child_insertions: Vec::new(),
                        })
                        .await?;
                    JobStateUpdate {
                        outputs: Some(vec![b"outputs".to_vec()]),
                        ..JobStateUpdate::new(job_id, JobState::Running, JobState::Succeeded)
                    }
                } else {
                    JobStateUpdate::new(job_id, JobState::Ready, JobState::Running)
                };
                let mut raw_connection = raw_pool.acquire().await?;
                let mut raw_tx =
                    begin_at_isolation_level(&mut raw_connection, isolation_level).await?;
                let matched_rows = holder
                    .execute_update_statement(&mut raw_tx, &single_row_statement(update), true)
                    .await?;
                assert_eq!(
                    matched_rows, 1,
                    "outputs={has_outputs} at {isolation_level}"
                );
                commit_with_a_queued_fence_bump(&raw_pool, &config, isolation_level, raw_tx)
                    .await?;
            }
        }

        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn in_statement_writes_after_the_bump_are_fenced_despite_an_older_snapshot()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let raw_pool = create_raw_pool(&config).await;
        let job_submission = flat_submission();

        for is_snapshot_isolation_on in [false, true] {
            for write in [
                StaleWrite::Register,
                StaleWrite::Start,
                StaleWrite::SucceedWithOutputs,
            ] {
                let holder = connect(&config).await;
                let rg_id = create_test_resource_group(&holder).await;
                let job_id = holder.register(rg_id, job_submission.compressed()).await?;
                let initial_state = if write == StaleWrite::SucceedWithOutputs {
                    holder
                        .apply_tree_transition(TreeTransition {
                            updates: vec![JobStateUpdate::new(
                                job_id,
                                JobState::Ready,
                                JobState::Running,
                            )],
                            child_insertions: Vec::new(),
                        })
                        .await?;
                    JobState::Running
                } else {
                    JobState::Ready
                };
                let initial_job_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
                    .fetch_one(&raw_pool)
                    .await?;
                let mut raw_connection = raw_pool.acquire().await?;
                begin_snapshot_and_read_the_fence(
                    &mut raw_connection,
                    is_snapshot_isolation_on,
                    &holder,
                )
                .await?;
                let newer = connect(&config).await;

                let result = match write {
                    StaleWrite::Register => holder
                        .fenced_register_query(rg_id, job_submission.compressed(), JobState::Ready)
                        .execute(&mut *raw_connection)
                        .await
                        .map(|result| result.rows_affected())
                        .map_err(DbError::from),
                    StaleWrite::Start => {
                        holder
                            .execute_update_statement(
                                &mut raw_connection,
                                &single_row_statement(JobStateUpdate::new(
                                    job_id,
                                    JobState::Ready,
                                    JobState::Running,
                                )),
                                true,
                            )
                            .await
                    }
                    StaleWrite::SucceedWithOutputs => {
                        holder
                            .execute_update_statement(
                                &mut raw_connection,
                                &single_row_statement(JobStateUpdate {
                                    outputs: Some(vec![b"outputs".to_vec()]),
                                    ..JobStateUpdate::new(
                                        job_id,
                                        JobState::Running,
                                        JobState::Succeeded,
                                    )
                                }),
                                true,
                            )
                            .await
                    }
                };
                sqlx::raw_sql("ROLLBACK;")
                    .execute(&mut *raw_connection)
                    .await?;
                assert_stale_write_wrote_nothing(&result, write, is_snapshot_isolation_on);
                let job_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
                    .fetch_one(&raw_pool)
                    .await?;
                assert_eq!(
                    job_count, initial_job_count,
                    "a stale write should add no job"
                );
                assert_eq!(newer.get_state(job_id).await?, initial_state);
                let has_outputs: bool = sqlx::query_scalar(
                    "SELECT `serialized_job_outputs` IS NOT NULL FROM `jobs` WHERE `id` = ?;",
                )
                .bind(job_id)
                .fetch_one(&raw_pool)
                .await?;
                assert!(!has_outputs, "a stale success should write no outputs");
            }
        }

        raw_pool.close().await;
        isolated_test_db.drop_database().await;
        Ok(())
    }

    /// # Returns
    ///
    /// A statement containing `update`.
    ///
    /// # Panics
    ///
    /// Panics if the update cannot be serialized or grouped into a statement.
    fn single_row_statement(update: JobStateUpdate) -> UpdateStatement {
        UpdateStatement::group(vec![update], u64::MAX, u64::MAX)
            .expect("the update should serialize")
            .pop()
            .expect("one update should produce a statement")
    }

    /// # Returns
    ///
    /// A connector connected to `config`.
    ///
    /// # Panics
    ///
    /// Panics if the connection fails.
    async fn connect(config: &DatabaseConfig) -> MariaDbStorageConnector {
        MariaDbStorageConnector::connect(config)
            .await
            .expect("connect should succeed")
    }

    /// # Returns
    ///
    /// A validated submission containing one task.
    ///
    /// # Panics
    ///
    /// Panics if the task graph cannot be created, populated, or validated.
    fn flat_submission() -> ValidatedJobSubmission {
        let mut task_graph =
            TaskGraph::new(None, None).expect("task graph creation should succeed");
        task_graph
            .insert_task(TaskDescriptor {
                tdl_context: TdlContext {
                    package: "test_pkg".to_owned(),
                    task_func: "test_fn".to_owned(),
                },
                execution_policy: Some(ExecutionPolicy::default()),
                inputs: vec![],
                outputs: vec![],
                input_sources: None,
                wait_for: Vec::new(),
            })
            .expect("task insertion should succeed");
        create_validated_submission(task_graph, TaskGraphInputBuilder::new().build())
    }

    /// Starts a newer connector with `config`, checks that its fence bump queues behind `raw_tx`, a
    /// transaction at `isolation_level`, and does not finish, then commits `raw_tx` and waits for
    /// the newer connector.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`tokio::task::JoinError`] if the newer connector's task, which runs `connect`, panics,
    ///   including when `connect` fails, or is cancelled.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Transaction::commit`]'s errors.
    /// * [`tokio::time::timeout`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the fence bump does not queue within 5 seconds, or if it finishes before `raw_tx`
    /// commits.
    async fn commit_with_a_queued_fence_bump(
        raw_pool: &MySqlPool,
        config: &DatabaseConfig,
        isolation_level: &str,
        raw_tx: Transaction<'_, MySql>,
    ) -> anyhow::Result<()> {
        let connect_config = config.clone();
        let newer_connect_join_handle = tokio::spawn(async move { connect(&connect_config).await });
        tokio::time::timeout(
            Duration::from_secs(5),
            wait_for_queued_fence_bump(raw_pool, test_fence_id(config)),
        )
        .await
        .unwrap_or_else(|_| {
            panic!(
                "connect should queue its fence bump behind the open transaction at \
                 {isolation_level} with {config:?}"
            )
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !newer_connect_join_handle.is_finished(),
            "connect should wait for the open transaction at {isolation_level} with {config:?}"
        );
        raw_tx.commit().await?;
        tokio::time::timeout(Duration::from_secs(5), newer_connect_join_handle).await??;
        Ok(())
    }

    /// Begins a transaction at `isolation_level` on `connection`.
    ///
    /// # Type Parameters
    ///
    /// * `'connection` - The lifetime of the connection borrowed by the transaction.
    ///
    /// # Returns
    ///
    /// The transaction on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::RawSql::execute`]'s errors.
    /// * [`sqlx::Acquire::begin`]'s errors.
    async fn begin_at_isolation_level<'connection>(
        connection: &'connection mut MySqlConnection,
        isolation_level: &str,
    ) -> Result<Transaction<'connection, MySql>, sqlx::Error> {
        sqlx::raw_sql(&format!(
            "SET TRANSACTION ISOLATION LEVEL {isolation_level};"
        ))
        .execute(&mut *connection)
        .await?;
        connection.begin().await
    }

    /// Sets `innodb_snapshot_isolation` on `connection`, starts a transaction with a consistent
    /// snapshot on it, and reads `holder`'s fence row in that snapshot.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::RawSql::execute`]'s errors.
    /// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the variable does not take the value, or if the snapshot's fence row does not hold
    /// `holder`'s session.
    async fn begin_snapshot_and_read_the_fence(
        connection: &mut MySqlConnection,
        is_snapshot_isolation_on: bool,
        holder: &MariaDbStorageConnector,
    ) -> Result<(), sqlx::Error> {
        sqlx::raw_sql(&format!(
            "SET SESSION innodb_snapshot_isolation = {};",
            if is_snapshot_isolation_on {
                "ON"
            } else {
                "OFF"
            }
        ))
        .execute(&mut *connection)
        .await?;
        let snapshot_isolation: i64 = sqlx::query_scalar("SELECT @@innodb_snapshot_isolation;")
            .fetch_one(&mut *connection)
            .await?;
        assert_eq!(snapshot_isolation == 1, is_snapshot_isolation_on);
        sqlx::raw_sql("START TRANSACTION WITH CONSISTENT SNAPSHOT;")
            .execute(&mut *connection)
            .await?;
        let seen_session_id: SessionId =
            sqlx::query_scalar("SELECT `session_id` FROM `storage_fence` WHERE `id` = ?;")
                .bind(holder.fence_id)
                .fetch_one(&mut *connection)
                .await?;
        assert_eq!(seen_session_id, holder.session_id());
        Ok(())
    }

    /// Checks that a stale `write` from an older snapshot wrote nothing: with snapshot isolation it
    /// fails with errno 1020; without it, the register fails with errno 1048 and the other writes
    /// match no row.
    ///
    /// # Panics
    ///
    /// Panics if `result` is not the expected outcome.
    fn assert_stale_write_wrote_nothing(
        result: &Result<u64, DbError>,
        write: StaleWrite,
        is_snapshot_isolation_on: bool,
    ) {
        const MYSQL_ER_CHECKREAD: u16 = 1020;
        const MYSQL_ER_BAD_NULL_ERROR: u16 = 1048;

        let expected_error_number = if is_snapshot_isolation_on {
            Some(MYSQL_ER_CHECKREAD)
        } else if write == StaleWrite::Register {
            Some(MYSQL_ER_BAD_NULL_ERROR)
        } else {
            None
        };
        match (result, expected_error_number) {
            (Ok(result), None) => {
                assert_eq!(*result, 0, "{write:?}");
            }
            (Err(DbError::Sql(e)), Some(expected_error_number))
                if has_mysql_error_number(e, expected_error_number) => {}
            (result, expected_error_number) => panic!(
                "{write:?} with snapshot isolation {is_snapshot_isolation_on}: expected error \
                 number {expected_error_number:?}, got {result:?}"
            ),
        }
    }
}
