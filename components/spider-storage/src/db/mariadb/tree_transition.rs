use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::io::SerializedTaskOutputs;
use spider_map_aggregator::result::Outcome;
use spider_map_aggregator::result::pairs_to_bytes;
use sqlx::MySql;
use sqlx::MySqlConnection;
use sqlx::QueryBuilder;
use sqlx::mysql::MySqlQueryResult;

use crate::config::PayloadTransport;
use crate::db::ChildJobInsertion;
use crate::db::DbError;
use crate::db::JobStateUpdate;
use crate::db::TreeTransition;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::SELECT_MAX_ALLOWED_PACKET_QUERY;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchError;
use crate::db::mariadb::batch::BatchPlanItem;
use crate::db::mariadb::batch::BatchResults;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementLength;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::batch_budget;
use crate::db::mariadb::batch::plan_batches;
use crate::db::mariadb::batch::rendered_len;
use crate::db::mariadb::fence::FencePredicate;
use crate::db::mariadb::job::make_maps_final;
use crate::db::mariadb::job::map_aggregator_insertions;
use crate::db::mariadb::job::store_map_outcome;
use crate::db::mariadb::manual_transaction::COMMIT_STATEMENT;
use crate::db::mariadb::manual_transaction::ManualTransaction;
use crate::db::mariadb::mysql_error::is_connection_loss;
use crate::db::mariadb::mysql_error::is_duplicate_entry;
use crate::db::mariadb::mysql_error::is_payload_rejection;
use crate::db::mariadb::schema::DepthColumn;
use crate::db::mariadb::schema::JOBS_TABLE_NAME;
use crate::db::mariadb::schema::STORAGE_FENCE_TABLE_NAME;
use crate::db::mariadb::slow_command::watch_command;

/// A tree transition checked against the database's payload limits and cut into the statements that
/// write it.
pub struct PreparedTreeTransition {
    write: PreparedWrite,
}

impl PreparedTreeTransition {
    /// Factory function.
    ///
    /// Groups the updates of `transition` into guarded statements (see [`UpdateStatement::group`])
    /// and cuts its child insertions into insertion chunks (see [`chunk_child_insertions`]), both
    /// within `max_payload` and `max_row_payload`, to be written by `payload_transport`. Takes what
    /// the updates change in aggregators of maps out of them (see [`MapUpdates::take_from`]).
    ///
    /// # Returns
    ///
    /// The prepared transition on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`MapUpdates::take_from`]'s errors.
    /// * [`UpdateStatement::group`]'s errors.
    /// * [`chunk_child_insertions`]'s errors.
    pub(super) fn new(
        mut transition: TreeTransition,
        max_payload: u64,
        max_row_payload: u64,
        payload_transport: PayloadTransport,
    ) -> Result<Self, DbError> {
        let map_updates = MapUpdates::take_from(&mut transition.updates, max_row_payload)?;
        let mut updates = UpdateStatement::group(transition.updates, max_payload, max_row_payload)?;
        let insert_chunks =
            chunk_child_insertions(transition.child_insertions, max_payload, max_row_payload)?;
        let write = if insert_chunks.is_empty()
            && map_updates.is_empty()
            && let [statement] = updates.as_slice()
            && statement.rows.len() == 1
        {
            PreparedWrite::SingleRowUpdate(updates.pop().expect("one statement should exist"))
        } else {
            PreparedWrite::Transaction {
                updates,
                insert_chunks,
                map_updates,
                budget: batch_budget(max_payload),
                payload_transport,
            }
        };
        Ok(Self { write })
    }

    /// Binds the child job rows of the transition to `child_ids`, in order, and the updates of their
    /// parents to the IDs of their continuations. Unless the transition
    /// writes one row in one autocommit statement, plans the round trips of its write by the
    /// payload transport that prepared it (see [`plan_transaction_write`]) within the batch budget
    /// of the payload limit that prepared it (see [`batch_budget`]), from the lengths of its
    /// statements, without rendering them.
    ///
    /// # Returns
    ///
    /// The bound transition on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ensure_no_child_ids`]'s errors.
    /// * [`bind_child_ids`]'s errors.
    /// * [`bind_continuation_ids`]'s errors.
    pub(super) fn bind_child_ids(
        self,
        child_ids: &[JobId],
    ) -> Result<BoundTreeTransition, DbError> {
        let write = match self.write {
            PreparedWrite::SingleRowUpdate(statement) => {
                ensure_no_child_ids(child_ids)?;
                BoundWrite::SingleRowUpdate(statement)
            }
            PreparedWrite::Transaction {
                mut updates,
                insert_chunks,
                map_updates,
                budget,
                payload_transport,
            } => {
                let insert_chunks = bind_child_ids(insert_chunks, child_ids)?;
                bind_continuation_ids(&mut updates, &insert_chunks)?;
                BoundWrite::Transaction(plan_transaction_write(
                    updates,
                    insert_chunks,
                    map_updates,
                    budget,
                    payload_transport,
                ))
            }
        };
        Ok(BoundTreeTransition { write })
    }
}

/// A prepared tree transition whose child job rows are bound to their IDs.
pub struct BoundTreeTransition {
    write: BoundWrite,
}

/// An open tree transition: a bound tree transition that, unless it writes in one autocommit
/// statement, holds an open, fenced database transaction.
pub struct OpenTreeTransition {
    write: OpenWrite,
}

impl MariaDbStorageConnector {
    /// Opens `bound`: unless it writes one row in one autocommit statement, begins a transaction
    /// and checks this connector's session fence in it, in one round trip. A transition with maps
    /// runs under `READ COMMITTED`, because the gap locks of two concurrent transitions on the rows
    /// of their aggregators could deadlock otherwise.
    ///
    /// # Returns
    ///
    /// The open transition on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::begin_fenced_transaction`]'s errors.
    /// * [`Self::begin_fenced_read_committed_transaction`]'s errors.
    pub(super) async fn open_bound_tree_transition(
        &self,
        bound: BoundTreeTransition,
    ) -> Result<OpenTreeTransition, DbError> {
        let write = match bound.write {
            BoundWrite::SingleRowUpdate(statement) => OpenWrite::SingleRowUpdate(statement),
            BoundWrite::Transaction(write) => {
                let transaction = if write.map_writes.is_empty() {
                    self.begin_fenced_transaction().await?
                } else {
                    self.begin_fenced_read_committed_transaction().await?
                };
                OpenWrite::Transaction { transaction, write }
            }
        };
        Ok(OpenTreeTransition { write })
    }

    /// Writes `open`: its one guarded row update as one autocommit statement with the fence in the
    /// statement, or its job state updates and then its child job rows in its transaction, which it
    /// commits, in the steps that [`plan_transaction_write`] planned. The `COMMIT` rides on the
    /// last batch of child job rows if the plan says so, and is sent alone otherwise.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError`] if the batch that carries the `COMMIT`, or the `COMMIT`, fails (see
    ///   [`InsertBatch::read`] and [`ManualTransaction::commit`]), as
    ///   [`Self::classify_write_failure`] classifies the failure.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::apply_single_row_update_in_statement`]'s errors.
    /// * [`WriteStep::execute`]'s errors, as [`DbError`], which [`Self::classify_write_failure`]
    ///   classifies: a failed child job insertion becomes [`DbError::PayloadRejected`] if the
    ///   database rejects its payload as too large, or if the connection breaks before the database
    ///   returned any result of a command whose packet exceeds the database's current
    ///   `max_allowed_packet`, [`DbError::CorruptedDbState`] if a child's ID is the ID of an
    ///   existing job, and [`DbError::Sql`] otherwise. Every other error is returned unchanged.
    pub(super) async fn write_open_tree_transition(
        &self,
        open: OpenTreeTransition,
    ) -> Result<(), DbError> {
        let (mut transaction, write) = match open.write {
            OpenWrite::SingleRowUpdate(statement) => {
                return self.apply_single_row_update_in_statement(&statement).await;
            }
            OpenWrite::Transaction { transaction, write } => (transaction, write),
        };
        for step in &write.steps {
            if let Err(failure) = step.execute(&mut transaction).await {
                drop(transaction);
                return Err(self.classify_write_failure(failure).await);
            }
        }
        write.map_writes.execute(&mut transaction).await?;
        crate::test_hooks::step("transition:before-commit");
        let committed = match &write.commit_batch {
            Some(batch) => {
                let rendered = batch.render();
                let command_len =
                    rendered_len([rendered.len(), COMMIT_STATEMENT.len()].into_iter());
                transaction
                    .commit(Some(&rendered), |results| batch.read(results, command_len))
                    .await
            }
            None => {
                transaction
                    .commit(None, |_| Ok::<(), WriteFailure>(()))
                    .await
            }
        };
        match committed {
            Ok(()) => {
                crate::test_hooks::step("transition:committed");
                Ok(())
            }
            Err(failure) => Err(self.classify_write_failure(failure).await),
        }
    }

    /// Classifies `failure`, the failure of a step of a transaction's write whose transaction is
    /// already dropped. If a child job insertion failed because the connection broke, this re-reads
    /// the database's `max_allowed_packet` on another pooled connection to decide whether the
    /// database rejected the insertion's packet as too large.
    ///
    /// # Returns
    ///
    /// The error of a failed child job insertion as [`ChildInsertionFailure::classify`] classifies
    /// it, with the re-read `max_allowed_packet` if the classification needs it and reading it
    /// succeeds, or else any other error of `failure` unchanged.
    async fn classify_write_failure(&self, failure: WriteFailure) -> DbError {
        let failure = match failure {
            WriteFailure::Db(error) => return error,
            WriteFailure::ChildInsertion(failure) => failure,
        };
        if !failure.needs_max_allowed_packet() {
            return failure.classify(None);
        }
        let max_allowed_packet = sqlx::query_scalar::<_, u64>(SELECT_MAX_ALLOWED_PACKET_QUERY)
            .fetch_one(&self.pool)
            .await
            .ok();
        failure.classify(max_allowed_packet)
    }

    /// Writes `statement`, a guarded update of one row, as one autocommit statement with the fence
    /// in the statement (see [`Self::build_single_row_update_query`]).
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::Pool::acquire`]'s errors.
    /// * [`Self::execute_fenced_update_statement`]'s errors.
    /// * [`Self::probe_fence`]'s errors, if the statement matched no row.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors, if the statement matched no row
    ///   while the fence holds this connector's session.
    async fn apply_single_row_update_in_statement(
        &self,
        statement: &UpdateStatement,
    ) -> Result<(), DbError> {
        let mut connection = self.pool.acquire().await?;
        let matched_rows = self
            .execute_fenced_update_statement(&mut connection, statement)
            .await?;
        let Err(guard_miss) = statement.ensure_every_row_matched(matched_rows) else {
            return Ok(());
        };

        self.probe_fence(&mut connection).await?;
        Err(guard_miss)
    }

    /// Runs `statement` on `connection`, with the fence in the statement (see
    /// [`Self::build_single_row_update_query`]).
    ///
    /// # Returns
    ///
    /// The number of rows that the statement matched on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`watch_command`]'s errors.
    async fn execute_fenced_update_statement(
        &self,
        connection: &mut MySqlConnection,
        statement: &UpdateStatement,
    ) -> Result<u64, DbError> {
        let mut query_builder = self.build_single_row_update_query(statement);
        let done = watch_command(
            "single_row_update",
            statement.kind(),
            None,
            query_builder.build().execute(connection),
            |done: &MySqlQueryResult| Some(done.rows_affected()),
        )
        .await?;
        Ok(done.rows_affected())
    }

    /// Builds `statement` as an autocommit statement that requires that the fence row holds this
    /// connector's session, and takes a shared lock on that row.
    ///
    /// # Type Parameters
    ///
    /// * `'statement_lifetime` - The lifetime of `statement`, which the returned query builder
    ///   borrows.
    ///
    /// # Returns
    ///
    /// The query builder holding the statement's SQL text and binds.
    fn build_single_row_update_query<'statement_lifetime>(
        &self,
        statement: &'statement_lifetime UpdateStatement,
    ) -> QueryBuilder<'statement_lifetime, MySql> {
        statement.build_query(Some(self.fence()))
    }
}

/// The maximum batching target for a statement's payload. A single row may exceed this target.
pub(super) const MAX_STATEMENT_PAYLOAD: u64 = 4 * 1024 * 1024;

/// The bytes reserved for an `UPDATE` statement's SQL, IDs, states, and protocol overhead.
pub(super) const MAX_STATEMENT_OVERHEAD: u64 = 64 * 1024;

/// The maximum number of IDs in one statement's `IN` list.
pub(super) const IN_LIST_MAX_IDS: usize = 500;

/// Renders the guarded update of `job_ids` from `from` to `to`, which sets the same `outputs` on
/// each row if given, as a transaction's text batch runs it.
///
/// # Returns
///
/// The rendered statement.
///
/// # Panics
///
/// Panics if `job_ids` holds more than [`IN_LIST_MAX_IDS`] IDs.
#[cfg(test)]
pub(super) fn guarded_update_text(
    from: JobState,
    to: JobState,
    job_ids: &[JobId],
    outputs: Option<&[u8]>,
) -> Statement {
    assert!(
        job_ids.len() <= IN_LIST_MAX_IDS,
        "one guarded update should fit its rows"
    );
    let rows = job_ids
        .iter()
        .map(|job_id| UpdateRow {
            job_id: *job_id,
            serialized_outputs: outputs.map(<[u8]>::to_vec),
            serialized_aggregator_state: None,
            continuation_id: None,
        })
        .collect();
    UpdateStatement {
        from,
        to,
        error_message: None,
        rows,
    }
    .to_text_statement()
    .expect("an update without an error message should have a text")
}

/// Renders the child job insertion of `rows`, each insertion under its ID, as a transaction's text
/// batch runs it.
///
/// # Returns
///
/// The rendered statement.
///
/// # Panics
///
/// Panics if an insertion's depth doesn't fit in the `depth` column.
#[cfg(test)]
pub(super) fn child_insertion_text(rows: Vec<(JobId, ChildJobInsertion)>) -> Statement {
    let chunk: Vec<ChildJobRow> = rows
        .into_iter()
        .map(|(id, insertion)| ChildJobRow {
            id,
            depth: DepthColumn::try_from(insertion.depth)
                .expect("the child's depth should fit in the `depth` column"),
            insertion,
        })
        .collect();
    write_child_insertion_text(&chunk)
}

/// The most bytes of SQL text of a text batch that holds only one statement, a statement with a
/// payload, and that the `COMMIT` doesn't ride on: such a statement with a longer text is sent as a
/// prepared statement instead.
const SOLO_TEXT_LIMIT: usize = 8 * 1024;

/// The start of a job state update, up to the new state.
const UPDATE_PREFIX: &str = formatcp!(
    "UPDATE `{table}` FORCE INDEX (PRIMARY) SET `state` = ",
    table = JOBS_TABLE_NAME,
);

/// The column of a job state update that takes the outputs of its rows.
const OUTPUTS_COLUMN: &str = "`serialized_job_outputs`";

/// The column of a job state update that takes the aggregator states of its rows.
const AGGREGATOR_STATE_COLUMN: &str = "`serialized_aggregator_state`";

/// The end of the assignment to [`AGGREGATOR_STATE_COLUMN`], which keeps the aggregator state of the
/// rows that get none.
const AGGREGATOR_STATE_CASE_END: &str = formatcp!(" ELSE {AGGREGATOR_STATE_COLUMN} END");

/// The start of the assignment of a job state update that names the continuations of its rows.
const CONTINUATION_CASE_START: &str = ", `continuation_id` = CASE `id`";

/// The end of the assignment of [`CONTINUATION_CASE_START`], which leaves the rows that get no
/// continuation as they are.
const CONTINUATION_CASE_END: &str = " ELSE `continuation_id` END";

/// The assignment of a job state update that sets the end time of a job that becomes terminal.
const ENDED_AT_ASSIGNMENT: &str = ", `ended_at` = CURRENT_TIMESTAMP";

/// The start of a multi-row child job `INSERT`, up to its `VALUES`.
const CHILD_INSERTION_PREFIX: &str = formatcp!(
    "INSERT INTO `{table}` (`id`, `resource_group_id`, `parent_id`, `root_id`, `depth`, `state`, \
     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) ",
    table = JOBS_TABLE_NAME,
);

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
                continuation_id: None,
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
            AGGREGATOR_STATE_CASE_END,
            |row| row.serialized_aggregator_state.as_deref(),
        );
        if self.has_continuation() {
            query_builder.push(CONTINUATION_CASE_START);
            for (job_id, continuation_id) in self.continuations() {
                query_builder
                    .push(" WHEN ")
                    .push_bind(job_id)
                    .push(" THEN ")
                    .push_bind(continuation_id);
            }
            query_builder.push(CONTINUATION_CASE_END);
        }
        if let Some(error_message) = &self.error_message {
            query_builder
                .push(", `error_message` = ")
                .push_bind(error_message);
        }
        if self.to.is_terminal() {
            query_builder.push(ENDED_AT_ASSIGNMENT);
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

    /// Renders the statement, as it runs in a transaction, for a text batch, unless it carries an
    /// error message (see [`Self::write_text`]).
    ///
    /// # Returns
    ///
    /// The rendered statement, or `None` if the statement carries an error message.
    fn to_text_statement(&self) -> Option<Statement> {
        self.write_text()
    }

    /// # Returns
    ///
    /// The number of bytes of [`Self::to_text_statement`]'s statement, computed without rendering
    /// it, or `None` if the statement carries an error message.
    fn text_len(&self) -> Option<usize> {
        self.write_text::<StatementLength>()
            .map(StatementLength::get)
    }

    /// Writes the statement as it runs in a transaction, for a text batch, unless it carries an
    /// error message: [`Self::build_query`]'s statement without a fence, with its IDs and states as
    /// literals and its outputs and aggregator states as hexadecimal literals.
    ///
    /// # Type Parameters
    ///
    /// * `TextType` - What the statement is written as: its text or only its length.
    ///
    /// # Returns
    ///
    /// The written statement, or `None` if the statement carries an error message.
    fn write_text<TextType: StatementText>(&self) -> Option<TextType> {
        if self.error_message.is_some() {
            return None;
        }
        let mut text = TextType::new(self.kind(), UPDATE_PREFIX).job_state(self.to);
        text = self.write_column_assignment(text, OUTPUTS_COLUMN, " END", |row| {
            row.serialized_outputs.as_deref()
        });
        text = self.write_column_assignment(
            text,
            AGGREGATOR_STATE_COLUMN,
            AGGREGATOR_STATE_CASE_END,
            |row| row.serialized_aggregator_state.as_deref(),
        );
        if self.has_continuation() {
            text = text.sql(CONTINUATION_CASE_START);
            for (job_id, continuation_id) in self.continuations() {
                text = text
                    .sql(" WHEN ")
                    .id(job_id)
                    .sql(" THEN ")
                    .id(continuation_id);
            }
            text = text.sql(CONTINUATION_CASE_END);
        }
        if self.to.is_terminal() {
            text = text.sql(ENDED_AT_ASSIGNMENT);
        }
        text = text.sql(" WHERE `id` IN (");
        text = write_id_list(text, self.rows.iter().map(|row| row.job_id));
        Some(text.sql(") AND `state` = ").job_state(self.from))
    }

    /// Writes the assignment to `column` that [`Self::push_column_assignment`] appends, with the IDs
    /// as decimal literals and the payloads as hexadecimal literals.
    ///
    /// # Type Parameters
    ///
    /// * `TextType` - What the statement is written as: its text or only its length.
    ///
    /// # Returns
    ///
    /// `text` followed by the assignment, or `text` if no row has a `payload`.
    fn write_column_assignment<TextType: StatementText>(
        &self,
        mut text: TextType,
        column: &'static str,
        case_end: &'static str,
        payload: impl Fn(&UpdateRow) -> Option<&[u8]>,
    ) -> TextType {
        let mut has_payload = false;
        for row in &self.rows {
            let Some(payload) = payload(row) else {
                continue;
            };
            if !has_payload {
                text = text.sql(", ").sql(column).sql(" = CASE `id`");
                has_payload = true;
            }
            text = text.sql(" WHEN ").id(row.job_id).sql(" THEN ").hex(payload);
        }
        if has_payload {
            text = text.sql(case_end);
        }
        text
    }

    /// # Returns
    ///
    /// Whether the statement names the continuation of any of its rows.
    fn has_continuation(&self) -> bool {
        self.continuations().next().is_some()
    }

    /// # Returns
    ///
    /// The ID of each row that gets a continuation, and the continuation's ID.
    fn continuations(&self) -> impl Iterator<Item = (JobId, JobId)> {
        self.rows
            .iter()
            .filter_map(|row| row.continuation_id.map(|id| (row.job_id, id)))
    }

    /// # Returns
    ///
    /// The statement's kind: an update of an error message if it carries one, or else an update of
    /// outputs if it carries them or an aggregator state, or else a plain update.
    fn kind(&self) -> StatementKind {
        if self.error_message.is_some() {
            return StatementKind::UpdateErrorMessage;
        }
        if self.rows.iter().any(UpdateRow::has_payload) {
            StatementKind::UpdateOutputs
        } else {
            StatementKind::Update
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

    /// The child that the row names as the job's continuation, known once the child rows are bound
    /// to their IDs.
    continuation_id: Option<JobId>,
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

    /// # Returns
    ///
    /// Whether the row carries outputs or an aggregator state.
    const fn has_payload(&self) -> bool {
        self.serialized_outputs.is_some() || self.serialized_aggregator_state.is_some()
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

/// How a prepared tree transition writes: one guarded row update in one autocommit statement, or
/// any statements in one transaction, sent by `payload_transport`, whose text batches fit `budget`.
enum PreparedWrite {
    SingleRowUpdate(UpdateStatement),
    Transaction {
        updates: Vec<UpdateStatement>,
        insert_chunks: Vec<Vec<PreparedChildRow>>,
        map_updates: MapUpdates,
        budget: usize,
        payload_transport: PayloadTransport,
    },
}

/// How a tree transition whose child job rows are bound to their IDs writes: one guarded row update
/// in one autocommit statement, or any statements in one transaction.
enum BoundWrite {
    SingleRowUpdate(UpdateStatement),
    Transaction(TransactionWrite),
}

/// How an open tree transition writes: one guarded row update in one autocommit statement, or its
/// statements in its open, fenced transaction.
enum OpenWrite {
    SingleRowUpdate(UpdateStatement),
    Transaction {
        transaction: ManualTransaction,
        write: TransactionWrite,
    },
}

/// The statements of a tree transition that writes in one transaction, in the round trips that run
/// them: its job state updates, then its child job insertions, then its writes to the rows of
/// aggregators of maps, and then the `COMMIT`, which rides on the last batch of child job insertions
/// if `commit_batch` holds it. There is no `commit_batch` if there are `map_writes`.
struct TransactionWrite {
    steps: Vec<WriteStep>,
    map_writes: MapWrites,
    commit_batch: Option<InsertBatch>,
}

/// What the job state updates of a tree transition change in the rows of aggregators of maps.
#[derive(Default)]
struct MapUpdates {
    /// The jobs that define the aggregators, the aggregators' positions among those that each
    /// defines, and what their maps leave behind instead of their pairs.
    outcomes: Vec<(JobId, u16, Outcome)>,

    /// The jobs whose maps become final, and the positions of their aggregators.
    final_maps: Vec<(JobId, Vec<u16>)>,
}

impl MapUpdates {
    /// Takes what `updates` change in the rows of aggregators of maps out of them.
    ///
    /// # Returns
    ///
    /// The changes on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::OutputsTooLarge`] if what a map leaves behind exceeds `max_row_payload`.
    fn take_from(updates: &mut [JobStateUpdate], max_row_payload: u64) -> Result<Self, DbError> {
        let mut map_updates = Self::default();
        for update in updates {
            let job_id = update.job_id;
            for (position, outcome) in std::mem::take(&mut update.map_outcomes) {
                let size = match &outcome {
                    Outcome::KeyCount(_) => 0,
                    Outcome::Top(pairs) => pairs_to_bytes(pairs).len() as u64,
                };
                if size > max_row_payload {
                    return Err(DbError::OutputsTooLarge {
                        job_id,
                        size,
                        limit: max_row_payload,
                    });
                }
                map_updates.outcomes.push((job_id, position, outcome));
            }
            let final_positions = std::mem::take(&mut update.final_map_positions);
            if !final_positions.is_empty() {
                map_updates.final_maps.push((job_id, final_positions));
            }
        }
        Ok(map_updates)
    }

    /// # Returns
    ///
    /// Whether nothing changes.
    const fn is_empty(&self) -> bool {
        self.outcomes.is_empty() && self.final_maps.is_empty()
    }
}

/// What a tree transition writes to the rows of aggregators of maps.
#[derive(Default)]
struct MapWrites {
    /// The child jobs that define aggregators of maps, and the positions of these aggregators.
    child_maps: Vec<(JobId, Vec<u16>)>,

    updates: MapUpdates,
}

impl MapWrites {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The insertions of the rows of the aggregators of maps that the child jobs of `insert_chunks`
    /// define, and `updates`.
    fn new(insert_chunks: &[Vec<ChildJobRow>], updates: MapUpdates) -> Self {
        let child_maps = insert_chunks
            .iter()
            .flatten()
            .map(|row| {
                let submission = &row.insertion.compressed_job_submission;
                (row.id, submission.map_positions().to_vec())
            })
            .filter(|(_, positions)| !positions.is_empty())
            .collect();
        Self {
            child_maps,
            updates,
        }
    }

    /// # Returns
    ///
    /// Whether there is nothing to write.
    const fn is_empty(&self) -> bool {
        self.child_maps.is_empty() && self.updates.is_empty()
    }

    /// Runs the writes in `transaction`, after the job state updates and child job insertions of
    /// the transition.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::execute_prepared`]'s errors.
    /// * [`store_map_outcome`]'s errors.
    /// * [`make_maps_final`]'s errors.
    async fn execute(&self, transaction: &mut ManualTransaction) -> Result<(), DbError> {
        let child_maps: Vec<_> = self
            .child_maps
            .iter()
            .map(|(child_id, positions)| (*child_id, positions.as_slice()))
            .collect();
        for mut insertion in map_aggregator_insertions(&child_maps) {
            transaction
                .execute_prepared(
                    StatementKind::InsertAggregators,
                    insertion.build().persistent(false),
                )
                .await?;
        }
        for (job_id, position, outcome) in &self.updates.outcomes {
            store_map_outcome(transaction, *job_id, *position, outcome).await?;
        }
        for (job_id, positions) in &self.updates.final_maps {
            make_maps_final(transaction, *job_id, positions).await?;
        }
        Ok(())
    }
}

/// One round trip of a transaction's write, before its `COMMIT`.
enum WriteStep {
    UpdateBatch(UpdateBatch),
    PreparedUpdate(UpdateStatement),
    InsertBatch(InsertBatch),
    PreparedInsert(Vec<ChildJobRow>),
}

impl WriteStep {
    /// Runs the step in `transaction` and checks, in order, that each of its updates matched every
    /// one of its rows and that each of its child job insertions inserted every one of its rows.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`WriteFailure::ChildInsertion`] if the prepared child job insertion fails.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::run`]'s errors.
    /// * [`UpdateBatch::read`]'s errors.
    /// * [`InsertBatch::read`]'s errors.
    /// * [`ManualTransaction::execute_prepared`]'s errors, other than a failure of a child job
    ///   insertion.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors, as [`WriteFailure::Db`].
    /// * [`ensure_every_child_inserted`]'s errors, as [`WriteFailure::Db`].
    async fn execute(&self, transaction: &mut ManualTransaction) -> Result<(), WriteFailure> {
        match self {
            Self::UpdateBatch(batch) => {
                transaction
                    .run(&batch.render(), |results| batch.read(results))
                    .await
            }
            Self::PreparedUpdate(statement) => {
                let done = transaction
                    .execute_prepared(statement.kind(), statement.build_query(None).build())
                    .await?;
                statement
                    .ensure_every_row_matched(done.rows_affected())
                    .map_err(WriteFailure::Db)
            }
            Self::InsertBatch(batch) => {
                let rendered = batch.render();
                let command_len = rendered.len();
                transaction
                    .run(&rendered, |results| batch.read(results, command_len))
                    .await
            }
            Self::PreparedInsert(chunk) => {
                let done = match transaction
                    .execute_prepared(
                        StatementKind::InsertChildren,
                        build_child_insertion_query(chunk).build(),
                    )
                    .await
                {
                    Ok(done) => done,
                    Err(BatchError::Sql(error)) => {
                        return Err(WriteFailure::ChildInsertion(ChildInsertionFailure {
                            packet: InsertionPacket::prepared(chunk),
                            error,
                        }));
                    }
                    Err(error) => return Err(error.into()),
                };
                ensure_every_child_inserted(chunk, done.rows_affected()).map_err(WriteFailure::Db)
            }
        }
    }
}

/// Consecutive job state updates without an error message, sent as one text batch of their
/// statements, which is `len` bytes long.
struct UpdateBatch {
    statements: Vec<UpdateStatement>,
    len: usize,
}

impl UpdateBatch {
    /// # Returns
    ///
    /// The batch of the updates' rendered statements.
    ///
    /// # Panics
    ///
    /// Panics if an update carries an error message.
    fn render(&self) -> Batch {
        let batch = Batch::new(
            self.statements
                .iter()
                .map(|statement| {
                    statement
                        .to_text_statement()
                        .expect("a batched update should carry no error message")
                })
                .collect(),
        );
        debug_assert!(
            batch.len() == self.len,
            "a batch's rendered length should be its planned length"
        );
        batch
    }

    /// Reads the batch's results and checks, in order, that each update matched every one of its
    /// rows.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`BatchResults::next`]'s errors.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors.
    fn read(&self, results: &mut BatchResults) -> Result<(), WriteFailure> {
        for statement in &self.statements {
            statement.ensure_every_row_matched(results.next()?.rows_affected())?;
        }
        Ok(())
    }
}

/// Consecutive child job insertions, sent as one text batch of their statements, which is `len`
/// bytes long without a `COMMIT` that rides on it.
struct InsertBatch {
    chunks: Vec<Vec<ChildJobRow>>,
    len: usize,
}

impl InsertBatch {
    /// # Returns
    ///
    /// The batch of the insertions' rendered statements.
    fn render(&self) -> Batch {
        let batch = Batch::new(
            self.chunks
                .iter()
                .map(|chunk| write_child_insertion_text(chunk))
                .collect(),
        );
        debug_assert!(
            batch.len() == self.len,
            "a batch's rendered length should be its planned length"
        );
        batch
    }

    /// Reads the batch's results, of a command of `command_len` bytes of SQL text, and checks, in
    /// order, that each insertion inserted every one of its rows.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ensure_every_child_inserted`]'s errors.
    /// * [`BatchResults::next`]'s errors, as [`WriteFailure::ChildInsertion`], whose packet is the
    ///   command's if the database returned no result of the batch before the failed insertion, and
    ///   accepted otherwise.
    fn read(&self, results: &mut BatchResults, command_len: usize) -> Result<(), WriteFailure> {
        for (index, chunk) in self.chunks.iter().enumerate() {
            let result = results.next().map_err(|error| {
                WriteFailure::ChildInsertion(ChildInsertionFailure {
                    packet: if index == 0 {
                        InsertionPacket::Batch { len: command_len }
                    } else {
                        InsertionPacket::Accepted
                    },
                    error,
                })
            })?;
            ensure_every_child_inserted(chunk, result.rows_affected())?;
        }
        Ok(())
    }
}

/// How a step of a transaction's write failed.
#[derive(Debug)]
enum WriteFailure {
    /// A child job insertion failed, which the caller classifies once the transaction is dropped.
    ChildInsertion(ChildInsertionFailure),

    Db(DbError),
}

impl From<DbError> for WriteFailure {
    fn from(error: DbError) -> Self {
        Self::Db(error)
    }
}

impl From<BatchError> for WriteFailure {
    fn from(error: BatchError) -> Self {
        Self::Db(error.into())
    }
}

impl From<sqlx::Error> for WriteFailure {
    fn from(error: sqlx::Error) -> Self {
        Self::Db(DbError::Sql(error))
    }
}

/// A child job insertion that failed with `error`, and the packet that it was sent in.
#[derive(Debug)]
struct ChildInsertionFailure {
    packet: InsertionPacket,
    error: sqlx::Error,
}

impl ChildInsertionFailure {
    /// # Returns
    ///
    /// Whether [`Self::classify`] needs the database's current `max_allowed_packet`: whether the
    /// connection broke, the error is neither a payload rejection nor a duplicate entry, and the
    /// database may not have accepted the insertion's packet.
    fn needs_max_allowed_packet(&self) -> bool {
        !is_payload_rejection(&self.error)
            && !is_duplicate_entry(&self.error)
            && is_connection_loss(&self.error)
            && !matches!(self.packet, InsertionPacket::Accepted)
    }

    /// Classifies the failure with `max_allowed_packet`, the database's current
    /// `max_allowed_packet`, if known.
    ///
    /// # Returns
    ///
    /// * [`DbError::PayloadRejected`] wrapping the error if:
    ///   * The database rejected the insertion's payload as too large.
    ///   * The connection broke and the insertion's packet exceeds `max_allowed_packet` (see
    ///     [`InsertionPacket::exceeds_max_allowed_packet`]).
    /// * [`DbError::CorruptedDbState`] if a child's ID is the ID of an existing job.
    /// * [`DbError::Sql`] wrapping the error otherwise, including if `max_allowed_packet` is
    ///   `None`.
    fn classify(self, max_allowed_packet: Option<u64>) -> DbError {
        let Self { packet, error } = self;
        if is_payload_rejection(&error) {
            return DbError::PayloadRejected(error);
        }
        if is_duplicate_entry(&error) {
            return DbError::CorruptedDbState(format!(
                "a child job's ID was handed out twice: {error}"
            ));
        }
        if is_connection_loss(&error)
            && max_allowed_packet.is_some_and(|max_allowed_packet| {
                packet.exceeds_max_allowed_packet(max_allowed_packet)
            })
        {
            return DbError::PayloadRejected(error);
        }
        DbError::Sql(error)
    }
}

/// The packet that a failed child job insertion was sent in.
#[derive(Debug, PartialEq, Eq)]
enum InsertionPacket {
    /// A prepared statement whose rows' [`ChildJobInsertion::payload_size`] sum up to `payload`.
    Prepared { payload: u64 },

    /// A text batch of `len` bytes of SQL text, of which the database returned no result.
    Batch { len: usize },

    /// A text batch of which the database returned a result, so it had accepted the packet.
    Accepted,
}

impl InsertionPacket {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The packet of the prepared child job insertion of `chunk`.
    fn prepared(chunk: &[ChildJobRow]) -> Self {
        Self::Prepared {
            payload: chunk.iter().map(ChildJobRow::payload_size).sum(),
        }
    }

    /// # Returns
    ///
    /// Whether the packet exceeds what a database whose `max_allowed_packet` is
    /// `max_allowed_packet` accepts: for a prepared statement, whether its payload exceeds
    /// `max_allowed_packet` less [`MAX_STATEMENT_OVERHEAD`]; for a text batch, whether its command,
    /// its SQL text after one byte of command header, exceeds `max_allowed_packet`; never for an
    /// accepted packet.
    fn exceeds_max_allowed_packet(&self, max_allowed_packet: u64) -> bool {
        match self {
            Self::Prepared { payload } => {
                *payload > max_allowed_packet.saturating_sub(MAX_STATEMENT_OVERHEAD)
            }
            Self::Batch { len } => {
                u64::try_from(*len).map_or(true, |len| len >= max_allowed_packet)
            }
            Self::Accepted => false,
        }
    }
}

/// A child job row of a prepared tree transition, before it is bound to its ID.
#[derive(Debug)]
struct PreparedChildRow {
    depth: DepthColumn,
    insertion: ChildJobInsertion,
}

impl PreparedChildRow {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The row of `insertion` on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`DepthColumn::try_from`]'s errors, as [`DbError::CorruptedDbState`], if the insertion's
    ///   depth doesn't fit in the `depth` column.
    fn new(insertion: ChildJobInsertion) -> Result<Self, DbError> {
        let depth = DepthColumn::try_from(insertion.depth).map_err(|_| {
            DbError::CorruptedDbState(format!(
                "a child of job `{}` has the depth {}, which doesn't fit in the `depth` column",
                insertion.parent_id, insertion.depth
            ))
        })?;
        Ok(Self { depth, insertion })
    }
}

/// A child job row of an open tree transition, bound to its ID.
struct ChildJobRow {
    id: JobId,
    depth: DepthColumn,
    insertion: ChildJobInsertion,
}

impl ChildJobRow {
    /// # Returns
    ///
    /// The row's [`ChildJobInsertion::payload_size`].
    fn payload_size(&self) -> u64 {
        self.insertion.payload_size()
    }
}

/// Checks `insertions` against `max_row_payload`, converts their depths, and cuts them into the
/// chunks of one multi-row child job `INSERT` each, by [`chunk_by_rows_and_payload`] over each
/// insertion's [`ChildJobInsertion::payload_size`].
///
/// # Returns
///
/// The rows of the chunks, in the order of `insertions`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::ChildTooLarge`] if any insertion's payload exceeds `max_row_payload`.
///
/// ## Forwarded from calls
///
/// * [`PreparedChildRow::new`]'s errors, if no insertion is too large.
fn chunk_child_insertions(
    insertions: Vec<ChildJobInsertion>,
    max_payload: u64,
    max_row_payload: u64,
) -> Result<Vec<Vec<PreparedChildRow>>, DbError> {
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
    let rows = insertions
        .into_iter()
        .map(PreparedChildRow::new)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(chunk_by_rows_and_payload(rows, max_payload, |row| {
        row.insertion.payload_size()
    }))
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
    rows: Vec<RowType>,
    max_payload: u64,
    row_payload: RowPayloadType,
) -> Vec<Vec<RowType>> {
    let mut chunks = Vec::new();
    let mut chunk = Vec::new();
    let mut payload: u64 = 0;
    for row in rows {
        let row_payload = row_payload(&row);
        if !chunk.is_empty()
            && (chunk.len() == IN_LIST_MAX_IDS || payload + row_payload > max_payload)
        {
            chunks.push(std::mem::take(&mut chunk));
            payload = 0;
        }
        payload += row_payload;
        chunk.push(row);
    }
    if !chunk.is_empty() {
        chunks.push(chunk);
    }
    chunks
}

/// Checks that `child_ids` is empty, as it must be for a transition without child insertions.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::ChildIdCountMismatch`] if `child_ids` is not empty.
const fn ensure_no_child_ids(child_ids: &[JobId]) -> Result<(), DbError> {
    if child_ids.is_empty() {
        return Ok(());
    }
    Err(DbError::ChildIdCountMismatch {
        num_child_ids: child_ids.len(),
        num_children: 0,
    })
}

/// Binds the rows of `insert_chunks` to `child_ids`, in order.
///
/// # Returns
///
/// The bound rows, in the chunks of `insert_chunks`, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::ChildIdCountMismatch`] if `child_ids` doesn't have exactly one ID per row.
fn bind_child_ids(
    insert_chunks: Vec<Vec<PreparedChildRow>>,
    child_ids: &[JobId],
) -> Result<Vec<Vec<ChildJobRow>>, DbError> {
    let num_children: usize = insert_chunks.iter().map(Vec::len).sum();
    if child_ids.len() != num_children {
        return Err(DbError::ChildIdCountMismatch {
            num_child_ids: child_ids.len(),
            num_children,
        });
    }
    let mut child_ids = child_ids.iter().copied();
    Ok(insert_chunks
        .into_iter()
        .map(|chunk| {
            chunk
                .into_iter()
                .zip(child_ids.by_ref())
                .map(|(row, id)| ChildJobRow {
                    id,
                    depth: row.depth,
                    insertion: row.insertion,
                })
                .collect()
        })
        .collect())
}

/// Makes the update of each parent of a continuation in `insert_chunks` name the continuation.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if `updates` doesn't update the parent of a continuation.
fn bind_continuation_ids(
    updates: &mut [UpdateStatement],
    insert_chunks: &[Vec<ChildJobRow>],
) -> Result<(), DbError> {
    for child in insert_chunks
        .iter()
        .flatten()
        .filter(|child| child.insertion.is_continuation)
    {
        let parent_id = child.insertion.parent_id;
        updates
            .iter_mut()
            .flat_map(|statement| &mut statement.rows)
            .find(|row| row.job_id == parent_id)
            .ok_or_else(|| {
                DbError::CorruptedDbState(format!(
                    "job `{parent_id}` gets a continuation without an update"
                ))
            })?
            .continuation_id = Some(child.id);
    }
    Ok(())
}

/// Builds the multi-row child job `INSERT` of `chunk`, which inserts each row under its ID in the
/// state of its insertion.
///
/// # Returns
///
/// The query builder holding the statement's SQL text and binds.
fn build_child_insertion_query(chunk: &[ChildJobRow]) -> QueryBuilder<'_, MySql> {
    let mut query_builder = QueryBuilder::<MySql>::new(CHILD_INSERTION_PREFIX);
    query_builder.push_values(chunk, |mut row_builder, row| {
        row_builder
            .push_bind(row.id)
            .push_bind(row.insertion.resource_group_id)
            .push_bind(row.insertion.parent_id)
            .push_bind(row.insertion.root_id)
            .push_bind(row.depth)
            .push_bind(row.insertion.state)
            .push_bind(
                row.insertion
                    .compressed_job_submission
                    .compressed_serialized_task_graph(),
            )
            .push_bind(
                row.insertion
                    .compressed_job_submission
                    .compressed_serialized_job_inputs(),
            );
    });
    query_builder.push(";");
    query_builder
}

/// Writes the multi-row child job `INSERT` of `chunk` for a text batch:
/// [`build_child_insertion_query`]'s statement with its IDs, depths and states as literals and its
/// payloads as hexadecimal literals.
///
/// # Type Parameters
///
/// * `TextType` - What the statement is written as: its text or only its length.
///
/// # Returns
///
/// The written statement.
fn write_child_insertion_text<TextType: StatementText>(chunk: &[ChildJobRow]) -> TextType {
    let mut text =
        TextType::new(StatementKind::InsertChildren, CHILD_INSERTION_PREFIX).sql("VALUES ");
    for (index, row) in chunk.iter().enumerate() {
        if index != 0 {
            text = text.sql(", ");
        }
        let submission = &row.insertion.compressed_job_submission;
        text = text
            .sql("(")
            .id(row.id)
            .sql(", ")
            .id(row.insertion.resource_group_id)
            .sql(", ")
            .id(row.insertion.parent_id)
            .sql(", ")
            .id(row.insertion.root_id)
            .sql(", ")
            .decimal(u64::from(row.depth))
            .sql(", ")
            .job_state(row.insertion.state)
            .sql(", ")
            .hex(submission.compressed_serialized_task_graph())
            .sql(", ")
            .hex(submission.compressed_serialized_job_inputs())
            .sql(")");
    }
    text
}

/// # Type Parameters
///
/// * `TextType` - What the statement is written as: its text or only its length.
///
/// # Returns
///
/// `text` followed by `job_ids` as decimal literals separated by `,`.
fn write_id_list<TextType: StatementText>(
    mut text: TextType,
    job_ids: impl Iterator<Item = JobId>,
) -> TextType {
    for (index, job_id) in job_ids.enumerate() {
        if index != 0 {
            text = text.sql(",");
        }
        text = text.id(job_id);
    }
    text
}

/// Checks that a child job insertion of `chunk` inserted every one of its rows, `num_inserted_rows`
/// rows.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`DbError::CorruptedDbState`] if the database inserted a different number of rows than `chunk`
///   has.
fn ensure_every_child_inserted(
    chunk: &[ChildJobRow],
    num_inserted_rows: u64,
) -> Result<(), DbError> {
    if usize::try_from(num_inserted_rows) == Ok(chunk.len()) {
        return Ok(());
    }
    Err(DbError::CorruptedDbState(format!(
        "inserted {} child jobs, but the database inserted {num_inserted_rows} rows",
        chunk.len(),
    )))
}

/// Plans the round trips of a transaction's write, `updates` and then `insert_chunks`, in order,
/// from the lengths of their text statements, without rendering them, for `payload_transport`:
///
/// * Each maximal run of consecutive updates that are text statements, and, for
///   [`PayloadTransport::Text`], the run of child job insertions, is split greedily into text
///   batches within `budget` (see [`plan_batches`]). An update run and an insertion run never share
///   a batch.
/// * For [`PayloadTransport::Text`], the `COMMIT` rides on the last batch of the insertion run if
///   it fits there, and is sent alone otherwise, including always if the transaction inserts no
///   child or writes to the rows of aggregators of maps, which come after the insertions. For [`PayloadTransport::Binary`], it is always sent alone.
/// * A batch of one update with outputs or of one child job insertion, longer than
///   [`SOLO_TEXT_LIMIT`] and without the `COMMIT`, is sent as a prepared statement in its place.
/// * Every update with an error message, for [`PayloadTransport::Binary`] every update with outputs
///   and every child job insertion, and every statement whose text alone exceeds `budget`, is sent
///   as a prepared statement in its place.
///
/// # Returns
///
/// The planned write, which runs every statement once, in order.
fn plan_transaction_write(
    updates: Vec<UpdateStatement>,
    insert_chunks: Vec<Vec<ChildJobRow>>,
    map_updates: MapUpdates,
    budget: usize,
    payload_transport: PayloadTransport,
) -> TransactionWrite {
    let map_writes = MapWrites::new(&insert_chunks, map_updates);
    let mut steps = Vec::new();
    let mut run = Vec::new();
    for statement in updates {
        let text_len = match (payload_transport, statement.kind()) {
            (PayloadTransport::Binary, StatementKind::UpdateOutputs) => None,
            _ => statement.text_len(),
        };
        if let Some(len) = text_len {
            run.push((statement, len));
            continue;
        }
        plan_update_run(std::mem::take(&mut run), budget, &mut steps);
        steps.push(WriteStep::PreparedUpdate(statement));
    }
    plan_update_run(run, budget, &mut steps);
    let mut commit_batch = match payload_transport {
        PayloadTransport::Binary => {
            steps.extend(insert_chunks.into_iter().map(WriteStep::PreparedInsert));
            None
        }
        PayloadTransport::Text => plan_insert_run(insert_chunks, budget, &mut steps),
    };
    if !map_writes.is_empty() {
        steps.extend(commit_batch.take().map(WriteStep::InsertBatch));
    }
    TransactionWrite {
        steps,
        map_writes,
        commit_batch,
    }
}

/// Plans `run`, consecutive updates without an error message each with the length of its text
/// statement, as the text batches of [`plan_batches`] within `budget`, and appends the planned
/// steps to `steps`, in order: a statement that alone exceeds `budget`, and a batch of one update
/// with outputs longer than [`SOLO_TEXT_LIMIT`], are sent as prepared statements.
///
/// # Panics
///
/// Panics if [`plan_batches`] doesn't plan every statement of `run` once, in order.
fn plan_update_run(run: Vec<(UpdateStatement, usize)>, budget: usize, steps: &mut Vec<WriteStep>) {
    let (statements, lengths): (Vec<_>, Vec<_>) = run.into_iter().unzip();
    let mut statements = statements.into_iter();
    for item in plan_batches(&lengths, budget) {
        match item {
            BatchPlanItem::Batch(range) => {
                let len = rendered_len(lengths[range.clone()].iter().copied());
                let mut batch: Vec<_> = statements.by_ref().take(range.len()).collect();
                if batch.len() == 1
                    && len > SOLO_TEXT_LIMIT
                    && batch[0].kind() == StatementKind::UpdateOutputs
                {
                    steps.push(WriteStep::PreparedUpdate(
                        batch.pop().expect("the batch should hold one statement"),
                    ));
                    continue;
                }
                steps.push(WriteStep::UpdateBatch(UpdateBatch {
                    statements: batch,
                    len,
                }));
            }
            BatchPlanItem::Alone(_) => {
                steps.push(WriteStep::PreparedUpdate(
                    statements
                        .next()
                        .expect("the plan should cover every statement of the run once"),
                ));
            }
        }
    }
}

/// Plans `insert_chunks`, the child job insertions of a transaction, followed by its `COMMIT`, as
/// the text batches of [`plan_batches`] within `budget`, and appends the planned steps but the
/// batch that the `COMMIT` rides on to `steps`, in order: a chunk whose text alone exceeds
/// `budget`, and a batch of one chunk longer than [`SOLO_TEXT_LIMIT`] without the `COMMIT`, are
/// sent as prepared statements.
///
/// # Returns
///
/// The batch of the last chunks that the `COMMIT` rides on, or `None` if the `COMMIT` is sent
/// alone.
///
/// # Panics
///
/// Panics if [`plan_batches`] doesn't plan every chunk and the `COMMIT` once, in order.
fn plan_insert_run(
    insert_chunks: Vec<Vec<ChildJobRow>>,
    budget: usize,
    steps: &mut Vec<WriteStep>,
) -> Option<InsertBatch> {
    if insert_chunks.is_empty() {
        return None;
    }
    let commit_index = insert_chunks.len();
    let lengths: Vec<usize> = insert_chunks
        .iter()
        .map(|chunk| write_child_insertion_text::<StatementLength>(chunk).get())
        .chain(std::iter::once(COMMIT_STATEMENT.len()))
        .collect();
    let mut chunks = insert_chunks.into_iter();
    let mut commit_batch = None;
    for item in plan_batches(&lengths, budget) {
        match item {
            BatchPlanItem::Batch(range) => {
                let carries_commit = range.contains(&commit_index);
                let num_chunks = range.len() - usize::from(carries_commit);
                if num_chunks == 0 {
                    continue;
                }
                let len = rendered_len(
                    lengths[range.start..range.start + num_chunks]
                        .iter()
                        .copied(),
                );
                let mut batch: Vec<_> = chunks.by_ref().take(num_chunks).collect();
                if carries_commit {
                    commit_batch = Some(InsertBatch { chunks: batch, len });
                } else if num_chunks == 1 && len > SOLO_TEXT_LIMIT {
                    steps.push(WriteStep::PreparedInsert(
                        batch.pop().expect("the batch should hold one chunk"),
                    ));
                } else {
                    steps.push(WriteStep::InsertBatch(InsertBatch { chunks: batch, len }));
                }
            }
            BatchPlanItem::Alone(index) if index == commit_index => {}
            BatchPlanItem::Alone(_) => {
                steps.push(WriteStep::PreparedInsert(
                    chunks
                        .next()
                        .expect("the plan should cover every chunk once"),
                ));
            }
        }
    }
    commit_batch
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::Duration;

    use spider_core::job::JobState;
    use spider_core::task::AggregatorId;
    use spider_core::task::AggregatorOperation;
    use spider_core::types::id::JobId;
    use spider_core::types::id::ResourceGroupId;
    use spider_core::types::io::SerializedTaskOutputs;
    use spider_core::types::io::TaskOutput;
    use sqlx::Execute;
    use sqlx::MySql;
    use sqlx::MySqlPool;
    use sqlx::QueryBuilder;
    use sqlx::Row;
    use sqlx::mysql::MySqlPoolOptions;

    use super::BoundWrite;
    use super::ChildInsertionFailure;
    use super::ChildJobRow;
    use super::IN_LIST_MAX_IDS;
    use super::InsertBatch;
    use super::InsertionPacket;
    use super::MAX_STATEMENT_OVERHEAD;
    use super::MapWrites;
    use super::SOLO_TEXT_LIMIT;
    use super::TransactionWrite;
    use super::UpdateBatch;
    use super::UpdateRow;
    use super::UpdateStatement;
    use super::WriteFailure;
    use super::WriteStep;
    use super::build_child_insertion_query;
    use super::chunk_by_rows_and_payload;
    use super::chunk_child_insertions;
    use super::plan_insert_run;
    use super::plan_update_run;
    use super::write_child_insertion_text;
    use crate::DatabaseConfig;
    use crate::PayloadTransport;
    use crate::aggregator::JobAggregatorState;
    use crate::aggregator::StoredAggregatorState;
    use crate::db::ChildJobInsertion;
    use crate::db::DbError;
    use crate::db::ExternalJobOrchestration;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobIdRangeReservation;
    use crate::db::JobStateUpdate;
    use crate::db::MariaDbStorageConnector;
    use crate::db::TreeTransition;
    use crate::db::mariadb::batch::BATCH_BUDGET;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::batch::StatementLength;
    use crate::db::mariadb::batch::StatementResult;
    use crate::db::mariadb::batch::StreamOutcome;
    use crate::db::mariadb::batch::batch_budget;
    use crate::db::mariadb::fence::FencePredicate;
    use crate::db::mariadb::map_query::MapQueryPermits;
    use crate::db::mariadb::resource_group::KnownResourceGroups;
    use crate::db::mariadb::schema::DepthColumn;
    use crate::job_submission::ValidatedCompressedJobSubmission;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::mariadb_test_infra::register_job;
    use crate::state::test_utils::create_test_incompressible_prepared_child;
    use crate::state::test_utils::create_test_prepared_child;

    /// The columns of a job's row that its writes set: its state, outputs, whether it has ended,
    /// parent, root, depth, resource group, task graph and inputs.
    type JobRow = (
        JobState,
        Option<Vec<u8>>,
        bool,
        Option<JobId>,
        Option<JobId>,
        DepthColumn,
        ResourceGroupId,
        Vec<u8>,
        Vec<u8>,
    );

    /// The inputs of the transitions that the prepare and write split is checked against.
    struct Corpus {
        small: Arc<ValidatedCompressedJobSubmission>,
        large: Arc<ValidatedCompressedJobSubmission>,
        outputs: Vec<TaskOutput>,
        payload_limited: MariaDbStorageConnector,
        row_limited: MariaDbStorageConnector,
    }

    impl Corpus {
        /// Factory function.
        ///
        /// # Returns
        ///
        /// The corpus' inputs: a small child submission, a child submission larger than the row
        /// payload, outputs as large as the small child, a connector whose statement payload fits
        /// three and a half small children and whose row payload fits ten, and a connector without
        /// payload limits.
        ///
        /// # Panics
        ///
        /// Panics if the small child's size doesn't fit in `usize`.
        async fn create() -> Self {
            let small = Arc::clone(create_test_prepared_child(0).await.submission());
            let child_size = small.size();
            let max_row_payload = 10 * child_size;
            let large = Arc::clone(
                create_test_incompressible_prepared_child(max_row_payload)
                    .await
                    .submission(),
            );
            Self {
                outputs: vec![vec![
                    7;
                    usize::try_from(child_size)
                        .expect("a child's size should fit in `usize`")
                ]],
                payload_limited: unconnected_connector(
                    3 * child_size + child_size / 2,
                    max_row_payload,
                ),
                row_limited: unconnected_connector(u64::MAX, u64::MAX),
                small,
                large,
            }
        }

        /// # Returns
        ///
        /// The cases that write: single rows, statements cut by rows and by payload, and child
        /// insertions cut by rows and by payload.
        fn write_cases(&self) -> Vec<CorpusCase> {
            let mut groups: Vec<_> = (100..601)
                .map(|id| update(id, JobState::Running, JobState::Cancelled))
                .collect();
            groups.extend((10..14).map(|id| JobStateUpdate {
                outputs: Some(self.outputs.clone()),
                ..update(id, JobState::Running, JobState::Succeeded)
            }));
            groups.extend([failure(20, "a"), failure(21, "b"), failure(22, "a")]);
            groups.push(update(30, JobState::Ready, JobState::Running));
            vec![
                self.case(
                    "one row",
                    vec![update(1, JobState::Ready, JobState::Running)],
                    [],
                ),
                self.case(
                    "one row with outputs and an error message",
                    vec![JobStateUpdate {
                        outputs: Some(self.outputs.clone()),
                        ..failure(1, "c")
                    }],
                    [],
                ),
                CorpusCase {
                    expected: Ok((2 + 1, 1 + 1 + 1)),
                    ..self.case(
                        "two rows of one statement",
                        vec![
                            update(1, JobState::Ready, JobState::Running),
                            update(2, JobState::Ready, JobState::Running),
                        ],
                        [],
                    )
                },
                CorpusCase {
                    expected: Ok((2 + 1 + 1, 1 + 1 + 1)),
                    ..self.case(
                        "one row and one child",
                        vec![self.blocking(1)],
                        [(1, 1, &self.small)],
                    )
                },
                CorpusCase {
                    expected: Ok((2 + 2 + 2 + 1 + 1 + 1, 1 + 2 + 2 + 1 + 1 + 1 + 1)),
                    ..self.case("groups cut by rows and by payload", groups.clone(), [])
                },
                CorpusCase {
                    storage: self.row_limited.clone(),
                    expected: Ok((2 + 1 + 2 + 1 + 1 + 1, 1 + 1 + 1 + 1 + 1 + 1)),
                    ..self.case("groups batched within the budget", groups, [])
                },
                CorpusCase {
                    storage: self.row_limited.clone(),
                    expected: Ok((2 + 7 + 1 + 1, 1 + 2 + 1 + 1 + 1)),
                    ..self.case(
                        "plain runs split by the budget around an error message",
                        (u64::MAX - 3_499..=u64::MAX)
                            .map(|id| update(id, JobState::Running, JobState::Cancelled))
                            .chain([
                                failure(1, "a"),
                                update(2, JobState::Ready, JobState::Running),
                            ])
                            .collect(),
                        [],
                    )
                },
                CorpusCase {
                    storage: self.row_limited.clone(),
                    expected: Ok((2 + 1 + 3, 1 + 1 + 3)),
                    ..self.case(
                        "children cut by rows",
                        vec![self.blocking(1)],
                        std::iter::repeat_n((1, 1, &self.small), 1_001),
                    )
                },
                CorpusCase {
                    expected: Ok((2 + 1 + 3, 1 + 1 + 3)),
                    ..self.case(
                        "children of two parents cut by payload",
                        vec![self.blocking(1), self.blocking(2)],
                        (0..7).map(|index| {
                            (if index < 4 { 1 } else { 2 }, index % 2 + 1, &self.small)
                        }),
                    )
                },
            ]
        }

        /// # Returns
        ///
        /// The cases that fail to prepare, each with an earlier error that must win over a later
        /// one.
        ///
        /// # Panics
        ///
        /// Panics if the payload-limited connector's row payload doesn't fit in `usize`.
        fn error_cases(&self) -> Vec<CorpusCase> {
            let oversized_message = "e".repeat(
                usize::try_from(self.payload_limited.max_row_payload)
                    .expect("the row payload should fit in `usize`")
                    + 1,
            );
            let oversized_outputs = JobStateUpdate {
                outputs: Some(vec![
                    self.large.compressed_serialized_task_graph().to_vec(),
                    self.large.compressed_serialized_job_inputs().to_vec(),
                ]),
                ..self.blocking(1)
            };
            let overflowing_depth = u32::from(DepthColumn::MAX) + 1;
            vec![
                CorpusCase {
                    expected: Err("ErrorMessageTooLarge"),
                    ..self.case(
                        "an error message too large",
                        vec![failure(1, &oversized_message)],
                        [],
                    )
                },
                CorpusCase {
                    expected: Err("OutputsTooLarge"),
                    ..self.case(
                        "outputs too large before a child too large",
                        vec![oversized_outputs],
                        [(1, 1, &self.large)],
                    )
                },
                CorpusCase {
                    expected: Err("ChildTooLarge"),
                    ..self.case(
                        "a child too large before a depth that doesn't fit",
                        vec![self.blocking(1)],
                        [(1, overflowing_depth, &self.small), (1, 1, &self.large)],
                    )
                },
                CorpusCase {
                    expected: Err("CorruptedDbState"),
                    ..self.case(
                        "a depth that doesn't fit in a later chunk",
                        vec![self.blocking(1)],
                        (0..4).map(|index| {
                            (
                                1,
                                if index == 3 { overflowing_depth } else { 1 },
                                &self.small,
                            )
                        }),
                    )
                },
            ]
        }

        /// # Type Parameters
        ///
        /// * `'corpus_lifetime` - The lifetime of the corpus' submissions that `children` borrows.
        ///
        /// # Returns
        ///
        /// The case `name`, prepared with the payload-limited connector, of `updates` and of one
        /// child of the tree of job 1 per `(parent ID, depth, submission)` of `children`, expected
        /// to send one statement.
        fn case<'corpus_lifetime>(
            &self,
            name: &'static str,
            updates: Vec<JobStateUpdate>,
            children: impl IntoIterator<
                Item = (
                    u64,
                    u32,
                    &'corpus_lifetime Arc<ValidatedCompressedJobSubmission>,
                ),
            >,
        ) -> CorpusCase {
            CorpusCase {
                name,
                storage: self.payload_limited.clone(),
                transition: TreeTransition {
                    updates,
                    child_insertions: children
                        .into_iter()
                        .map(|(parent_id, depth, submission)| ChildJobInsertion {
                            parent_id: JobId::from(parent_id),
                            root_id: JobId::from(1),
                            depth,
                            resource_group_id: ResourceGroupId::from(5),
                            is_continuation: false,
                            state: JobState::Running,
                            compressed_job_submission: Arc::clone(submission),
                        })
                        .collect(),
                },
                expected: Ok((1, 1)),
            }
        }

        /// # Returns
        ///
        /// The update of `job_id` that blocks it on its children, with the corpus' outputs.
        fn blocking(&self, job_id: u64) -> JobStateUpdate {
            JobStateUpdate {
                outputs: Some(self.outputs.clone()),
                ..update(job_id, JobState::Running, JobState::BlockingOnChildren)
            }
        }
    }

    /// A transition of the corpus, with the connector that prepares it and its expected outcome:
    /// the number of statements that it sends and the number of round trips that it sends them in,
    /// or the name of the error that preparing it raises.
    struct CorpusCase {
        name: &'static str,
        storage: MariaDbStorageConnector,
        transition: TreeTransition,
        expected: Result<(usize, usize), &'static str>,
    }

    /// One statement as the database receives it.
    #[derive(Debug, PartialEq, Eq)]
    struct RenderedStatement {
        sql: String,
        binds: String,
    }

    impl RenderedStatement {
        /// Factory function.
        ///
        /// # Returns
        ///
        /// The SQL text and the binds of `query_builder`'s statement.
        ///
        /// # Panics
        ///
        /// Panics if the statement's binds cannot be taken.
        fn new(mut query_builder: QueryBuilder<'_, MySql>) -> Self {
            let mut query = query_builder.build();
            let binds = query
                .take_arguments()
                .expect("the statement's binds should be encoded");
            Self {
                sql: query.sql().to_owned(),
                binds: format!("{binds:?}"),
            }
        }

        /// # Returns
        ///
        /// The statement of a text batch, which has no binds.
        fn text(statement: &Statement) -> Self {
            Self {
                sql: statement.as_str().to_owned(),
                binds: String::new(),
            }
        }

        /// # Returns
        ///
        /// The update `statement` as a transaction sends it, unless it carries an error message,
        /// with its binds substituted as literals, whether it is sent prepared or in a text batch
        /// (see [`substituted_update_text`] and [`substituted_outputs_update_text`]); otherwise its
        /// SQL text and binds.
        fn update(statement: &UpdateStatement) -> Self {
            if statement.error_message.is_some() {
                return Self::new(statement.build_query(None));
            }
            let sql = substituted_update_text(statement)
                .unwrap_or_else(|| substituted_outputs_update_text(statement));
            Self {
                sql,
                binds: String::new(),
            }
        }

        /// # Returns
        ///
        /// The child job insertion of `chunk` with its binds substituted as literals, whether it is
        /// sent prepared or in a text batch (see [`substituted_child_insertion_text`]).
        fn insertion(chunk: &[ChildJobRow]) -> Self {
            Self {
                sql: substituted_child_insertion_text(chunk),
                binds: String::new(),
            }
        }

        /// # Returns
        ///
        /// A placeholder for a statement that only opens the transaction: its `BEGIN` or its fence
        /// check.
        fn opening(name: &str) -> Self {
            Self {
                sql: name.to_owned(),
                binds: String::new(),
            }
        }
    }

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
    fn rows_are_cut_by_rows_and_by_payload() {
        let chunk_sizes = |num_rows: usize, max_payload: u64| {
            let row_payloads = vec![100u64; num_rows];
            chunk_by_rows_and_payload(row_payloads, max_payload, |row_payload| *row_payload)
                .iter()
                .map(std::vec::Vec::len)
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
            job_ids.push(register_job(&storage, resource_group_id, job.submission()).await?);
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
                .apply_tree_transition(
                    TreeTransition {
                    updates: job_ids
                        .iter()
                        .zip(states)
                        .map(|(job_id, num_aggregators)| JobStateUpdate {
                            aggregator_state: num_aggregators.map(sum_states),
                            ..JobStateUpdate::new(*job_id, from, to)
                        })
                        .collect(),
                    child_insertions: Vec::new(),
                }, &[])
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
                is_continuation: false,
                state: JobState::Running,
                compressed_job_submission: Arc::clone(child.submission()),
            })
            .collect();

        let result = chunk_child_insertions(insertions.clone(), u64::MAX, size - 1);
        assert!(
            matches!(
                result,
                Err(DbError::ChildTooLarge { parent_id, size: reported_size, limit })
                    if parent_id == JobId::from(1) && reported_size == size && limit == size - 1
            ),
            "unexpected result {result:?}"
        );
        assert_eq!(
            chunk_child_insertions(insertions, 0, size)?
                .iter()
                .map(std::vec::Vec::len)
                .collect::<Vec<_>>(),
            vec![1, 1],
            "a child that fits the row payload may exceed the batching target"
        );
        Ok(())
    }

    #[tokio::test]
    async fn payload_statements_render_their_prepared_statements_with_literals() {
        let small = Arc::clone(create_test_prepared_child(0).await.submission());
        let large = Arc::clone(
            create_test_incompressible_prepared_child(20_000)
                .await
                .submission(),
        );
        let ids = [1, 9, 10, 4_096, u64::MAX - 1, u64::MAX].map(JobId::from);
        let mut outputs: Vec<Vec<u8>> = vec![Vec::new(), vec![0], (0..=u8::MAX).collect()];
        outputs.push((0..5_000).map(|_| rand::random()).collect());

        for (index, to) in [
            JobState::Succeeded,
            JobState::CommitReady,
            JobState::BlockingOnChildren,
        ]
        .into_iter()
        .enumerate()
        {
            let rows = (0..=index * 2)
                .map(|row_index| UpdateRow {
                    job_id: ids[(index + row_index) % ids.len()],
                    serialized_outputs: Some(outputs[(index + row_index) % outputs.len()].clone()),
                    serialized_aggregator_state: (row_index % 2 == 1)
                        .then(|| sum_states(row_index).to_bytes()),
                    continuation_id: (row_index % 3 == 1).then(|| ids[(row_index + 2) % ids.len()]),
                })
                .collect();
            let statement = UpdateStatement {
                from: JobState::Running,
                to,
                error_message: None,
                rows,
            };
            let text = statement
                .to_text_statement()
                .expect("an update without an error message should have a text");
            assert_eq!(text.as_str(), substituted_outputs_update_text(&statement));
            assert_eq!(text.kind(), StatementKind::UpdateOutputs);
            assert_eq!(statement.text_len(), Some(text.len()));
        }
        let plain = UpdateStatement {
            from: JobState::Running,
            to: JobState::Cancelled,
            error_message: None,
            rows: ids.map(plain_row).into(),
        };
        let text = plain
            .to_text_statement()
            .expect("an update without an error message should have a text");
        assert_eq!(
            Some(text.as_str().to_owned()),
            substituted_update_text(&plain)
        );
        assert_eq!(text.kind(), StatementKind::Update);
        assert_eq!(plain.text_len(), Some(text.len()));
        let with_error_message = UpdateStatement {
            error_message: Some("failed".to_owned()),
            ..plain
        };
        assert_eq!(with_error_message.to_text_statement(), None);
        assert_eq!(with_error_message.text_len(), None);

        for submissions in [vec![&small], vec![&large], vec![&small, &large, &small]] {
            let chunk: Vec<ChildJobRow> = submissions
                .into_iter()
                .enumerate()
                .map(|(index, submission)| ChildJobRow {
                    id: ids[index + 3],
                    depth: [0, 9, DepthColumn::MAX][index],
                    insertion: ChildJobInsertion {
                        parent_id: ids[index],
                        root_id: ids[index + 1],
                        depth: 1,
                        resource_group_id: ResourceGroupId::from(ids[index + 2].get()),
                        is_continuation: false,
                        state: JobState::Running,
                        compressed_job_submission: Arc::clone(submission),
                    },
                })
                .collect();
            let text = write_child_insertion_text::<Statement>(&chunk);
            assert_eq!(text.as_str(), substituted_child_insertion_text(&chunk));
            assert_eq!(text.kind(), StatementKind::InsertChildren);
            assert_eq!(
                write_child_insertion_text::<StatementLength>(&chunk).get(),
                text.len()
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn payload_text_statements_write_the_same_rows_as_their_prepared_statements()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let storage = MariaDbStorageConnector::connect(&config).await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let mut submissions = Vec::new();
        for input_size in [5_000, 1, 300] {
            submissions.push(Arc::clone(
                create_test_incompressible_prepared_child(input_size)
                    .await
                    .submission(),
            ));
        }
        let mut large_outputs: Vec<u8> = (0..=u8::MAX).collect();
        large_outputs.extend((0..5_000).map(|_| rand::random::<u8>()));
        let payloads = [large_outputs, vec![0xa5], Vec::new()];
        let mut job_ids = Vec::new();
        for _ in 0..=2 * payloads.len() {
            job_ids.push(register_job(&storage, resource_group_id, &submissions[0]).await?);
        }
        let parent_id = job_ids[2 * payloads.len()];
        sqlx::query("UPDATE `jobs` SET `state` = ?")
            .bind(JobState::Running)
            .execute(&raw_pool)
            .await?;

        for (pair, payload) in job_ids.as_chunks::<2>().0.iter().zip(&payloads) {
            succeeded_outputs_update(pair[0], payload.clone())
                .build_query(None)
                .build()
                .execute(&raw_pool)
                .await?;
            let text = succeeded_outputs_update(pair[1], payload.clone())
                .to_text_statement()
                .expect("an update without an error message should have a text");
            sqlx::raw_sql(text.as_str()).execute(&raw_pool).await?;
        }
        let num_children = 2 * submissions.len();
        let first_child_id = storage
            .reserve_job_id_range(
                NonZeroU64::new(u64::try_from(num_children)?).expect("the count is not zero"),
                TEST_LOCK_WAIT_TIMEOUT,
            )
            .await?
            .first()
            .get();
        let child_ids: Vec<JobId> = (first_child_id..)
            .take(num_children)
            .map(JobId::from)
            .collect();
        let chunk = |ids: &[JobId]| {
            child_chunk(ids, &submissions, parent_id, job_ids[0], resource_group_id)
        };
        let (prepared_child_ids, text_child_ids) = child_ids.split_at(submissions.len());
        build_child_insertion_query(&chunk(prepared_child_ids))
            .build()
            .execute(&raw_pool)
            .await?;
        let text = write_child_insertion_text::<Statement>(&chunk(text_child_ids));
        sqlx::raw_sql(text.as_str()).execute(&raw_pool).await?;

        for (pair, payload) in job_ids.as_chunks::<2>().0.iter().zip(&payloads) {
            let prepared_row = read_job_row(&raw_pool, pair[0]).await?;
            assert_eq!(prepared_row, read_job_row(&raw_pool, pair[1]).await?);
            assert_eq!(prepared_row.1.as_ref(), Some(payload));
        }
        for (((prepared_id, text_id), submission), depth) in prepared_child_ids
            .iter()
            .zip(text_child_ids)
            .zip(&submissions)
            .zip(7_u16..)
        {
            let prepared_row = read_job_row(&raw_pool, *prepared_id).await?;
            assert_eq!(prepared_row, read_job_row(&raw_pool, *text_id).await?);
            assert_eq!(
                prepared_row,
                (
                    JobState::Running,
                    None,
                    false,
                    Some(parent_id),
                    Some(job_ids[0]),
                    depth,
                    resource_group_id,
                    submission.compressed_serialized_task_graph().to_vec(),
                    submission.compressed_serialized_job_inputs().to_vec(),
                )
            );
        }
        raw_pool.close().await;
        drop(storage);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[tokio::test]
    async fn prepared_transitions_send_the_statements_and_binds_of_the_unsplit_write()
    -> anyhow::Result<()> {
        let corpus = Corpus::create().await;
        for case in corpus.write_cases().into_iter().chain(corpus.error_cases()) {
            let CorpusCase {
                name,
                storage,
                transition,
                expected,
            } = case;
            let child_ids: Vec<_> = (1_000..)
                .take(transition.child_insertions.len())
                .map(JobId::from)
                .collect();
            let unsplit = unsplit_statements(&storage, transition.clone(), &child_ids)
                .map_err(|error| format!("{error:?}"));
            let split = split_statements(&storage, transition, &child_ids)
                .map_err(|error| format!("{error:?}"));
            match (&split, expected) {
                (Ok((statements, num_round_trips)), Ok(expected)) => {
                    assert_eq!((statements.len(), *num_round_trips), expected, "{name}");
                }
                (Err(error), Err(variant)) => {
                    assert!(error.starts_with(variant), "{name}: {error}");
                }
                (split, expected) => panic!("{name}: expected {expected:?}, got {split:?}"),
            }
            assert_eq!(split.map(|(statements, _)| statements), unsplit, "{name}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_wrong_number_of_child_ids_is_rejected_by_the_bind_step() -> anyhow::Result<()> {
        let storage = unconnected_connector(u64::MAX, u64::MAX);
        let submission = Arc::clone(create_test_prepared_child(0).await.submission());
        let update = JobStateUpdate::new(
            JobId::from(1),
            JobState::Running,
            JobState::BlockingOnChildren,
        );
        let children = TreeTransition {
            updates: vec![update.clone()],
            child_insertions: (0..2)
                .map(|_| ChildJobInsertion {
                    parent_id: JobId::from(1),
                    root_id: JobId::from(1),
                    depth: 1,
                    resource_group_id: ResourceGroupId::from(5),
                    is_continuation: false,
                    state: JobState::Running,
                    compressed_job_submission: Arc::clone(&submission),
                })
                .collect(),
        };
        let no_children = TreeTransition {
            updates: vec![update],
            child_insertions: Vec::new(),
        };
        for (transition, num_child_ids, num_children) in [
            (no_children, 1, 0),
            (children.clone(), 1, 2),
            (children, 3, 2),
        ] {
            let child_ids: Vec<_> = (0..num_child_ids).map(JobId::from).collect();
            let prepared = storage.prepare_tree_transition(transition)?;
            let error = storage.bind_tree_transition(prepared, &child_ids).err();
            assert!(
                matches!(
                    error,
                    Some(DbError::ChildIdCountMismatch {
                        num_child_ids: given,
                        num_children: expected,
                    }) if given == child_ids.len() && expected == num_children
                ),
                "{num_child_ids} IDs for {num_children} children gave {error:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn an_insertions_packet_exceeds_the_max_allowed_packet_by_its_payload_or_its_command() {
        let child = create_test_prepared_child(0).await;
        let size = child.submission().size();
        let chunk = child_rows(&[child.submission(), child.submission()], 3);
        let prepared = InsertionPacket::prepared(&chunk);

        assert_eq!(prepared, InsertionPacket::Prepared { payload: 2 * size });
        assert!(!prepared.exceeds_max_allowed_packet(2 * size + MAX_STATEMENT_OVERHEAD));
        assert!(prepared.exceeds_max_allowed_packet(2 * size + MAX_STATEMENT_OVERHEAD - 1));
        assert!(
            InsertionPacket::prepared(&chunk[..1])
                .exceeds_max_allowed_packet(MAX_STATEMENT_OVERHEAD - 1),
            "a packet smaller than the overhead should fit no insertion"
        );
        let batch = InsertionPacket::Batch { len: 1_000 };
        assert!(
            !batch.exceeds_max_allowed_packet(1_001),
            "a command of 1,000 bytes and its header should fit 1,001 bytes"
        );
        assert!(batch.exceeds_max_allowed_packet(1_000));
        assert!(!InsertionPacket::Accepted.exceeds_max_allowed_packet(0));
    }

    #[tokio::test]
    async fn a_tree_end_and_a_registration_round_write_one_text_batch_each_before_the_commit()
    -> anyhow::Result<()> {
        let storage = unconnected_connector(u64::MAX, u64::MAX);
        let child = create_test_prepared_child(0).await;
        let outputs = vec![vec![7_u8; 2_000]];
        let tree_end = TreeTransition {
            updates: vec![
                JobStateUpdate {
                    outputs: Some(outputs.clone()),
                    ..update(2, JobState::Running, JobState::Succeeded)
                },
                update(1, JobState::BlockingOnChildren, JobState::Succeeded),
            ],
            child_insertions: Vec::new(),
        };
        let registration = TreeTransition {
            updates: vec![JobStateUpdate {
                outputs: Some(outputs),
                ..update(1, JobState::Running, JobState::BlockingOnChildren)
            }],
            child_insertions: vec![ChildJobInsertion {
                parent_id: JobId::from(1),
                root_id: JobId::from(1),
                depth: 1,
                resource_group_id: ResourceGroupId::from(5),
                is_continuation: false,
                state: JobState::Running,
                compressed_job_submission: Arc::clone(child.submission()),
            }],
        };

        for (transition, child_ids, expected) in [
            (
                tree_end,
                Vec::new(),
                vec!["update_outputs,update", "commit"],
            ),
            (
                registration,
                vec![JobId::from(2)],
                vec!["update_outputs", "insert_children,commit"],
            ),
        ] {
            let write = bound_transaction_write(&storage, transition, &child_ids)?;
            assert_eq!(write_shape(&write), expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_registration_names_the_continuation_in_the_update_of_its_parent()
    -> anyhow::Result<()> {
        let storage = unconnected_connector(u64::MAX, u64::MAX);
        let child = create_test_prepared_child(0).await;
        let insertion = |parent_id, is_continuation| ChildJobInsertion {
            parent_id: JobId::from(parent_id),
            root_id: JobId::from(1),
            depth: 1,
            resource_group_id: ResourceGroupId::from(5),
            is_continuation,
            state: JobState::Running,
            compressed_job_submission: Arc::clone(child.submission()),
        };
        let registering = |job_id| JobStateUpdate {
            outputs: Some(Vec::new()),
            ..update(job_id, JobState::Running, JobState::BlockingOnChildren)
        };
        let child_ids = [10, 11, 12].map(JobId::from);

        let write = bound_transaction_write(
            &storage,
            TreeTransition {
                updates: vec![registering(1), registering(2), registering(3)],
                child_insertions: vec![insertion(1, true), insertion(2, false), insertion(3, true)],
            },
            &child_ids,
        )?;
        let [WriteStep::UpdateBatch(batch)] = write.steps.as_slice() else {
            panic!("the updates should be one batch");
        };
        let [statement] = batch.statements.as_slice() else {
            panic!("the updates should be one statement");
        };
        let text = statement.to_text_statement().expect("the update should have a text");
        assert!(
            text.as_str().contains(
                ", `continuation_id` = CASE `id` WHEN 1 THEN 10 WHEN 3 THEN 12 ELSE \
                 `continuation_id` END WHERE "
            ),
            "{}",
            text.as_str()
        );

        let result = bound_transaction_write(
            &storage,
            TreeTransition {
                updates: vec![registering(1)],
                child_insertions: vec![insertion(2, true)],
            },
            &child_ids[..1],
        );
        assert!(
            result.is_err_and(|error| matches!(
                error.downcast_ref(),
                Some(DbError::CorruptedDbState(_))
            )),
            "a continuation without its parent's update should be rejected"
        );
        Ok(())
    }

    #[test]
    fn an_update_with_outputs_alone_in_its_batch_is_text_up_to_the_solo_limit() {
        let outputs_update = |job_id| succeeded_outputs_update(JobId::from(job_id), vec![7]);
        let plain_update = |job_id| UpdateStatement {
            from: JobState::Running,
            to: JobState::Cancelled,
            error_message: None,
            rows: vec![plain_row(JobId::from(job_id))],
        };
        for (run, expected) in [
            (
                vec![(outputs_update(1), SOLO_TEXT_LIMIT)],
                vec!["update_outputs"],
            ),
            (
                vec![(outputs_update(1), SOLO_TEXT_LIMIT + 1)],
                vec!["prepared update_outputs"],
            ),
            (
                vec![
                    (outputs_update(1), SOLO_TEXT_LIMIT + 1),
                    (plain_update(2), 100),
                ],
                vec!["update_outputs,update"],
            ),
            (vec![(plain_update(2), SOLO_TEXT_LIMIT + 1)], vec!["update"]),
        ] {
            let mut steps = Vec::new();
            plan_update_run(run, BATCH_BUDGET, &mut steps);
            assert_eq!(
                write_shape(&TransactionWrite {
                    steps,
                    map_writes: MapWrites::default(),
                    commit_batch: None,
                }),
                [expected, vec!["commit"]].concat()
            );
        }
    }

    #[tokio::test]
    async fn a_chunk_alone_in_its_batch_is_text_up_to_the_solo_limit_or_with_the_commit() {
        let large = create_test_incompressible_prepared_child(10_000).await;
        let small = create_test_prepared_child(0).await;
        let large_chunk = || child_rows(&[large.submission()], 10);
        let small_chunk = || child_rows(&[small.submission()], 20);
        let large_len = write_child_insertion_text::<StatementLength>(&large_chunk()).get();
        let small_len = write_child_insertion_text::<StatementLength>(&small_chunk()).get();
        assert!(SOLO_TEXT_LIMIT < large_len && 2 * large_len < BATCH_BUDGET);
        assert!(small_len <= SOLO_TEXT_LIMIT);

        for (chunks, budget, expected) in [
            (
                vec![large_chunk()],
                large_len + 8,
                vec!["insert_children,commit"],
            ),
            (
                vec![large_chunk()],
                large_len + 7,
                vec!["prepared insert_children", "commit"],
            ),
            (
                vec![large_chunk()],
                large_len,
                vec!["prepared insert_children", "commit"],
            ),
            (
                vec![large_chunk()],
                large_len - 1,
                vec!["prepared insert_children", "commit"],
            ),
            (
                vec![large_chunk(), large_chunk()],
                large_len + 8,
                vec!["prepared insert_children", "insert_children,commit"],
            ),
            (
                vec![large_chunk(), large_chunk()],
                BATCH_BUDGET,
                vec!["insert_children,insert_children,commit"],
            ),
            (
                vec![small_chunk(), small_chunk()],
                small_len + 8,
                vec!["insert_children", "insert_children,commit"],
            ),
            (
                vec![large_chunk(), small_chunk()],
                small_len + 8,
                vec!["prepared insert_children", "insert_children,commit"],
            ),
        ] {
            let mut steps = Vec::new();
            let commit_batch = plan_insert_run(chunks, budget, &mut steps);
            let write = TransactionWrite {
                steps,
                map_writes: MapWrites::default(),
                commit_batch,
            };
            assert_eq!(write_shape(&write), expected, "budget {budget}");
            assert_planned_lengths(&write);
        }
    }

    #[tokio::test]
    async fn a_write_plan_keeps_updates_and_insertions_apart_and_in_order_within_its_budget()
    -> anyhow::Result<()> {
        let child = create_test_prepared_child(0).await;
        let small = unconnected_connector(4 * 1024, u64::MAX);
        let capped = unconnected_connector(16 * 1024, u64::MAX);
        let unlimited = unconnected_connector(u64::MAX, u64::MAX);
        let blocking = |job_id, num_bytes| JobStateUpdate {
            outputs: Some(vec![(0..num_bytes).map(|_| rand::random::<u8>()).collect()]),
            ..update(job_id, JobState::Running, JobState::BlockingOnChildren)
        };
        let child_insertion = || ChildJobInsertion {
            parent_id: JobId::from(1),
            root_id: JobId::from(1),
            depth: 1,
            resource_group_id: ResourceGroupId::from(5),
            is_continuation: false,
            state: JobState::Running,
            compressed_job_submission: Arc::clone(child.submission()),
        };
        let many_ids = |from: JobState, to: JobState| {
            (u64::MAX - 499..=u64::MAX).map(move |job_id| update(job_id, from, to))
        };

        let cases = [
            (
                "updates and insertions that fit one batch",
                &unlimited,
                vec![
                    blocking(1, 10),
                    update(3, JobState::Ready, JobState::Running),
                ],
                1,
                vec!["update_outputs,update", "insert_children,commit"],
            ),
            (
                "an update with outputs over the budget before plain updates",
                &small,
                vec![
                    blocking(1, 5_000),
                    update(3, JobState::Ready, JobState::Running),
                    update(4, JobState::Ready, JobState::Cancelled),
                ],
                0,
                vec!["prepared update_outputs", "update,update", "commit"],
            ),
            (
                "an error message between two runs",
                &unlimited,
                vec![
                    update(3, JobState::Ready, JobState::Running),
                    failure(4, "a"),
                    update(5, JobState::Ready, JobState::Cancelled),
                ],
                1,
                vec![
                    "update",
                    "prepared update_error_message",
                    "update",
                    "insert_children,commit",
                ],
            ),
            (
                "plain updates split by a capped budget",
                &capped,
                many_ids(JobState::Running, JobState::Cancelled)
                    .chain(many_ids(JobState::Ready, JobState::Running))
                    .collect(),
                0,
                vec!["update", "update", "commit"],
            ),
            (
                "the same plain updates in one batch",
                &unlimited,
                many_ids(JobState::Running, JobState::Cancelled)
                    .chain(many_ids(JobState::Ready, JobState::Running))
                    .collect(),
                0,
                vec!["update,update", "commit"],
            ),
        ];
        for (name, storage, updates, num_children, expected) in cases {
            let transition = TreeTransition {
                updates,
                child_insertions: (0..num_children).map(|_| child_insertion()).collect(),
            };
            let child_ids: Vec<JobId> = (1_000..).take(num_children).map(JobId::from).collect();
            let write = bound_transaction_write(storage, transition, &child_ids)?;
            assert_eq!(write_shape(&write), expected, "{name}");
            assert_planned_lengths(&write);
            let budget = batch_budget(storage.max_statement_payload);
            for step in &write.steps {
                if let WriteStep::UpdateBatch(batch) = step {
                    assert!(batch.len <= budget, "{name}: a batch should fit the budget");
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_binary_write_plan_prepares_every_payload_statement_and_commits_alone()
    -> anyhow::Result<()> {
        let child = create_test_prepared_child(0).await;
        let storage = MariaDbStorageConnector {
            payload_transport: PayloadTransport::Binary,
            ..unconnected_connector(u64::MAX, u64::MAX)
        };
        let with_outputs = |job_id, to| JobStateUpdate {
            outputs: Some(vec![vec![7_u8; 10]]),
            ..update(job_id, JobState::Running, to)
        };
        let child_insertion = |parent_id| ChildJobInsertion {
            parent_id: JobId::from(parent_id),
            root_id: JobId::from(1),
            depth: 1,
            resource_group_id: ResourceGroupId::from(5),
            is_continuation: false,
            state: JobState::Running,
            compressed_job_submission: Arc::clone(child.submission()),
        };

        let cases = [
            (
                "a tree end",
                vec![
                    with_outputs(2, JobState::Succeeded),
                    update(1, JobState::BlockingOnChildren, JobState::Succeeded),
                ],
                vec![],
                vec!["prepared update_outputs", "update", "commit"],
            ),
            (
                "a registration round of two parents",
                vec![
                    with_outputs(1, JobState::BlockingOnChildren),
                    with_outputs(2, JobState::BlockingOnChildren),
                ],
                vec![child_insertion(1), child_insertion(2)],
                vec![
                    "prepared update_outputs",
                    "prepared insert_children",
                    "commit",
                ],
            ),
            (
                "plain updates around an error message",
                vec![
                    update(3, JobState::Ready, JobState::Running),
                    update(4, JobState::Ready, JobState::Cancelled),
                    failure(5, "a"),
                    update(6, JobState::Running, JobState::Cancelled),
                ],
                vec![child_insertion(3)],
                vec![
                    "update,update",
                    "prepared update_error_message",
                    "update",
                    "prepared insert_children",
                    "commit",
                ],
            ),
        ];
        for (name, updates, child_insertions, expected) in cases {
            let child_ids: Vec<JobId> = (1_000..)
                .take(child_insertions.len())
                .map(JobId::from)
                .collect();
            let write = bound_transaction_write(
                &storage,
                TreeTransition {
                    updates,
                    child_insertions,
                },
                &child_ids,
            )?;
            assert_eq!(write_shape(&write), expected, "{name}");
            assert_planned_lengths(&write);
        }
        Ok(())
    }

    #[test]
    fn an_update_batchs_reader_returns_the_first_guard_miss_before_any_later_error() {
        let batch = UpdateBatch {
            statements: vec![
                succeeded_outputs_update(JobId::from(1), vec![7]),
                UpdateStatement {
                    from: JobState::BlockingOnChildren,
                    to: JobState::Succeeded,
                    error_message: None,
                    rows: [2, 3].map(|job_id| plain_row(JobId::from(job_id))).into(),
                },
                succeeded_outputs_update(JobId::from(4), vec![8]),
            ],
            len: 0,
        };
        let read = |rows_affected: &[u64], failure: Option<sqlx::Error>| {
            StreamOutcome::new(
                rows_affected
                    .iter()
                    .map(|rows_affected| StatementResult::new(Vec::new(), *rows_affected))
                    .collect(),
                failure,
            )
            .read(0, 3, 0, |results| batch.read(results))
        };
        let guard_miss_of_jobs_2_and_3 = |result: &Result<(), WriteFailure>| {
            matches!(
                result,
                Err(WriteFailure::Db(DbError::CorruptedDbState(message)))
                    if message.contains("in state BlockingOnChildren")
                        && message.contains("only 1 of them")
            )
        };

        assert!(matches!(read(&[1, 2, 1], None), Ok(())));
        let result = read(&[1, 1, 1], None);
        assert!(guard_miss_of_jobs_2_and_3(&result), "{result:?}");
        let result = read(&[1, 1], Some(connection_reset()));
        assert!(
            guard_miss_of_jobs_2_and_3(&result),
            "a guard miss should win over a later update's error, got {result:?}"
        );
        for (rows_affected, failure) in [
            (&[1][..], Some(connection_reset())),
            (&[][..], Some(connection_reset())),
        ] {
            let result = read(rows_affected, failure);
            assert!(
                matches!(
                    result,
                    Err(WriteFailure::Db(DbError::Sql(sqlx::Error::Io(_))))
                ),
                "an update's error after {rows_affected:?} gave {result:?}"
            );
        }
        for rows_affected in [&[1, 2][..], &[1, 2, 1, 1][..]] {
            let result = read(rows_affected, None);
            assert!(
                matches!(
                    result,
                    Err(WriteFailure::Db(DbError::Sql(sqlx::Error::Protocol(_))))
                ),
                "the results {rows_affected:?} gave {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn an_insertion_batchs_reader_attributes_an_error_to_its_chunk_and_its_packet() {
        const COMMAND_LEN: usize = 12_345;

        let child = create_test_prepared_child(0).await;
        let batch = InsertBatch {
            chunks: (0..3)
                .map(|index| child_rows(&[child.submission(), child.submission()], 10 * index))
                .collect(),
            len: 0,
        };
        let read = |rows_affected: &[u64], failure: Option<sqlx::Error>| {
            StreamOutcome::new(
                rows_affected
                    .iter()
                    .map(|rows_affected| StatementResult::new(Vec::new(), *rows_affected))
                    .collect(),
                failure,
            )
            .read(0, 3, 1, |results| batch.read(results, COMMAND_LEN))
        };

        assert!(matches!(read(&[2, 2, 2, 0], None), Ok(())));
        let result = read(&[2, 2], Some(connection_reset()));
        assert!(
            matches!(
                &result,
                Err(WriteFailure::ChildInsertion(ChildInsertionFailure {
                    packet: InsertionPacket::Accepted,
                    error: sqlx::Error::Io(_),
                }))
            ),
            "an error at the third chunk gave {result:?}"
        );
        let result = read(&[], Some(connection_reset()));
        assert!(
            matches!(
                &result,
                Err(WriteFailure::ChildInsertion(ChildInsertionFailure {
                    packet: InsertionPacket::Batch { len: COMMAND_LEN },
                    error: sqlx::Error::Io(_),
                }))
            ),
            "an error before any result gave {result:?}"
        );
        let result = read(&[2, 1], Some(connection_reset()));
        assert!(
            matches!(&result, Err(WriteFailure::Db(DbError::CorruptedDbState(_)))),
            "a chunk that inserted one of its two rows gave {result:?}"
        );
        let result = read(&[2, 2, 2], Some(connection_reset()));
        assert!(
            matches!(
                &result,
                Err(WriteFailure::Db(DbError::Sql(sqlx::Error::Io(_))))
            ),
            "an error at the commit gave {result:?}"
        );
    }

    #[test]
    fn a_failed_child_insertion_is_a_payload_rejection_only_if_its_packet_can_exceed_the_limit() {
        let failure = |packet| ChildInsertionFailure {
            packet,
            error: connection_reset(),
        };
        let batch = || InsertionPacket::Batch { len: 100 };

        assert!(failure(batch()).needs_max_allowed_packet());
        assert!(matches!(
            failure(batch()).classify(Some(100)),
            DbError::PayloadRejected(sqlx::Error::Io(_))
        ));
        assert!(matches!(
            failure(batch()).classify(Some(101)),
            DbError::Sql(sqlx::Error::Io(_))
        ));
        assert!(matches!(
            failure(batch()).classify(None),
            DbError::Sql(sqlx::Error::Io(_))
        ));
        assert!(!failure(InsertionPacket::Accepted).needs_max_allowed_packet());
        assert!(matches!(
            failure(InsertionPacket::Accepted).classify(Some(1)),
            DbError::Sql(sqlx::Error::Io(_))
        ));
        assert!(matches!(
            failure(InsertionPacket::Prepared { payload: 1 })
                .classify(Some(MAX_STATEMENT_OVERHEAD)),
            DbError::PayloadRejected(_)
        ));
        let not_a_connection_loss = ChildInsertionFailure {
            packet: batch(),
            error: sqlx::Error::Protocol("unexpected packet".to_owned()),
        };
        assert!(!not_a_connection_loss.needs_max_allowed_packet());
        assert!(matches!(
            not_a_connection_loss.classify(Some(1)),
            DbError::Sql(sqlx::Error::Protocol(_))
        ));
    }

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_child_insertion_that_the_database_rejects_is_a_payload_rejection_and_writes_nothing()
    -> anyhow::Result<()> {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let mut storage = MariaDbStorageConnector::connect(&DatabaseConfig {
            max_connections: 1,
            ..config.clone()
        })
        .await?;
        let raw_pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let parent = create_test_prepared_child(0).await;
        let parent_id = register_job(&storage, resource_group_id, parent.submission()).await?;
        storage
            .apply_tree_transition(
                TreeTransition {
                    updates: vec![JobStateUpdate::new(
                        parent_id,
                        JobState::Ready,
                        JobState::Running,
                    )],
                    child_insertions: Vec::new(),
                },
                &[],
            )
            .await?;
        let max_allowed_packet: u64 = sqlx::query_scalar("SELECT @@max_allowed_packet;")
            .fetch_one(&raw_pool)
            .await?;
        let oversized = create_test_incompressible_prepared_child(max_allowed_packet).await;
        // Emulates a server whose `max_allowed_packet` was lowered after the connector read it.
        storage.max_row_payload = u64::MAX;

        let child_id = storage
            .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
            .await?
            .first();

        let result = storage
            .apply_tree_transition(
                TreeTransition {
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
                        is_continuation: false,
                        state: JobState::Running,
                        compressed_job_submission: Arc::clone(oversized.submission()),
                    }],
                },
                &[child_id],
            )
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
    /// The update of `job_id` from `from` to `to`, without outputs or an error message.
    fn update(job_id: u64, from: JobState, to: JobState) -> JobStateUpdate {
        JobStateUpdate::new(JobId::from(job_id), from, to)
    }

    /// # Returns
    ///
    /// The update that fails the running job `job_id` with `message`.
    fn failure(job_id: u64, message: &str) -> JobStateUpdate {
        JobStateUpdate {
            error_message: Some(message.to_owned()),
            ..update(job_id, JobState::Running, JobState::Failed)
        }
    }

    /// # Returns
    ///
    /// An I/O error of a connection that the database reset.
    fn connection_reset() -> sqlx::Error {
        sqlx::Error::Io(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
    }

    /// # Returns
    ///
    /// The child job rows of `submissions`, in order, under the IDs from `first_id` on, each a
    /// child of job 1 at depth 1.
    fn child_rows(
        submissions: &[&Arc<ValidatedCompressedJobSubmission>],
        first_id: u64,
    ) -> Vec<ChildJobRow> {
        submissions
            .iter()
            .zip(first_id..)
            .map(|(submission, id)| ChildJobRow {
                id: JobId::from(id),
                depth: 1,
                insertion: ChildJobInsertion {
                    parent_id: JobId::from(1),
                    root_id: JobId::from(1),
                    depth: 1,
                    resource_group_id: ResourceGroupId::from(5),
                    is_continuation: false,
                    state: JobState::Running,
                    compressed_job_submission: Arc::clone(submission),
                },
            })
            .collect()
    }

    /// Prepares `transition` with `storage` and binds its child insertions to `child_ids`.
    ///
    /// # Returns
    ///
    /// The planned write of the transition on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`anyhow::Error`] if the transition writes in one autocommit statement.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::prepare_tree_transition`]'s errors.
    /// * [`InternalJobOrchestration::bind_tree_transition`]'s errors.
    fn bound_transaction_write(
        storage: &MariaDbStorageConnector,
        transition: TreeTransition,
        child_ids: &[JobId],
    ) -> anyhow::Result<TransactionWrite> {
        let prepared = storage.prepare_tree_transition(transition)?;
        match storage.bind_tree_transition(prepared, child_ids)?.write {
            BoundWrite::Transaction(write) => Ok(write),
            BoundWrite::SingleRowUpdate(_) => {
                anyhow::bail!("the transition should write in a transaction")
            }
        }
    }

    /// # Returns
    ///
    /// The round trips of `write` after its open, one per item: the kinds of a text batch's
    /// statements, comma-separated, `prepared <kind>` for a prepared statement, and `commit` for
    /// the `COMMIT` alone.
    fn write_shape(write: &TransactionWrite) -> Vec<String> {
        let kinds = |kinds: Vec<StatementKind>| {
            kinds
                .into_iter()
                .map(StatementKind::label)
                .collect::<Vec<_>>()
                .join(",")
        };
        let mut shape: Vec<String> = write
            .steps
            .iter()
            .map(|step| match step {
                WriteStep::UpdateBatch(batch) => {
                    kinds(batch.statements.iter().map(UpdateStatement::kind).collect())
                }
                WriteStep::PreparedUpdate(statement) => {
                    format!("prepared {}", statement.kind().label())
                }
                WriteStep::InsertBatch(batch) => {
                    kinds(vec![StatementKind::InsertChildren; batch.chunks.len()])
                }
                WriteStep::PreparedInsert(_) => "prepared insert_children".to_owned(),
            })
            .collect();
        shape.push(write.commit_batch.as_ref().map_or_else(
            || "commit".to_owned(),
            |batch| {
                let mut statement_kinds = vec![StatementKind::InsertChildren; batch.chunks.len()];
                statement_kinds.push(StatementKind::Commit);
                kinds(statement_kinds)
            },
        ));
        shape
    }

    /// Checks that each text batch of `write` renders to the length that its plan computed.
    ///
    /// # Panics
    ///
    /// Panics if a batch's rendered length differs from its planned length.
    fn assert_planned_lengths(write: &TransactionWrite) {
        for step in &write.steps {
            match step {
                WriteStep::UpdateBatch(batch) => assert_eq!(batch.render().len(), batch.len),
                WriteStep::InsertBatch(batch) => assert_eq!(batch.render().len(), batch.len),
                WriteStep::PreparedUpdate(_) | WriteStep::PreparedInsert(_) => {}
            }
        }
        if let Some(batch) = &write.commit_batch {
            assert_eq!(batch.render().len(), batch.len);
        }
    }

    /// # Returns
    ///
    /// A connector with the payload limits `max_statement_payload` and `max_row_payload` whose pool
    /// never reaches a database.
    ///
    /// # Panics
    ///
    /// Panics if the pool cannot be created.
    fn unconnected_connector(
        max_statement_payload: u64,
        max_row_payload: u64,
    ) -> MariaDbStorageConnector {
        MariaDbStorageConnector {
            pool: MySqlPoolOptions::new()
                .acquire_timeout(Duration::from_secs(1))
                .connect_lazy("mysql://spider@127.0.0.1:1/spider")
                .expect("a lazy pool should be created"),
            session_id: 7,
            fence_id: 3,
            max_statement_payload,
            max_row_payload,
            payload_transport: PayloadTransport::Text,
            known_resource_groups: KnownResourceGroups::default(),
            map_query_permits: MapQueryPermits::new(1),
        }
    }

    /// Prepares `transition` with `storage` and binds its child insertions to `child_ids`.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The statements that opening and writing the transition send, in order, each statement of a
    ///   text batch on its own and each prepared statement as [`RenderedStatement::update`] or
    ///   [`RenderedStatement::insertion`] renders it.
    /// * The number of round trips that opening, writing and committing the transition take.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`InternalJobOrchestration::prepare_tree_transition`]'s errors.
    /// * [`InternalJobOrchestration::bind_tree_transition`]'s errors.
    fn split_statements(
        storage: &MariaDbStorageConnector,
        transition: TreeTransition,
        child_ids: &[JobId],
    ) -> Result<(Vec<RenderedStatement>, usize), DbError> {
        let prepared = storage.prepare_tree_transition(transition)?;
        match storage.bind_tree_transition(prepared, child_ids)?.write {
            BoundWrite::SingleRowUpdate(statement) => Ok((
                vec![RenderedStatement::new(
                    storage.build_single_row_update_query(&statement),
                )],
                1,
            )),
            BoundWrite::Transaction(write) => {
                assert_planned_lengths(&write);
                let mut rendered = vec![
                    RenderedStatement::opening("BEGIN"),
                    RenderedStatement::opening("check_fence"),
                ];
                for step in &write.steps {
                    match step {
                        WriteStep::UpdateBatch(batch) => {
                            rendered.extend(
                                batch
                                    .render()
                                    .statements()
                                    .iter()
                                    .map(RenderedStatement::text),
                            );
                        }
                        WriteStep::PreparedUpdate(statement) => {
                            rendered.push(RenderedStatement::update(statement));
                        }
                        WriteStep::InsertBatch(batch) => {
                            rendered.extend(
                                batch
                                    .render()
                                    .statements()
                                    .iter()
                                    .map(RenderedStatement::text),
                            );
                        }
                        WriteStep::PreparedInsert(chunk) => {
                            rendered.push(RenderedStatement::insertion(chunk));
                        }
                    }
                }
                if let Some(batch) = &write.commit_batch {
                    rendered.extend(
                        batch
                            .render()
                            .statements()
                            .iter()
                            .map(RenderedStatement::text),
                    );
                }
                let num_round_trips = 1 + write.steps.len() + 1;
                Ok((rendered, num_round_trips))
            }
        }
    }

    /// Mirrors the unsplit write that preceded the prepare, open and write split: groups the
    /// updates, checks and chunks the child insertions under their IDs, and converts each chunk's
    /// depths as it inserts the chunk. Every statement is rendered as [`RenderedStatement::update`]
    /// or [`RenderedStatement::insertion`] renders it.
    ///
    /// # Returns
    ///
    /// The statements that the unsplit write sent, in order, on success.
    ///
    /// # Errors
    ///
    /// The unsplit write's first error, wherever the write raised it:
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::ChildTooLarge`] if any child insertion's payload exceeds the row payload of
    ///   `storage`.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`UpdateStatement::group`]'s errors.
    /// * [`DepthColumn::try_from`]'s errors, as [`DbError::CorruptedDbState`], if a child
    ///   insertion's depth doesn't fit in the `depth` column.
    fn unsplit_statements(
        storage: &MariaDbStorageConnector,
        transition: TreeTransition,
        child_ids: &[JobId],
    ) -> Result<Vec<RenderedStatement>, DbError> {
        let statements = UpdateStatement::group(
            transition.updates,
            storage.max_statement_payload,
            storage.max_row_payload,
        )?;
        if let Some(insertion) = transition
            .child_insertions
            .iter()
            .find(|insertion| insertion.payload_size() > storage.max_row_payload)
        {
            return Err(DbError::ChildTooLarge {
                parent_id: insertion.parent_id,
                size: insertion.payload_size(),
                limit: storage.max_row_payload,
            });
        }
        let insertions: Vec<_> = child_ids
            .iter()
            .copied()
            .zip(transition.child_insertions)
            .collect();
        let insert_chunks = chunk_by_rows_and_payload(
            insertions,
            storage.max_statement_payload,
            |(_, insertion)| insertion.payload_size(),
        );
        if insert_chunks.is_empty()
            && let [statement] = statements.as_slice()
            && statement.rows.len() == 1
        {
            return Ok(vec![RenderedStatement::new(
                statement.build_query(Some(storage.fence())),
            )]);
        }

        let mut rendered = vec![
            RenderedStatement::opening("BEGIN"),
            RenderedStatement::opening("check_fence"),
        ];
        rendered.extend(statements.iter().map(RenderedStatement::update));
        for chunk in insert_chunks {
            let rows = chunk
                .into_iter()
                .map(|(id, insertion)| {
                    let depth = DepthColumn::try_from(insertion.depth).map_err(|_| {
                        DbError::CorruptedDbState(format!(
                            "a child of job `{}` has the depth {}, which doesn't fit in the \
                             `depth` column",
                            insertion.parent_id, insertion.depth
                        ))
                    })?;
                    Ok(ChildJobRow {
                        id,
                        depth,
                        insertion,
                    })
                })
                .collect::<Result<Vec<_>, DbError>>()?;
            rendered.push(RenderedStatement::insertion(&rows));
        }
        Ok(rendered)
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

    /// # Returns
    ///
    /// The update of job `job_id` from [`JobState::Running`] to [`JobState::Succeeded`] with
    /// `serialized_outputs`.
    fn succeeded_outputs_update(job_id: JobId, serialized_outputs: Vec<u8>) -> UpdateStatement {
        UpdateStatement {
            from: JobState::Running,
            to: JobState::Succeeded,
            error_message: None,
            rows: vec![UpdateRow {
                serialized_outputs: Some(serialized_outputs),
                ..plain_row(job_id)
            }],
        }
    }

    /// # Returns
    ///
    /// The row of job `job_id` in an update without outputs and aggregator states.
    const fn plain_row(job_id: JobId) -> UpdateRow {
        UpdateRow {
            job_id,
            serialized_outputs: None,
            serialized_aggregator_state: None,
            continuation_id: None,
        }
    }

    /// # Returns
    ///
    /// A child insertion chunk of a row per ID of `ids` and submission of `submissions`, in order,
    /// each a child of `parent_id` under root `root_id` in resource group `resource_group_id`, at
    /// depths 7, 8, and so on.
    fn child_chunk(
        ids: &[JobId],
        submissions: &[Arc<ValidatedCompressedJobSubmission>],
        parent_id: JobId,
        root_id: JobId,
        resource_group_id: ResourceGroupId,
    ) -> Vec<ChildJobRow> {
        ids.iter()
            .zip(submissions)
            .zip(7_u16..)
            .map(|((id, submission), depth)| ChildJobRow {
                id: *id,
                depth,
                insertion: ChildJobInsertion {
                    parent_id,
                    root_id,
                    depth: u32::from(depth),
                    resource_group_id,
                    is_continuation: false,
                    state: JobState::Running,
                    compressed_job_submission: Arc::clone(submission),
                },
            })
            .collect()
    }

    /// # Returns
    ///
    /// The row of job `job_id`, read in a new session of `pool`, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`sqlx::query::Query::fetch_one`]'s errors.
    async fn read_job_row(pool: &MySqlPool, job_id: JobId) -> Result<JobRow, sqlx::Error> {
        const QUERY: &str = "SELECT `state`, `serialized_job_outputs`, `ended_at` IS NOT NULL, \
                             `parent_id`, `root_id`, `depth`, `resource_group_id`, \
                             `compressed_serialized_task_graph`, \
                             `compressed_serialized_job_inputs` FROM `jobs` WHERE `id` = ?";

        let row = sqlx::query(QUERY).bind(job_id).fetch_one(pool).await?;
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

    /// Renders `statement` as the transaction runs it, with each of its binds substituted by the
    /// literal of its value and without its terminating `;`, if it carries neither outputs nor an
    /// error message.
    ///
    /// # Returns
    ///
    /// The rendered text, or `None` if `statement` carries outputs or an error message.
    fn substituted_update_text(statement: &UpdateStatement) -> Option<String> {
        if statement.kind() != StatementKind::Update {
            return None;
        }
        let literals = std::iter::once(quoted(statement.to))
            .chain(statement.rows.iter().map(|row| row.job_id.get().to_string()))
            .chain(std::iter::once(quoted(statement.from)));
        Some(substitute_binds(&statement.build_query(None), literals))
    }

    /// Renders `statement`, which carries outputs and no error message, as the transaction runs it,
    /// with each of its binds substituted by the literal of its value and without its terminating
    /// `;`.
    ///
    /// # Returns
    ///
    /// The rendered text.
    ///
    /// # Panics
    ///
    /// Panics if `statement` carries no outputs.
    fn substituted_outputs_update_text(statement: &UpdateStatement) -> String {
        let rows = &statement.rows;
        assert!(
            rows.iter().all(|row| row.serialized_outputs.is_some()),
            "the statement should carry outputs"
        );
        let arm = |job_id: JobId, payload: &[u8]| [job_id.get().to_string(), hex_literal(payload)];
        let literals = std::iter::once(quoted(statement.to))
            .chain(
                rows.iter()
                    .flat_map(|row| arm(row.job_id, row.serialized_outputs.as_ref().unwrap())),
            )
            .chain(rows.iter().flat_map(|row| {
                row.serialized_aggregator_state
                    .iter()
                    .flat_map(|state| arm(row.job_id, state))
            }))
            .chain(rows.iter().flat_map(|row| {
                row.continuation_id
                    .iter()
                    .flat_map(|id| [row.job_id, *id].map(|id| id.get().to_string()))
            }))
            .chain(rows.iter().map(|row| row.job_id.get().to_string()))
            .chain(std::iter::once(quoted(statement.from)));
        substitute_binds(&statement.build_query(None), literals)
    }

    /// Renders the child job insertion of `chunk` with each of its binds substituted by the literal
    /// of its value and without its terminating `;`.
    ///
    /// # Returns
    ///
    /// The rendered text.
    fn substituted_child_insertion_text(chunk: &[ChildJobRow]) -> String {
        let literals = chunk.iter().flat_map(|row| {
            let submission = &row.insertion.compressed_job_submission;
            [
                row.id.get().to_string(),
                row.insertion.resource_group_id.get().to_string(),
                row.insertion.parent_id.get().to_string(),
                row.insertion.root_id.get().to_string(),
                row.depth.to_string(),
                quoted(JobState::Running),
                hex_literal(submission.compressed_serialized_task_graph()),
                hex_literal(submission.compressed_serialized_job_inputs()),
            ]
        });
        substitute_binds(&build_child_insertion_query(chunk), literals)
    }

    /// # Returns
    ///
    /// The SQL text of `query_builder` with its placeholders replaced by `literals`, in order, and
    /// without its terminating `;`.
    ///
    /// # Panics
    ///
    /// Panics if the statement's SQL text doesn't have one placeholder per literal, or doesn't end
    /// with `;`.
    fn substitute_binds(
        query_builder: &QueryBuilder<'_, MySql>,
        mut literals: impl Iterator<Item = String>,
    ) -> String {
        let mut text = String::new();
        for (index, piece) in query_builder.sql().split('?').enumerate() {
            if index != 0 {
                text.push_str(
                    &literals
                        .next()
                        .expect("every placeholder should have a bind"),
                );
            }
            text.push_str(piece);
        }
        assert!(
            literals.next().is_none(),
            "every bind should have a placeholder"
        );
        text.strip_suffix(';')
            .expect("a statement should end with `;`")
            .to_owned()
    }

    /// # Returns
    ///
    /// `state` as a quoted enum literal.
    fn quoted(state: JobState) -> String {
        format!("'{}'", state.as_str())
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

#[cfg(test)]
mod fence_tests {
    //! Checks in-statement fencing against concurrent fence bumps and older transaction snapshots.

    use std::num::NonZeroU64;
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
    use crate::db::JobIdRangeReservation;
    use crate::db::JobStateUpdate;
    use crate::db::MariaDbStorageConnector;
    use crate::db::SessionManagement;
    use crate::db::TreeTransition;
    use crate::job_submission::ValidatedJobSubmission;
    use crate::job_submission::create_validated_submission;
    use crate::mariadb_test_infra::IsolatedTestDb;
    use crate::mariadb_test_infra::TEST_LOCK_WAIT_TIMEOUT;
    use crate::mariadb_test_infra::create_raw_pool;
    use crate::mariadb_test_infra::create_test_resource_group;
    use crate::mariadb_test_infra::has_mysql_error_number;
    use crate::mariadb_test_infra::register_job;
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
                let job_id = register_job(&holder, rg_id, job_submission.compressed()).await?;
                let update = if has_outputs {
                    holder
                        .apply_tree_transition(
                            TreeTransition {
                                updates: vec![JobStateUpdate::new(
                                    job_id,
                                    JobState::Ready,
                                    JobState::Running,
                                )],
                                child_insertions: Vec::new(),
                            },
                            &[],
                        )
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
                    .execute_fenced_update_statement(&mut raw_tx, &single_row_statement(update))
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
                let job_id = register_job(&holder, rg_id, job_submission.compressed()).await?;
                let initial_state = if write == StaleWrite::SucceedWithOutputs {
                    holder
                        .apply_tree_transition(
                            TreeTransition {
                                updates: vec![JobStateUpdate::new(
                                    job_id,
                                    JobState::Ready,
                                    JobState::Running,
                                )],
                                child_insertions: Vec::new(),
                            },
                            &[],
                        )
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
                let new_job_id = newer
                    .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
                    .await?
                    .first();

                let result = match write {
                    StaleWrite::Register => holder
                        .fenced_register_query(new_job_id, rg_id, job_submission.compressed())
                        .execute(&mut *raw_connection)
                        .await
                        .map(|result| result.rows_affected())
                        .map_err(DbError::from),
                    StaleWrite::Start | StaleWrite::SucceedWithOutputs => {
                        let update = if write == StaleWrite::Start {
                            JobStateUpdate::new(job_id, JobState::Ready, JobState::Running)
                        } else {
                            JobStateUpdate {
                                outputs: Some(vec![b"outputs".to_vec()]),
                                ..JobStateUpdate::new(
                                    job_id,
                                    JobState::Running,
                                    JobState::Succeeded,
                                )
                            }
                        };
                        holder
                            .execute_fenced_update_statement(
                                &mut raw_connection,
                                &single_row_statement(update),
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
