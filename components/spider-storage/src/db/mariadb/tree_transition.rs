use const_format::formatcp;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::io::SerializedTaskOutputs;
use sqlx::MySql;
use sqlx::MySqlConnection;
use sqlx::QueryBuilder;
use sqlx::mysql::MySqlQueryResult;

use crate::db::ChildJobInsertion;
use crate::db::DbError;
use crate::db::JobStateUpdate;
use crate::db::TreeTransition;
use crate::db::mariadb::MariaDbStorageConnector;
use crate::db::mariadb::SELECT_MAX_ALLOWED_PACKET_QUERY;
use crate::db::mariadb::batch::Batch;
use crate::db::mariadb::batch::BatchPlanItem;
use crate::db::mariadb::batch::Statement;
use crate::db::mariadb::batch::StatementKind;
use crate::db::mariadb::batch::StatementLength;
use crate::db::mariadb::batch::StatementText;
use crate::db::mariadb::batch::batch_budget;
use crate::db::mariadb::batch::plan_batches;
use crate::db::mariadb::fence::FencePredicate;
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
    /// within `max_payload` and `max_row_payload`. Unless the transition writes one row in one
    /// autocommit statement, plans the round trips of its job state updates (see
    /// [`plan_update_steps`]) within the batch budget of `max_payload` (see [`batch_budget`]).
    ///
    /// # Returns
    ///
    /// The prepared transition on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`UpdateStatement::group`]'s errors.
    /// * [`chunk_child_insertions`]'s errors.
    pub(super) fn new(
        transition: TreeTransition,
        max_payload: u64,
        max_row_payload: u64,
    ) -> Result<Self, DbError> {
        let mut statements =
            UpdateStatement::group(transition.updates, max_payload, max_row_payload)?;
        let insert_chunks =
            chunk_child_insertions(transition.child_insertions, max_payload, max_row_payload)?;
        let write = if insert_chunks.is_empty()
            && let [statement] = statements.as_slice()
            && statement.rows.len() == 1
        {
            PreparedWrite::SingleRowUpdate(statements.pop().expect("one statement should exist"))
        } else {
            PreparedWrite::Transaction {
                update_steps: plan_update_steps(statements, batch_budget(max_payload)),
                insert_chunks,
            }
        };
        Ok(Self { write })
    }

    /// Binds the child job rows of the transition to `child_ids`, in order.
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
                update_steps,
                insert_chunks,
            } => BoundWrite::Transaction(TransactionWrite {
                update_steps,
                insert_chunks: bind_child_ids(insert_chunks, child_ids)?,
            }),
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
    /// and checks this connector's session fence in it, in one round trip.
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
    pub(super) async fn open_bound_tree_transition(
        &self,
        bound: BoundTreeTransition,
    ) -> Result<OpenTreeTransition, DbError> {
        let write = match bound.write {
            BoundWrite::SingleRowUpdate(statement) => OpenWrite::SingleRowUpdate(statement),
            BoundWrite::Transaction(write) => {
                let transaction = self.begin_fenced_transaction().await?;
                OpenWrite::Transaction { transaction, write }
            }
        };
        Ok(OpenTreeTransition { write })
    }

    /// Writes `open`: its one guarded row update as one autocommit statement with the fence in the
    /// statement, or its job state updates and then its child job rows in its transaction, which it
    /// commits. Each run of updates that [`plan_update_steps`] batched is sent as one text batch;
    /// every other statement is sent as a prepared statement, in its place.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::apply_single_row_update_in_statement`]'s errors.
    /// * [`UpdateStep::execute`]'s errors.
    /// * [`TransactionStatement::execute`]'s errors, which, for a child job insertion,
    ///   [`Self::classify_child_insertion_failure`] maps: a [`DbError::Sql`] into
    ///   [`DbError::PayloadRejected`] if the database rejects a child insertion's payload as too
    ///   large, or if the connection breaks during a child insertion whose payload exceeds the
    ///   database's current `max_allowed_packet`, into [`DbError::CorruptedDbState`] if a child's
    ///   ID is the ID of an existing job, and into [`DbError::Sql`] otherwise.
    ///   [`DbError::CorruptedDbState`] is forwarded unchanged.
    /// * [`ManualTransaction::commit`]'s errors.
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
        for step in &write.update_steps {
            step.execute(&mut transaction).await?;
        }
        for chunk in &write.insert_chunks {
            let Err(e) = TransactionStatement::Insert(chunk)
                .execute(&mut transaction)
                .await
            else {
                continue;
            };
            drop(transaction);
            return Err(self.classify_child_insertion_failure(chunk, e).await);
        }
        transaction.commit(None, |_| Ok::<(), DbError>(())).await
    }

    /// Classifies `error`, the failure of inserting `chunk`, as a payload rejection, a duplicate
    /// job ID or neither. If the connection broke, this re-reads the database's
    /// `max_allowed_packet` on another pooled connection to decide whether the database rejected
    /// `chunk` as too large.
    ///
    /// # Returns
    ///
    /// * [`DbError::PayloadRejected`] wrapping `error`'s [`sqlx::Error`] if:
    ///   * The database rejected `chunk`'s payload as too large.
    ///   * The connection broke and `chunk`'s payload exceeds the re-read `max_allowed_packet`.
    /// * [`DbError::CorruptedDbState`] if a child's ID is the ID of an existing job.
    /// * `error` unchanged otherwise, including if re-reading `max_allowed_packet` fails.
    async fn classify_child_insertion_failure(
        &self,
        chunk: &[ChildJobRow],
        error: DbError,
    ) -> DbError {
        let DbError::Sql(error) = error else {
            return error;
        };
        if is_payload_rejection(&error) {
            return DbError::PayloadRejected(error);
        }
        if is_duplicate_entry(&error) {
            return DbError::CorruptedDbState(format!(
                "a child job's ID was handed out twice: {error}"
            ));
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
    let rows = outputs.map_or_else(
        || UpdateRows::WithoutOutputs(job_ids.to_vec()),
        |outputs| {
            UpdateRows::WithOutputs(
                job_ids
                    .iter()
                    .map(|job_id| OutputsRow {
                        job_id: *job_id,
                        serialized_outputs: outputs.to_vec(),
                    })
                    .collect(),
            )
        },
    );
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

/// The start of a job state update, up to the new state.
const UPDATE_PREFIX: &str = formatcp!(
    "UPDATE `{table}` FORCE INDEX (PRIMARY) SET `state` = ",
    table = JOBS_TABLE_NAME,
);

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
    rows: UpdateRows,
}

impl UpdateStatement {
    /// Groups `updates` into guarded statements.
    ///
    /// Updates are grouped by their `from` and `to` states, whether they carry outputs, and their
    /// error message. Groups that carry outputs come first. Each group is cut into statements of at
    /// most [`IN_LIST_MAX_IDS`] rows. Serialized outputs and the shared error message count toward
    /// `max_payload`, capped at `max_row_payload`. A single row may exceed `max_payload` provided
    /// its outputs and error message together fit `max_row_payload`.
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
    /// * [`DbError::OutputsTooLarge`] if any serialized outputs exceed the space remaining in
    ///   `max_row_payload` after their error message.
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

            let max_outputs_size = max_row_payload - error_size;
            let serialized_outputs = update
                .outputs
                .map(|outputs| {
                    SerializedTaskOutputs::serialize_with_size_hint(&outputs)
                        .map(|serialized| serialized.to_raw())
                        .map_err(|e| DbError::ValueSerializationFailure(Box::new(e)))
                })
                .transpose()?;
            if let Some(size) = serialized_outputs
                .as_ref()
                .map(|outputs| outputs.len() as u64)
                .filter(|size| *size > max_outputs_size)
            {
                return Err(DbError::OutputsTooLarge {
                    job_id: update.job_id,
                    size,
                    limit: max_outputs_size,
                });
            }

            match serialized_outputs {
                Some(serialized_outputs) => UpdateGroup::add(
                    &mut outputs_groups,
                    update.from,
                    update.to,
                    update.error_message,
                    OutputsRow {
                        job_id: update.job_id,
                        serialized_outputs,
                    },
                ),
                None => UpdateGroup::add(
                    &mut plain_groups,
                    update.from,
                    update.to,
                    update.error_message,
                    update.job_id,
                ),
            }
        }

        let mut statements = Vec::new();
        for group in outputs_groups {
            statements.extend(group.into_statements(
                max_payload,
                |row| row.serialized_outputs.len() as u64,
                UpdateRows::WithOutputs,
            ));
        }
        for group in plain_groups {
            statements.extend(group.into_statements(
                max_payload,
                |_| 0,
                UpdateRows::WithoutOutputs,
            ));
        }
        Ok(statements)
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
        if let UpdateRows::WithOutputs(rows) = &self.rows {
            query_builder.push(", `serialized_job_outputs` = CASE `id`");
            for row in rows {
                query_builder
                    .push(" WHEN ")
                    .push_bind(row.job_id)
                    .push(" THEN ")
                    .push_bind(row.serialized_outputs.as_slice());
            }
            query_builder.push(" END");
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
        self.rows.for_each_job_id(|job_id| {
            job_ids.push_bind(job_id);
        });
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
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the write plan of payload statements in text batches is not wired in yet"
        )
    )]
    fn text_len(&self) -> Option<usize> {
        self.write_text::<StatementLength>()
            .map(StatementLength::get)
    }

    /// Writes the statement as it runs in a transaction, for a text batch, unless it carries an
    /// error message: [`Self::build_query`]'s statement without a fence, with its IDs and states as
    /// literals and its outputs as hexadecimal literals.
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
        if let UpdateRows::WithOutputs(rows) = &self.rows {
            text = text.sql(", `serialized_job_outputs` = CASE `id`");
            for row in rows {
                text = text
                    .sql(" WHEN ")
                    .id(row.job_id)
                    .sql(" THEN ")
                    .hex(&row.serialized_outputs);
            }
            text = text.sql(" END");
        }
        if self.to.is_terminal() {
            text = text.sql(ENDED_AT_ASSIGNMENT);
        }
        text = text.sql(" WHERE `id` IN (");
        text = match &self.rows {
            UpdateRows::WithOutputs(rows) => write_id_list(text, rows.iter().map(|row| row.job_id)),
            UpdateRows::WithoutOutputs(job_ids) => write_id_list(text, job_ids.iter().copied()),
        };
        Some(text.sql(") AND `state` = ").job_state(self.from))
    }

    /// # Returns
    ///
    /// The statement's kind: an update of an error message if it carries one, or else an update of
    /// outputs if it carries them, or else a plain update.
    const fn kind(&self) -> StatementKind {
        if self.error_message.is_some() {
            return StatementKind::UpdateErrorMessage;
        }
        match self.rows {
            UpdateRows::WithOutputs(_) => StatementKind::UpdateOutputs,
            UpdateRows::WithoutOutputs(_) => StatementKind::Update,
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
        let mut job_ids = Vec::with_capacity(self.rows.len());
        self.rows.for_each_job_id(|job_id| job_ids.push(job_id));
        Err(DbError::CorruptedDbState(format!(
            "expected jobs {job_ids:?} in state {from} to move to {to}, but only {matched_rows} \
             of them matched",
            from = self.from,
            to = self.to,
        )))
    }
}

/// The rows of an [`UpdateStatement`]: either every row carries outputs or none does.
#[derive(Debug)]
enum UpdateRows {
    WithOutputs(Vec<OutputsRow>),
    WithoutOutputs(Vec<JobId>),
}

impl UpdateRows {
    const fn len(&self) -> usize {
        match self {
            Self::WithOutputs(rows) => rows.len(),
            Self::WithoutOutputs(job_ids) => job_ids.len(),
        }
    }

    /// Calls `func` with the job ID of each row, in row order.
    ///
    /// # Type Parameters
    ///
    /// * `FuncType` - The type of `func`, which visits a job ID.
    fn for_each_job_id<FuncType: FnMut(JobId)>(&self, mut func: FuncType) {
        match self {
            Self::WithOutputs(rows) => {
                for row in rows {
                    func(row.job_id);
                }
            }
            Self::WithoutOutputs(job_ids) => {
                for job_id in job_ids {
                    func(*job_id);
                }
            }
        }
    }
}

/// A row of an [`UpdateStatement`] that carries outputs.
#[derive(Debug)]
struct OutputsRow {
    job_id: JobId,
    serialized_outputs: Vec<u8>,
}

/// The updates of a tree transition that share their `from` and `to` states and their error
/// message, before they are cut into [`UpdateStatement`]s.
///
/// # Type Parameters
///
/// * `RowType` - The type of the group's rows: [`OutputsRow`] for updates that carry outputs, or
///   [`JobId`] for updates that don't.
struct UpdateGroup<RowType> {
    from: JobState,
    to: JobState,
    error_message: Option<String>,
    rows: Vec<RowType>,
}

impl<RowType> UpdateGroup<RowType> {
    /// Adds `row` to the group in `groups` with the given `from`, `to`, and `error_message`,
    /// creating that group at the end of `groups` if none exists.
    fn add(
        groups: &mut Vec<Self>,
        from: JobState,
        to: JobState,
        error_message: Option<String>,
        row: RowType,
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
    /// the group's error message plus each row's `row_payload`, and a statement takes no further
    /// row once that row would push its payload past `max_payload`, but always takes its first row.
    ///
    /// # Type Parameters
    ///
    /// * `RowPayloadType` - The type of `row_payload`, which returns a row's payload size.
    /// * `IntoRowsType` - The type of `into_rows`, which wraps a statement's rows into
    ///   [`UpdateRows`].
    ///
    /// # Returns
    ///
    /// The statements, in row order, with each statement's rows wrapped by `into_rows`.
    fn into_statements<
        RowPayloadType: Fn(&RowType) -> u64,
        IntoRowsType: Fn(Vec<RowType>) -> UpdateRows,
    >(
        self,
        max_payload: u64,
        row_payload: RowPayloadType,
        into_rows: IntoRowsType,
    ) -> Vec<UpdateStatement> {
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
                let row_payload = row_payload(row);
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
                rows: into_rows(chunk),
            });
        }
        statements
    }
}

/// How a prepared tree transition writes: one guarded row update in one autocommit statement, or
/// any statements in one transaction.
enum PreparedWrite {
    SingleRowUpdate(UpdateStatement),
    Transaction {
        update_steps: Vec<UpdateStep>,
        insert_chunks: Vec<Vec<PreparedChildRow>>,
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

/// The statements of a tree transition that writes in one transaction: its job state updates, in
/// the round trips that run them, then its child job insertions.
struct TransactionWrite {
    update_steps: Vec<UpdateStep>,
    insert_chunks: Vec<Vec<ChildJobRow>>,
}

/// One round trip of a transaction's job state updates.
enum UpdateStep {
    /// Consecutive updates without outputs or an error message, sent as one text batch of their
    /// rendered statements.
    Batch {
        statements: Vec<UpdateStatement>,
        batch: Batch,
    },

    /// One update, sent as a prepared statement.
    Prepared(UpdateStatement),
}

impl UpdateStep {
    /// Runs the step's updates in `transaction` and checks, in order, that each matched every one
    /// of its rows.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::run`]'s errors.
    /// * [`BatchResults::next`](crate::db::mariadb::batch::BatchResults::next)'s errors.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors.
    /// * [`TransactionStatement::execute`]'s errors.
    async fn execute(&self, transaction: &mut ManualTransaction) -> Result<(), DbError> {
        match self {
            Self::Batch { statements, batch } => {
                transaction
                    .run(batch, |results| {
                        for statement in statements {
                            statement.ensure_every_row_matched(results.next()?.rows_affected())?;
                        }
                        Ok(())
                    })
                    .await
            }
            Self::Prepared(statement) => {
                TransactionStatement::Update(statement)
                    .execute(transaction)
                    .await
            }
        }
    }
}

/// One statement of a tree transition that writes in one transaction.
///
/// # Type Parameters
///
/// * `'write_lifetime` - The lifetime of the borrowed statements of the transaction.
#[derive(Clone, Copy)]
enum TransactionStatement<'write_lifetime> {
    Update(&'write_lifetime UpdateStatement),
    Insert(&'write_lifetime [ChildJobRow]),
}

impl<'write_lifetime> TransactionStatement<'write_lifetime> {
    /// Builds the statement as the transaction runs it: a job state update relies on the fence
    /// check of the transaction rather than on a fence in the statement.
    ///
    /// # Returns
    ///
    /// The query builder holding the statement's SQL text and binds.
    fn build_query(self) -> QueryBuilder<'write_lifetime, MySql> {
        match self {
            Self::Update(statement) => statement.build_query(None),
            Self::Insert(chunk) => build_child_insertion_query(chunk),
        }
    }

    /// # Returns
    ///
    /// The statement's kind.
    const fn kind(self) -> StatementKind {
        match self {
            Self::Update(statement) => statement.kind(),
            Self::Insert(_) => StatementKind::InsertChildren,
        }
    }

    /// Runs the statement as a prepared statement in `transaction` and checks that it wrote every
    /// one of its rows.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`DbError::CorruptedDbState`] if the database inserts a different number of child rows
    ///   than the statement has.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ManualTransaction::execute_prepared`]'s errors.
    /// * [`UpdateStatement::ensure_every_row_matched`]'s errors.
    async fn execute(self, transaction: &mut ManualTransaction) -> Result<(), DbError> {
        let num_written_rows = transaction
            .execute_prepared(self.kind(), self.build_query().build())
            .await?
            .rows_affected();
        match self {
            Self::Update(statement) => statement.ensure_every_row_matched(num_written_rows),
            Self::Insert(chunk) if usize::try_from(num_written_rows) != Ok(chunk.len()) => {
                Err(DbError::CorruptedDbState(format!(
                    "inserted {} child jobs, but the database inserted {num_written_rows} rows",
                    chunk.len(),
                )))
            }
            Self::Insert(_) => Ok(()),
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

/// # Returns
///
/// Whether the child job `INSERT` of `chunk` exceeds what a database whose `max_allowed_packet` is
/// `max_allowed_packet` accepts, that is, whether the sum of the rows'
/// [`ChildJobInsertion::payload_size`] exceeds `max_allowed_packet` less
/// [`MAX_STATEMENT_OVERHEAD`].
fn exceeds_max_allowed_packet(chunk: &[ChildJobRow], max_allowed_packet: u64) -> bool {
    let payload: u64 = chunk.iter().map(ChildJobRow::payload_size).sum();
    payload > max_allowed_packet.saturating_sub(MAX_STATEMENT_OVERHEAD)
}

/// Builds the multi-row child job `INSERT` of `chunk`, which inserts each row under its ID in
/// [`JobState::Running`].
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
            .push_bind(JobState::Running)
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
/// [`build_child_insertion_query`]'s statement with its IDs, depths and state as literals and its
/// payloads as hexadecimal literals.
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
            .job_state(JobState::Running)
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

/// Plans the round trips of `statements`, the job state updates of a transaction, in order: each
/// maximal run of consecutive updates without outputs that [`UpdateStatement::to_text_statement`]
/// renders is split greedily into text batches within `budget` (see [`plan_batches`]), and every
/// other update, or an update whose rendered statement alone exceeds `budget`, is sent as a
/// prepared statement in its place.
///
/// # Returns
///
/// The steps, which run every update of `statements` once, in order.
fn plan_update_steps(statements: Vec<UpdateStatement>, budget: usize) -> Vec<UpdateStep> {
    let mut steps = Vec::new();
    let mut run = Vec::new();
    for statement in statements {
        let text = match statement.rows {
            UpdateRows::WithOutputs(_) => None,
            UpdateRows::WithoutOutputs(_) => statement.to_text_statement(),
        };
        if let Some(text) = text {
            run.push((statement, text));
            continue;
        }
        plan_text_run(std::mem::take(&mut run), budget, &mut steps);
        steps.push(UpdateStep::Prepared(statement));
    }
    plan_text_run(run, budget, &mut steps);
    steps
}

/// Plans `run`, consecutive updates each with its rendered statement, as the text batches of
/// [`plan_batches`] within `budget`, and appends the planned steps to `steps`, in order.
///
/// # Panics
///
/// Panics if [`plan_batches`] doesn't plan every statement of `run` once, in order.
fn plan_text_run(
    run: Vec<(UpdateStatement, Statement)>,
    budget: usize,
    steps: &mut Vec<UpdateStep>,
) {
    let lengths: Vec<usize> = run.iter().map(|(_, text)| text.len()).collect();
    let mut run = run.into_iter();
    for item in plan_batches(&lengths, budget) {
        match item {
            BatchPlanItem::Batch(range) => {
                let (statements, texts): (Vec<_>, Vec<_>) = run.by_ref().take(range.len()).unzip();
                steps.push(UpdateStep::Batch {
                    statements,
                    batch: Batch::new(texts),
                });
            }
            BatchPlanItem::Alone(_) => {
                let (statement, _) = run
                    .next()
                    .expect("the plan should cover every statement of the run once");
                steps.push(UpdateStep::Prepared(statement));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::time::Duration;

    use spider_core::job::JobState;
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
    use super::ChildJobRow;
    use super::IN_LIST_MAX_IDS;
    use super::MAX_STATEMENT_OVERHEAD;
    use super::OutputsRow;
    use super::TransactionStatement;
    use super::UpdateRows;
    use super::UpdateStatement;
    use super::UpdateStep;
    use super::chunk_by_rows_and_payload;
    use super::chunk_child_insertions;
    use super::exceeds_max_allowed_packet;
    use super::write_child_insertion_text;
    use crate::db::ChildJobInsertion;
    use crate::db::DbError;
    use crate::db::ExternalJobOrchestration;
    use crate::db::InternalJobOrchestration;
    use crate::db::JobIdRangeReservation;
    use crate::db::JobStateUpdate;
    use crate::db::MariaDbStorageConnector;
    use crate::db::TreeTransition;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::batch::StatementLength;
    use crate::db::mariadb::batch::batch_budget;
    use crate::db::mariadb::fence::FencePredicate;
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
                    expected: Ok((2 + 1 + 1, 1 + 1 + 1 + 1)),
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
                    expected: Ok((2 + 1 + 2 + 1 + 1 + 1, 1 + 1 + 1 + 1 + 1 + 1 + 1)),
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
                    expected: Ok((2 + 1 + 3, 1 + 1 + 3 + 1)),
                    ..self.case(
                        "children cut by rows",
                        vec![self.blocking(1)],
                        std::iter::repeat_n((1, 1, &self.small), 1_001),
                    )
                },
                CorpusCase {
                    expected: Ok((2 + 1 + 3, 1 + 1 + 3 + 1)),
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
                .map(|row_index| OutputsRow {
                    job_id: ids[(index + row_index) % ids.len()],
                    serialized_outputs: outputs[(index + row_index) % outputs.len()].clone(),
                })
                .collect();
            let statement = UpdateStatement {
                from: JobState::Running,
                to,
                error_message: None,
                rows: UpdateRows::WithOutputs(rows),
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
            rows: UpdateRows::WithoutOutputs(ids.to_vec()),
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
        TransactionStatement::Insert(&chunk(prepared_child_ids))
            .build_query()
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
    async fn a_chunk_exceeds_the_max_allowed_packet_by_its_total_payload_and_the_overhead() {
        let child = create_test_prepared_child(0).await;
        let size = child.submission().size();
        let chunk: Vec<_> = (1..=2)
            .map(|parent_id| ChildJobRow {
                id: JobId::from(parent_id + 2),
                depth: 1,
                insertion: ChildJobInsertion {
                    parent_id: JobId::from(parent_id),
                    root_id: JobId::from(1),
                    depth: 1,
                    resource_group_id: ResourceGroupId::random(),
                    compressed_job_submission: Arc::clone(child.submission()),
                },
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
            known_resource_groups: KnownResourceGroups::default(),
        }
    }

    /// Prepares `transition` with `storage` and binds its child insertions to `child_ids`.
    ///
    /// # Returns
    ///
    /// A tuple on success, containing:
    ///
    /// * The statements that opening and writing the transition send, in order, each statement of a
    ///   text batch on its own.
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
                let mut rendered = vec![
                    RenderedStatement::opening("BEGIN"),
                    RenderedStatement::opening("check_fence"),
                ];
                for step in &write.update_steps {
                    match step {
                        UpdateStep::Batch { batch, .. } => {
                            rendered.extend(batch.statements().iter().map(RenderedStatement::text));
                        }
                        UpdateStep::Prepared(statement) => {
                            rendered.push(RenderedStatement::new(
                                TransactionStatement::Update(statement).build_query(),
                            ));
                        }
                    }
                }
                rendered.extend(write.insert_chunks.iter().map(|chunk| {
                    RenderedStatement::new(TransactionStatement::Insert(chunk).build_query())
                }));
                let num_round_trips = 1 + write.update_steps.len() + write.insert_chunks.len() + 1;
                Ok((rendered, num_round_trips))
            }
        }
    }

    /// Mirrors the unsplit write that preceded the prepare, open and write split: groups the
    /// updates, checks and chunks the child insertions under their IDs, and converts each chunk's
    /// depths as it inserts the chunk. An update without outputs or an error message whose
    /// statement, with its binds substituted as literals, fits the batch budget of `storage` is
    /// rendered as that text (see [`substituted_update_text`]).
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
        const INSERT_PREFIX: &str =
            "INSERT INTO `jobs` (`id`, `resource_group_id`, `parent_id`, `root_id`, `depth`, \
             `state`, `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) ";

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
        let budget = batch_budget(storage.max_statement_payload);
        rendered.extend(statements.iter().map(|statement| {
            substituted_update_text(statement)
                .filter(|text| text.len() <= budget)
                .map_or_else(
                    || RenderedStatement::new(statement.build_query(None)),
                    |sql| RenderedStatement {
                        sql,
                        binds: String::new(),
                    },
                )
        }));
        for chunk in &insert_chunks {
            let depths = chunk
                .iter()
                .map(|(_, insertion)| {
                    DepthColumn::try_from(insertion.depth).map_err(|_| {
                        DbError::CorruptedDbState(format!(
                            "a child of job `{}` has the depth {}, which doesn't fit in the \
                             `depth` column",
                            insertion.parent_id, insertion.depth
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut query_builder = QueryBuilder::<MySql>::new(INSERT_PREFIX);
            query_builder.push_values(
                chunk.iter().zip(depths),
                |mut row, ((id, insertion), depth)| {
                    row.push_bind(*id)
                        .push_bind(insertion.resource_group_id)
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
                },
            );
            query_builder.push(";");
            rendered.push(RenderedStatement::new(query_builder));
        }
        Ok(rendered)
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
            rows: UpdateRows::WithOutputs(vec![OutputsRow {
                job_id,
                serialized_outputs,
            }]),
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
        let UpdateRows::WithoutOutputs(job_ids) = &statement.rows else {
            return None;
        };
        if statement.error_message.is_some() {
            return None;
        }
        let literals = std::iter::once(quoted(statement.to))
            .chain(job_ids.iter().map(|job_id| job_id.get().to_string()))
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
        let UpdateRows::WithOutputs(rows) = &statement.rows else {
            panic!("the statement should carry outputs");
        };
        let literals = std::iter::once(quoted(statement.to))
            .chain(rows.iter().flat_map(|row| {
                [
                    row.job_id.get().to_string(),
                    hex_literal(&row.serialized_outputs),
                ]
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
        substitute_binds(&TransactionStatement::Insert(chunk).build_query(), literals)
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
