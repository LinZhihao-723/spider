//! Text batches: statements whose values are literals only, sent together as one text query in one
//! round trip, and the reader of their per-statement results.

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Debug;
use std::ops::Range;

use spider_core::job::JobState;
use spider_core::types::id::Id;
use sqlx::FromRow;
use sqlx::mysql::MySqlRow;

use crate::db::DbError;

/// The most bytes of SQL text that a batch carries, unless the database's statement payload limit
/// is lower.
pub(super) const BATCH_BUDGET: usize = 64 * 1024;

/// The errors of reading a text batch's results, and of the transaction guard that sends batches.
#[derive(thiserror::Error, Debug)]
pub(super) enum BatchError {
    #[error(
        "the transaction's connection is unusable: an earlier command on it failed or was \
         cancelled"
    )]
    Poisoned,

    #[error(transparent)]
    Sql(#[from] sqlx::Error),
}

impl From<BatchError> for DbError {
    fn from(error: BatchError) -> Self {
        match error {
            BatchError::Poisoned => Self::Sql(sqlx::Error::Protocol(error.to_string())),
            BatchError::Sql(error) => Self::Sql(error),
        }
    }
}

/// The SQL text of a statement under construction, built from constant SQL and typed literals only,
/// so that no string is ever interpolated into it: either the text itself ([`Statement`]) or only
/// its length ([`StatementLength`]), so that one statement shape gives both.
pub(super) trait StatementText: Sized {
    /// Factory function.
    ///
    /// # Parameters
    ///
    /// * `kind` - The kind of the statement.
    /// * `sql` - The constant SQL that the statement starts with.
    ///
    /// # Returns
    ///
    /// The text of a statement of `kind` that starts with `sql`.
    fn new(kind: StatementKind, sql: &'static str) -> Self;

    /// # Parameters
    ///
    /// * `sql` - The constant SQL to append.
    ///
    /// # Returns
    ///
    /// This text followed by `sql`.
    fn sql(self, sql: &'static str) -> Self;

    /// # Parameters
    ///
    /// * `value` - The value to append.
    ///
    /// # Returns
    ///
    /// This text followed by `value` as a decimal literal.
    fn decimal(self, value: u64) -> Self;

    /// # Parameters
    ///
    /// * `state` - The job state to append.
    ///
    /// # Returns
    ///
    /// This text followed by `state` as a quoted enum literal.
    fn job_state(self, state: JobState) -> Self;

    /// # Parameters
    ///
    /// * `pieces` - The pieces of the bytes to append, in order.
    ///
    /// # Returns
    ///
    /// This text followed by the bytes of `pieces`, joined in order, as one hexadecimal literal:
    /// `X'`, two uppercase hexadecimal digits per byte and `'`.
    fn hex_concat(self, pieces: &[&[u8]]) -> Self;

    /// # Parameters
    ///
    /// * `bytes` - The bytes to append.
    ///
    /// # Returns
    ///
    /// This text followed by `bytes` as a hexadecimal literal (see [`Self::hex_concat`]).
    fn hex(self, bytes: &[u8]) -> Self {
        self.hex_concat(&[bytes])
    }

    /// # Type Parameters
    ///
    /// * `TypeMarker` - The kind of the ID.
    ///
    /// # Parameters
    ///
    /// * `id` - The ID to append.
    ///
    /// # Returns
    ///
    /// This text followed by `id` as a decimal literal.
    fn id<TypeMarker: Copy + Debug + PartialEq + Eq>(self, id: Id<TypeMarker>) -> Self {
        self.decimal(id.get())
    }
}

/// What a statement of a database command does, which names the statement in a log in place of its
/// SQL text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(super) enum StatementKind {
    SetIsolationLevel,
    Begin,
    Commit,
    Rollback,
    ReadFence,
    ProbeFence,
    ReadSubmittedJob,
    ReadCounter,
    AdvanceCounter,
    ReadResourceGroup,
    Update,
    UpdateOutputs,
    UpdateErrorMessage,
    InsertChildren,
    InsertJob,
    InsertAggregators,
    UpdateAggregators,

    /// A statement that only a test sends.
    #[cfg(test)]
    Test,
}

impl StatementKind {
    /// # Returns
    ///
    /// The kind's label in a log.
    pub(super) fn label(self) -> &'static str {
        self.into()
    }
}

/// One statement of a batch, rendered from constant SQL and typed literals only, so that no string
/// is ever interpolated into it.
///
/// Its [`Debug`] output shows its kind and length only, never its text, so that a payload in the
/// text never reaches a log.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Statement {
    kind: StatementKind,
    text: String,
}

impl Statement {
    /// # Returns
    ///
    /// The statement's kind.
    pub(super) const fn kind(&self) -> StatementKind {
        self.kind
    }

    /// # Returns
    ///
    /// The number of bytes of the statement's SQL text.
    pub(super) const fn len(&self) -> usize {
        self.text.len()
    }

    /// # Returns
    ///
    /// The statement's SQL text.
    pub(super) fn as_str(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
impl Statement {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A statement of [`StatementKind::Test`] that starts with the constant SQL `sql`.
    pub(super) fn test(sql: &'static str) -> Self {
        Self::new(StatementKind::Test, sql)
    }
}

impl StatementText for Statement {
    fn new(kind: StatementKind, sql: &'static str) -> Self {
        Self {
            kind,
            text: sql.to_owned(),
        }
    }

    fn sql(mut self, sql: &'static str) -> Self {
        self.text.push_str(sql);
        self
    }

    fn decimal(mut self, value: u64) -> Self {
        self.text.push_str(&value.to_string());
        self
    }

    fn job_state(mut self, state: JobState) -> Self {
        self.text.push_str(state.as_quoted_str());
        self
    }

    fn hex_concat(mut self, pieces: &[&[u8]]) -> Self {
        const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";

        self.text.reserve(hex_literal_len(
            pieces.iter().map(|piece| piece.len()).sum(),
        ));
        self.text.push_str("X'");
        for byte in pieces.iter().copied().flatten() {
            self.text
                .push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
            self.text
                .push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
        }
        self.text.push('\'');
        self
    }
}

impl Debug for Statement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Statement")
            .field("kind", &self.kind)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// The length of a statement's SQL text, computed from its constant SQL and the sizes of its
/// literals without rendering the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StatementLength {
    len: usize,
}

impl StatementLength {
    /// # Returns
    ///
    /// The number of bytes of the statement's SQL text.
    pub(super) const fn get(self) -> usize {
        self.len
    }
}

impl StatementText for StatementLength {
    fn new(_: StatementKind, sql: &'static str) -> Self {
        Self { len: sql.len() }
    }

    fn sql(self, sql: &'static str) -> Self {
        Self {
            len: self.len + sql.len(),
        }
    }

    fn decimal(self, value: u64) -> Self {
        Self {
            len: self.len + decimal_literal_len(value),
        }
    }

    fn job_state(self, state: JobState) -> Self {
        Self {
            len: self.len + state.as_quoted_str().len(),
        }
    }

    fn hex_concat(self, pieces: &[&[u8]]) -> Self {
        Self {
            len: self.len + hex_literal_len(pieces.iter().map(|piece| piece.len()).sum()),
        }
    }
}

/// Statements that are sent together, in order, as one text query.
///
/// Its [`Debug`] output shows its statements' kinds and lengths only.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Batch {
    statements: Vec<Statement>,
}

impl Batch {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A batch of `statements`, in order.
    pub(super) const fn new(statements: Vec<Statement>) -> Self {
        Self { statements }
    }

    /// # Returns
    ///
    /// The batch's statements, in order.
    pub(super) fn statements(&self) -> &[Statement] {
        &self.statements
    }

    /// # Returns
    ///
    /// The number of bytes of the batch's SQL text.
    pub(super) fn len(&self) -> usize {
        rendered_len(self.statements.iter().map(Statement::len))
    }
}

impl Debug for Batch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Batch")
            .field("statements", &self.statements)
            .field("len", &self.len())
            .finish()
    }
}

/// One item of a batch plan, in the order of the planned statements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BatchPlanItem {
    /// The statements of this index range, sent as one batch.
    Batch(Range<usize>),

    /// The statement of this index, which alone exceeds the budget, sent on its own as a prepared
    /// statement.
    Alone(usize),
}

/// The results of the statements of a batch that a reader reads, in statement order.
///
/// A reader takes one result per statement with [`Self::next`] and checks it before it takes the
/// next one, so that a check of an earlier statement's result wins over a later statement's error.
#[derive(Debug)]
pub(super) struct BatchResults {
    results: VecDeque<StatementResult>,
    failure: Option<sqlx::Error>,
}

impl BatchResults {
    /// Takes the result of the next statement.
    ///
    /// # Returns
    ///
    /// The next statement's result on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`sqlx::Error::Protocol`] if the database returned no result for the next statement and no
    ///   error either.
    ///
    /// ## Forwarded from values
    ///
    /// * The error that the next statement failed with, which ended the batch.
    pub(super) fn next(&mut self) -> Result<StatementResult, sqlx::Error> {
        if let Some(result) = self.results.pop_front() {
            return Ok(result);
        }
        if let Some(failure) = self.failure.take() {
            // yscope-linter: allow(errors-doc-opaque): the error that ended the batch at this
            // statement
            return Err(failure);
        }
        Err(sqlx::Error::Protocol(
            "the database returned fewer results than the batch has statements".to_owned(),
        ))
    }

    /// Checks that a reader read every result and the error, if any, of the batch.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`sqlx::Error::Protocol`] if a result was left unread.
    ///
    /// ## Forwarded from values
    ///
    /// * The error that a statement that the reader didn't read failed with.
    fn finish(self) -> Result<(), sqlx::Error> {
        if let Some(failure) = self.failure {
            // yscope-linter: allow(errors-doc-opaque): the error of a statement left unread
            return Err(failure);
        }
        if !self.results.is_empty() {
            return Err(sqlx::Error::Protocol(format!(
                "{} results of the batch were left unread",
                self.results.len()
            )));
        }
        Ok(())
    }
}

/// The result of one statement that succeeded: its rows, if any, and its count of affected (for an
/// `UPDATE`, matched) rows.
#[derive(Debug)]
pub(super) struct StatementResult {
    rows: Vec<MySqlRow>,
    rows_affected: u64,
}

impl StatementResult {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The result of a statement that returned `rows` and affected `rows_affected` rows.
    pub(super) const fn new(rows: Vec<MySqlRow>, rows_affected: u64) -> Self {
        Self {
            rows,
            rows_affected,
        }
    }

    /// # Returns
    ///
    /// The number of rows that the statement affected; for an `UPDATE`, the number of rows that it
    /// matched.
    pub(super) const fn rows_affected(&self) -> u64 {
        self.rows_affected
    }

    /// # Returns
    ///
    /// The statement's rows.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "no job path reads a batch's rows beyond the first so far"
        )
    )]
    pub(super) fn into_rows(self) -> Vec<MySqlRow> {
        self.rows
    }

    /// Decodes the statement's first row, if any.
    ///
    /// # Type Parameters
    ///
    /// * `RowType` - The type the row is decoded into.
    ///
    /// # Returns
    ///
    /// The first row, or `None` if the statement returned no row, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`FromRow::from_row`]'s errors.
    pub(super) fn into_optional<RowType: for<'row> FromRow<'row, MySqlRow>>(
        self,
    ) -> Result<Option<RowType>, sqlx::Error> {
        self.rows.first().map(RowType::from_row).transpose()
    }

    /// Decodes every row of the statement.
    ///
    /// # Type Parameters
    ///
    /// * `RowType` - The type each row is decoded into.
    ///
    /// # Returns
    ///
    /// The rows, in order, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`FromRow::from_row`]'s errors.
    pub(super) fn into_all<RowType: for<'row> FromRow<'row, MySqlRow>>(
        self,
    ) -> Result<Vec<RowType>, sqlx::Error> {
        self.rows.iter().map(RowType::from_row).collect()
    }

    /// Decodes the first column of the statement's first row, if any.
    ///
    /// # Type Parameters
    ///
    /// * `ValueType` - The type the value is decoded into.
    ///
    /// # Returns
    ///
    /// The first row's first column, or `None` if the statement returned no row, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::into_optional`]'s errors.
    pub(super) fn into_optional_scalar<ValueType>(self) -> Result<Option<ValueType>, sqlx::Error>
    where
        (ValueType,): for<'row> FromRow<'row, MySqlRow>, {
        Ok(self.into_optional::<(ValueType,)>()?.map(|(value,)| value))
    }
}

/// What a command's result stream delivered: one result per statement that succeeded, in order, and
/// the error that ended the stream, if any.
#[derive(Debug)]
pub(super) struct StreamOutcome {
    results: Vec<StatementResult>,
    failure: Option<sqlx::Error>,
}

impl StreamOutcome {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The outcome of a stream that delivered `results` and then ended with `failure`, or without
    /// an error if `failure` is `None`.
    pub(super) const fn new(results: Vec<StatementResult>, failure: Option<sqlx::Error>) -> Self {
        Self { results, failure }
    }

    /// Reads the outcome of a command that ran `num_leading` statements of the transaction guard,
    /// then a caller's batch of `num_batch_statements` statements, then `num_trailing` statements
    /// of the guard: checks the leading statements' results, lets `read` read and check the
    /// batch's, and then checks the trailing statements' results.
    ///
    /// An error of a statement that `read` reads is returned only if `read` returns it, after its
    /// checks of the earlier statements' results; an error of a trailing statement is returned only
    /// if `read` succeeds.
    ///
    /// # Type Parameters
    ///
    /// * `Output` - What `read` returns.
    /// * `ErrorType` - The error type of `read`.
    ///
    /// # Returns
    ///
    /// What `read` returns on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`BatchError::Sql`], as [`ErrorType`], if:
    ///   * a leading or trailing statement failed or returned no result; or
    ///   * the database returned more results than the command has statements.
    ///
    /// ## Forwarded from calls
    ///
    /// * `read`'s errors.
    /// * [`BatchResults::finish`]'s errors, as [`BatchError::Sql`].
    pub(super) fn read<Output, ErrorType: From<BatchError>>(
        self,
        num_leading: usize,
        num_batch_statements: usize,
        num_trailing: usize,
        read: impl FnOnce(&mut BatchResults) -> Result<Output, ErrorType>,
    ) -> Result<Output, ErrorType> {
        let Self {
            results,
            mut failure,
        } = self;
        let mut results = results.into_iter();
        for _ in 0..num_leading {
            if results.next().is_none() {
                return Err(BatchError::Sql(missing_result(failure)).into());
            }
        }
        let batch_results: VecDeque<StatementResult> =
            results.by_ref().take(num_batch_statements).collect();
        let batch_failure = if batch_results.len() < num_batch_statements {
            failure.take()
        } else {
            None
        };
        let mut batch_results = BatchResults {
            results: batch_results,
            failure: batch_failure,
        };
        let output = read(&mut batch_results)?;
        batch_results.finish().map_err(BatchError::Sql)?;
        for _ in 0..num_trailing {
            if results.next().is_none() {
                return Err(BatchError::Sql(missing_result(failure)).into());
            }
        }
        if let Some(failure) = failure {
            return Err(BatchError::Sql(failure).into());
        }
        let num_extra_results = results.len();
        if num_extra_results != 0 {
            return Err(BatchError::Sql(sqlx::Error::Protocol(format!(
                "the database returned {num_extra_results} more results than the command has \
                 statements"
            )))
            .into());
        }
        Ok(output)
    }
}

/// # Returns
///
/// The budget of a batch's SQL text: [`BATCH_BUDGET`], capped at `max_statement_payload`.
pub(super) fn batch_budget(max_statement_payload: u64) -> usize {
    usize::try_from(max_statement_payload).map_or(BATCH_BUDGET, |max| max.min(BATCH_BUDGET))
}

/// Plans a run of statements, in order, as batches of consecutive statements whose SQL text fits
/// `budget`, each holding as many of the next statements as fit; a statement that alone exceeds
/// `budget` is planned on its own, in its place.
///
/// # Returns
///
/// The plan's items, which cover the statements of `statement_lengths` once each, in order.
pub(super) fn plan_batches(statement_lengths: &[usize], budget: usize) -> Vec<BatchPlanItem> {
    let mut plan = Vec::new();
    let mut batch_start = 0;
    let mut batch_len = 0;
    for (index, &statement_len) in statement_lengths.iter().enumerate() {
        if statement_len > budget {
            if batch_start < index {
                plan.push(BatchPlanItem::Batch(batch_start..index));
            }
            plan.push(BatchPlanItem::Alone(index));
            batch_start = index + 1;
            batch_len = 0;
            continue;
        }
        let extended_len = if batch_start < index {
            batch_len + STATEMENT_SEPARATOR.len() + statement_len
        } else {
            statement_len
        };
        if extended_len > budget {
            plan.push(BatchPlanItem::Batch(batch_start..index));
            batch_start = index;
            batch_len = statement_len;
            continue;
        }
        batch_len = extended_len;
    }
    if batch_start < statement_lengths.len() {
        plan.push(BatchPlanItem::Batch(batch_start..statement_lengths.len()));
    }
    plan
}

/// # Type Parameters
///
/// * `'statement_lifetime` - The lifetime of the borrowed statements.
///
/// # Returns
///
/// The SQL text of `statements`, in order, as one text query.
pub(super) fn render<'statement_lifetime>(
    statements: impl IntoIterator<Item = &'statement_lifetime Statement>,
) -> String {
    let mut text = String::new();
    for statement in statements {
        if !text.is_empty() {
            text.push_str(STATEMENT_SEPARATOR);
        }
        text.push_str(statement.as_str());
    }
    text
}

/// # Returns
///
/// The number of bytes of the SQL text of statements of `statement_lengths`, rendered as one batch.
pub(super) fn rendered_len(statement_lengths: impl ExactSizeIterator<Item = usize>) -> usize {
    let num_separators = statement_lengths.len().saturating_sub(1);
    statement_lengths.sum::<usize>() + num_separators * STATEMENT_SEPARATOR.len()
}

/// What separates two statements in a batch's SQL text.
const STATEMENT_SEPARATOR: &str = "; ";

/// # Returns
///
/// The number of bytes of `value` as a decimal literal.
const fn decimal_literal_len(mut value: u64) -> usize {
    let mut len = 1;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

/// # Returns
///
/// The number of bytes of a hexadecimal literal of `num_bytes` bytes.
const fn hex_literal_len(num_bytes: usize) -> usize {
    3 + 2 * num_bytes
}

/// # Returns
///
/// The error to report for a statement that returned no result: `failure`, the error that ended the
/// stream, if any; otherwise a [`sqlx::Error::Protocol`].
fn missing_result(failure: Option<sqlx::Error>) -> sqlx::Error {
    failure.unwrap_or_else(|| {
        sqlx::Error::Protocol(
            "the database returned fewer results than the command has statements".to_owned(),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use spider_core::job::JobState;
    use spider_core::types::id::JobId;
    use spider_core::types::id::SubmissionToken;
    use strum::IntoEnumIterator;

    use super::BATCH_BUDGET;
    use super::Batch;
    use super::BatchError;
    use super::BatchPlanItem;
    use super::BatchResults;
    use super::STATEMENT_SEPARATOR;
    use super::Statement;
    use super::StatementKind;
    use super::StatementLength;
    use super::StatementResult;
    use super::StatementText;
    use super::StreamOutcome;
    use super::batch_budget;
    use super::hex_literal_len;
    use super::plan_batches;
    use super::render;

    /// The name that marks the statement failure of a test outcome.
    const FAILURE: &str = "statement failure";

    /// The error of a test reader.
    #[derive(Debug)]
    enum ReadError {
        Check,
        Batch(BatchError),
    }

    impl ReadError {
        /// # Returns
        ///
        /// Whether the error is the statement failure that [`failure`] builds.
        fn is_failure(&self) -> bool {
            let Self::Batch(BatchError::Sql(sqlx::Error::ColumnNotFound(name))) = self else {
                return false;
            };
            name == FAILURE
        }

        /// # Returns
        ///
        /// Whether the error is a [`sqlx::Error::Protocol`].
        const fn is_protocol(&self) -> bool {
            matches!(self, Self::Batch(BatchError::Sql(sqlx::Error::Protocol(_))))
        }
    }

    impl From<BatchError> for ReadError {
        fn from(error: BatchError) -> Self {
            Self::Batch(error)
        }
    }

    impl From<sqlx::Error> for ReadError {
        fn from(error: sqlx::Error) -> Self {
            Self::Batch(BatchError::Sql(error))
        }
    }

    #[test]
    fn literals_render_as_decimal_enum_and_hex_literals() {
        let token = SubmissionToken::from_bytes([
            0x00, 0x01, 0x27, 0x5c, 0x7f, 0x80, 0xab, 0xff, 0x10, 0x22, 0x3b, 0x2d, 0x0a, 0x0d,
            0x1a, 0x99,
        ]);

        let statement = Statement::test("SELECT ")
            .decimal(u64::MAX)
            .sql(", ")
            .decimal(0)
            .sql(", ")
            .id(JobId::from(42))
            .sql(", ")
            .hex(&[])
            .sql(", ")
            .hex(token.as_bytes());

        assert_eq!(
            statement.as_str(),
            "SELECT 18446744073709551615, 0, 42, X'', X'0001275C7F80ABFF10223B2D0A0D1A99'"
        );
        assert_eq!(statement.len(), statement.as_str().len());
        for state in JobState::iter() {
            assert_eq!(
                Statement::test("").job_state(state).as_str(),
                format!("'{state}'")
            );
        }
    }

    #[test]
    fn a_batchs_debug_output_shows_its_statements_kinds_and_lengths_but_not_their_text() {
        let payload: Vec<u8> = (0..=u8::MAX).collect();
        let statement = Statement::new(StatementKind::InsertJob, "INSERT INTO t VALUES (")
            .hex(&payload)
            .sql(")");
        let batch = Batch::new(vec![
            statement.clone(),
            Statement::new(StatementKind::Commit, "COMMIT"),
        ]);

        let debug = format!("{batch:?}");

        assert_eq!(
            debug,
            format!(
                "Batch {{ statements: [Statement {{ kind: InsertJob, len: {}, .. }}, Statement {{ \
                 kind: Commit, len: 6, .. }}], len: {} }}",
                statement.len(),
                statement.len() + 2 + 6
            )
        );
        assert!(!debug.contains("X'"));
        assert!(!format!("{statement:?}").contains("INSERT"));
    }

    #[test]
    fn a_rendered_batch_holds_only_its_templates_and_literals() {
        let seed = rand::random::<u64>();
        println!("seed = {seed}");
        let mut rng = StdRng::seed_from_u64(seed);
        let states: Vec<JobState> = JobState::iter().collect();

        for _ in 0..200 {
            let num_statements = rng.random_range(1..5);
            let mut statements = Vec::new();
            let mut literals = Vec::new();
            for _ in 0..num_statements {
                let decimal = rng.random::<u64>();
                let bytes: Vec<u8> = (0..rng.random_range(0..40)).map(|_| rng.random()).collect();
                let state = states[rng.random_range(0..states.len())];
                statements.push(
                    Statement::test("UPDATE t SET a = ")
                        .decimal(decimal)
                        .sql(", b = ")
                        .hex(&bytes)
                        .sql(" WHERE c = ")
                        .job_state(state),
                );
                literals.push((decimal, bytes, state));
            }

            let text = render(&statements);

            let mut rest = text.as_str();
            for (index, (decimal, bytes, state)) in literals.iter().enumerate() {
                if index > 0 {
                    rest = rest
                        .strip_prefix(STATEMENT_SEPARATOR)
                        .expect("statements should be separated");
                }
                rest = rest
                    .strip_prefix("UPDATE t SET a = ")
                    .expect("the first template should come first");
                let digits_len = rest
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(rest.len());
                assert_eq!(rest[..digits_len].parse::<u64>().ok(), Some(*decimal));
                rest = rest[digits_len..]
                    .strip_prefix(", b = X'")
                    .expect("the hex literal should follow the second template");
                let hex_len = rest.find('\'').expect("the hex literal should be closed");
                let hex = &rest[..hex_len];
                assert!(
                    hex.chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_lowercase())
                );
                let decoded: Vec<u8> = (0..hex.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digits"))
                    .collect();
                assert_eq!(&decoded, bytes);
                rest = rest[hex_len + 1..]
                    .strip_prefix(" WHERE c = ")
                    .expect("the third template should follow the hex literal");
                rest = rest
                    .strip_prefix(state.as_quoted_str())
                    .expect("the state literal should follow the third template");
            }
            assert_eq!(rest, "");
            assert_eq!(Batch::new(statements).len(), text.len());
        }
    }

    #[test]
    fn a_statements_length_is_computed_as_the_length_of_its_rendered_text() {
        let seed = rand::random::<u64>();
        println!("seed = {seed}");
        let mut rng = StdRng::seed_from_u64(seed);
        let states: Vec<JobState> = JobState::iter().collect();
        let mut decimals: Vec<u64> = (0..20).map(|exponent| 10_u64.pow(exponent)).collect();
        decimals.extend(
            decimals
                .clone()
                .iter()
                .filter_map(|value| value.checked_sub(1)),
        );
        decimals.push(u64::MAX);

        for &decimal in &decimals {
            let text = Statement::test("").decimal(decimal);
            let length = StatementLength::new(StatementKind::Test, "").decimal(decimal);
            assert_eq!(length.get(), text.len(), "{decimal}");
        }
        for _ in 0..1000 {
            let mut text = Statement::test("SELECT ");
            let mut length = StatementLength::new(StatementKind::Test, "SELECT ");
            for _ in 0..rng.random_range(0..10) {
                match rng.random_range(0..4) {
                    0 => {
                        text = text.sql(", ");
                        length = length.sql(", ");
                    }
                    1 => {
                        let decimal = if rng.random_bool(0.5) {
                            decimals[rng.random_range(0..decimals.len())]
                        } else {
                            rng.random()
                        };
                        text = text.decimal(decimal);
                        length = length.decimal(decimal);
                    }
                    2 => {
                        let state = states[rng.random_range(0..states.len())];
                        text = text.job_state(state);
                        length = length.job_state(state);
                    }
                    _ => {
                        let bytes: Vec<u8> = (0..rng.random_range(0..300))
                            .map(|_| rng.random())
                            .collect();
                        text = text.hex(&bytes);
                        length = length.hex(&bytes);
                    }
                }
            }
            assert_eq!(length.get(), text.len(), "seed = {seed}");
        }
    }

    #[test]
    fn pieces_render_as_one_hex_literal_of_their_joined_bytes_and_know_its_length() {
        let seed = rand::random::<u64>();
        println!("seed = {seed}");
        let mut rng = StdRng::seed_from_u64(seed);

        for _ in 0..1000 {
            let pieces: Vec<Vec<u8>> = (0..rng.random_range(0..5))
                .map(|_| {
                    (0..rng.random_range(0..100))
                        .map(|_| rng.random())
                        .collect()
                })
                .collect();
            let piece_slices: Vec<&[u8]> = pieces.iter().map(Vec::as_slice).collect();
            let joined = pieces.concat();

            let text = Statement::test("SELECT ").hex_concat(&piece_slices);
            let length =
                StatementLength::new(StatementKind::Test, "SELECT ").hex_concat(&piece_slices);

            assert_eq!(
                text.as_str(),
                Statement::test("SELECT ").hex(&joined).as_str(),
                "seed = {seed}"
            );
            assert_eq!(text.as_str().matches("X'").count(), 1, "seed = {seed}");
            assert_eq!(length.get(), text.len(), "seed = {seed}");
            assert_eq!(
                length.get(),
                "SELECT ".len() + hex_literal_len(joined.len()),
                "seed = {seed}"
            );
        }
    }

    #[test]
    fn the_budget_is_capped_at_the_statement_payload_limit() {
        assert_eq!(batch_budget(u64::MAX), BATCH_BUDGET);
        assert_eq!(batch_budget(4 * 1024 * 1024), BATCH_BUDGET);
        assert_eq!(batch_budget(1000), 1000);
    }

    #[test]
    fn a_run_of_full_in_lists_is_split_into_batches_of_six_in_order() {
        const STATEMENT_LEN: usize = 10_854;

        let plan = plan_batches(&[STATEMENT_LEN; 60], BATCH_BUDGET);

        let expected: Vec<BatchPlanItem> = (0..10)
            .map(|i| BatchPlanItem::Batch(6 * i..6 * (i + 1)))
            .collect();
        assert_eq!(plan, expected);
    }

    #[test]
    fn a_statement_over_the_budget_is_planned_alone_in_its_place() {
        let plan = plan_batches(&[10, 10, 101, 10, 50, 50, 101], 100);

        assert_eq!(
            plan,
            [
                BatchPlanItem::Batch(0..2),
                BatchPlanItem::Alone(2),
                BatchPlanItem::Batch(3..5),
                BatchPlanItem::Batch(5..6),
                BatchPlanItem::Alone(6),
            ]
        );
        assert_eq!(plan_batches(&[], 100), []);
    }

    #[test]
    fn a_batch_plan_keeps_the_order_fits_the_budget_and_fills_each_batch() {
        let seed = rand::random::<u64>();
        println!("seed = {seed}");
        let mut rng = StdRng::seed_from_u64(seed);

        for _ in 0..1000 {
            let budget = rng.random_range(1..200);
            let lengths: Vec<usize> = (0..rng.random_range(0..30))
                .map(|_| rng.random_range(1..250))
                .collect();

            let plan = plan_batches(&lengths, budget);

            let mut next_index = 0;
            for (item_index, item) in plan.iter().enumerate() {
                let range: Range<usize> = match item {
                    BatchPlanItem::Batch(range) => {
                        assert!(!range.is_empty());
                        let batch_len = lengths[range.clone()].iter().sum::<usize>()
                            + (range.len() - 1) * STATEMENT_SEPARATOR.len();
                        assert!(batch_len <= budget, "{lengths:?}, {budget}: {plan:?}");
                        if let Some(BatchPlanItem::Batch(_)) = plan.get(item_index + 1) {
                            assert!(
                                batch_len + STATEMENT_SEPARATOR.len() + lengths[range.end] > budget,
                                "{lengths:?}, {budget}: {plan:?}"
                            );
                        }
                        range.clone()
                    }
                    BatchPlanItem::Alone(index) => {
                        assert!(lengths[*index] > budget);
                        *index..*index + 1
                    }
                };
                assert_eq!(range.start, next_index);
                next_index = range.end;
            }
            assert_eq!(next_index, lengths.len());
        }
    }

    #[test]
    fn the_reader_sees_the_batch_results_in_order_between_the_guards_statements()
    -> anyhow::Result<()> {
        let outcome = outcome(&[1, 2, 3, 4], false);

        let rows_affected = outcome
            .read(
                1,
                2,
                1,
                |results: &mut BatchResults| -> Result<_, ReadError> {
                    Ok([
                        results.next()?.rows_affected(),
                        results.next()?.rows_affected(),
                    ])
                },
            )
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;

        assert_eq!(rows_affected, [2, 3]);
        Ok(())
    }

    #[test]
    fn a_check_of_an_earlier_statement_wins_over_a_later_statements_error() {
        let result = outcome(&[1, 2], true).read(1, 3, 1, |results: &mut BatchResults| {
            if results.next()?.rows_affected() == 2 {
                return Err(ReadError::Check);
            }
            results.next()?;
            Ok(())
        });
        assert!(matches!(result, Err(ReadError::Check)));

        let result = outcome(&[1, 2], true).read(1, 3, 1, |results: &mut BatchResults| {
            results.next()?;
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(result.is_err_and(|e| e.is_failure()));
    }

    #[test]
    fn an_error_of_the_guards_statements_is_reported_around_the_reader() {
        let mut was_read = false;
        let result = outcome(&[], true).read(1, 1, 1, |_: &mut BatchResults| {
            was_read = true;
            Ok::<(), ReadError>(())
        });
        assert!(result.is_err_and(|e| e.is_failure()));
        assert!(!was_read);

        let result = outcome(&[1, 2], true).read(0, 2, 1, |results: &mut BatchResults| {
            results.next()?;
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(result.is_err_and(|e| e.is_failure()));

        let result = outcome(&[1, 2], true).read(0, 2, 1, |results: &mut BatchResults| {
            results.next()?;
            Err::<(), ReadError>(ReadError::Check)
        });
        assert!(matches!(result, Err(ReadError::Check)));
    }

    #[test]
    fn a_result_shape_that_does_not_match_the_command_is_a_protocol_error() {
        let missing = outcome(&[1], false).read(0, 2, 0, |results: &mut BatchResults| {
            results.next()?;
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(missing.is_err_and(|e| e.is_protocol()));

        let missing_trailing = outcome(&[1], false).read(0, 1, 1, |results: &mut BatchResults| {
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(missing_trailing.is_err_and(|e| e.is_protocol()));

        let extra = outcome(&[1, 2, 3], false).read(0, 1, 1, |results: &mut BatchResults| {
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(extra.is_err_and(|e| e.is_protocol()));

        let unread = outcome(&[1, 2], false).read(0, 2, 0, |results: &mut BatchResults| {
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(unread.is_err_and(|e| e.is_protocol()));

        let unread_failure = outcome(&[1], true).read(0, 2, 0, |results: &mut BatchResults| {
            results.next()?;
            Ok::<(), ReadError>(())
        });
        assert!(unread_failure.is_err_and(|e| e.is_failure()));
    }

    /// # Returns
    ///
    /// The outcome of a stream that delivered one result per element of `rows_affected`, with that
    /// count of affected rows, and then ended with [`FAILURE`] if `has_failure` is set.
    fn outcome(rows_affected: &[u64], has_failure: bool) -> StreamOutcome {
        StreamOutcome::new(
            rows_affected
                .iter()
                .map(|&rows_affected| StatementResult::new(Vec::new(), rows_affected))
                .collect(),
            has_failure.then(|| sqlx::Error::ColumnNotFound(FAILURE.to_owned())),
        )
    }
}
