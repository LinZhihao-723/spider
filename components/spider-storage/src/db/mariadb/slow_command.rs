//! Spider's own warning about a slow database command, which describes the command by constant
//! labels and sizes only, so that no SQL text and no value reaches a log.

use std::future::Future;
use std::time::Duration;
use std::time::Instant;

use crate::db::mariadb::batch::StatementKind;

/// How long a database command may take before it is logged as slow.
pub(super) const SLOW_COMMAND_THRESHOLD: Duration = Duration::from_secs(1);

/// A database command in flight, which logs a warning when it is dropped if the command took at
/// least [`SLOW_COMMAND_THRESHOLD`], whether it succeeded, failed or was cancelled.
pub(super) struct CommandWatch {
    command: &'static str,
    statement_kinds: Vec<StatementKind>,
    sql_bytes: Option<usize>,
    rows_affected: Option<u64>,
    start: Instant,
}

impl CommandWatch {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A watch of the command labelled `command`, which runs statements of `statement_kinds`, in
    /// order, as `sql_bytes` bytes of SQL text if it is a text query, starting now.
    pub(super) fn start(
        command: &'static str,
        statement_kinds: Vec<StatementKind>,
        sql_bytes: Option<usize>,
    ) -> Self {
        Self {
            command,
            statement_kinds,
            sql_bytes,
            rows_affected: None,
            start: Instant::now(),
        }
    }

    /// Records that the command's statements affected `rows_affected` rows in all.
    pub(super) const fn record_rows_affected(&mut self, rows_affected: u64) {
        self.rows_affected = Some(rows_affected);
    }

    /// Logs a warning if `elapsed`, the time the command took, is at least
    /// [`SLOW_COMMAND_THRESHOLD`].
    fn warn_if_slow(&self, elapsed: Duration) {
        if elapsed < SLOW_COMMAND_THRESHOLD {
            return;
        }
        let statement_kinds: Vec<&'static str> = self
            .statement_kinds
            .iter()
            .map(|kind| kind.label())
            .collect();
        tracing::warn!(
            command = self.command,
            statement_kinds = % statement_kinds.join(","),
            num_statements = self.statement_kinds.len(),
            sql_bytes = self.sql_bytes,
            rows_affected = self.rows_affected,
            elapsed_ms = elapsed.as_secs_f64() * 1000.0,
            "A database command was slow."
        );
    }
}

impl Drop for CommandWatch {
    fn drop(&mut self) {
        self.warn_if_slow(self.start.elapsed());
    }
}

/// Awaits `command_future`, the command labelled `command` that runs one statement of `kind`
/// outside a transaction guard, as a prepared statement, or as `sql_bytes` bytes of SQL text if it
/// is a text query, and logs a warning if it is slow (see [`CommandWatch`]).
///
/// # Type Parameters
///
/// * `OutputType` - The command's output on success.
/// * `ErrorType` - The command's error.
/// * `CommandFutureType` - The type of `command_future`.
///
/// # Returns
///
/// The command's output on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * `command_future`'s errors.
pub(super) async fn watch_command<
    OutputType,
    ErrorType,
    CommandFutureType: Future<Output = Result<OutputType, ErrorType>>,
>(
    command: &'static str,
    kind: StatementKind,
    sql_bytes: Option<usize>,
    command_future: CommandFutureType,
    rows_affected: fn(&OutputType) -> Option<u64>,
) -> Result<OutputType, ErrorType> {
    let mut watch = CommandWatch::start(command, vec![kind], sql_bytes);
    let output = command_future.await?;
    if let Some(rows_affected) = rows_affected(&output) {
        watch.record_rows_affected(rows_affected);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::CommandWatch;
    use super::SLOW_COMMAND_THRESHOLD;
    use crate::db::MariaDbStorageConnector;
    use crate::db::mariadb::batch::Batch;
    use crate::db::mariadb::batch::BatchError;
    use crate::db::mariadb::batch::Statement;
    use crate::db::mariadb::batch::StatementKind;
    use crate::db::mariadb::manual_transaction::ManualTransaction;
    use crate::log_capture_test_infra::CapturedLogs;
    use crate::mariadb_test_infra::IsolatedTestDb;

    #[tokio::test]
    #[ignore = "requires MariaDB"]
    async fn a_slow_guarded_command_is_logged_once_by_its_kinds_and_not_by_its_text()
    -> anyhow::Result<()> {
        const SLEEP: &str = "SELECT SLEEP(1.2)";

        let isolated_test_db = IsolatedTestDb::create().await;
        let connector = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
        let logs = CapturedLogs::default();
        {
            let _guard = logs.capture();
            let fast = Batch::new(vec![Statement::test("DO 0")]);
            let (mut transaction, ()) =
                ManualTransaction::begin(&connector.pool, &fast, |results| {
                    results.next()?;
                    Ok::<(), BatchError>(())
                })
                .await?;
            transaction
                .execute_prepared(StatementKind::Test, sqlx::query("DO 0"))
                .await?;
            let slow = Batch::new(vec![Statement::test("DO 0"), Statement::test(SLEEP)]);
            transaction
                .commit(Some(&slow), |results| {
                    results.next()?;
                    results.next()?;
                    Ok::<(), BatchError>(())
                })
                .await?;
        }

        let events = logs.events();
        let texts: Vec<String> = events
            .iter()
            .map(crate::log_capture_test_infra::CapturedEvent::text)
            .collect();
        assert!(
            texts
                .iter()
                .all(|text| !text.contains("SLEEP") && !text.contains("DO 0")),
            "{texts:?}"
        );
        let slow_events: Vec<_> = events
            .iter()
            .filter(|event| event.field("message") == Some("A database command was slow."))
            .collect();
        assert_eq!(slow_events.len(), 1, "{texts:?}");
        let event = slow_events[0];
        assert_eq!(event.level, tracing::Level::WARN);
        assert_eq!(event.field("command"), Some("transaction.commit"));
        assert_eq!(event.field("statement_kinds"), Some("test,test,commit"));
        assert_eq!(event.field("num_statements"), Some("3"));
        let sql_bytes = format!("DO 0; {SLEEP}; COMMIT").len().to_string();
        assert_eq!(event.field("sql_bytes"), Some(sql_bytes.as_str()));
        assert_eq!(event.field("rows_affected"), Some("0"));
        drop(connector);
        isolated_test_db.drop_database().await;
        Ok(())
    }

    #[test]
    fn a_slow_command_is_logged_once_with_its_labels_and_sizes_only() {
        let logs = CapturedLogs::default();
        {
            let _guard = logs.capture();
            let mut watch = CommandWatch::start(
                "transaction.commit",
                vec![StatementKind::InsertJob, StatementKind::Commit],
                Some(1234),
            );
            watch.record_rows_affected(1);
            watch.warn_if_slow(SLOW_COMMAND_THRESHOLD);
        }

        let events = logs.events();
        assert_eq!(events.len(), 1, "{events:?}");
        let event = &events[0];
        assert_eq!(event.level, tracing::Level::WARN);
        assert_eq!(event.field("message"), Some("A database command was slow."));
        assert_eq!(event.field("command"), Some("transaction.commit"));
        assert_eq!(event.field("statement_kinds"), Some("insert_job,commit"));
        assert_eq!(event.field("num_statements"), Some("2"));
        assert_eq!(event.field("sql_bytes"), Some("1234"));
        assert_eq!(event.field("rows_affected"), Some("1"));
        assert_eq!(event.field("elapsed_ms"), Some("1000.0"));
    }

    #[test]
    fn a_command_below_the_threshold_is_not_logged_and_a_prepared_one_has_no_text_size() {
        let logs = CapturedLogs::default();
        {
            let _guard = logs.capture();
            let watch =
                CommandWatch::start("register_job.insert", vec![StatementKind::InsertJob], None);
            watch.warn_if_slow(
                SLOW_COMMAND_THRESHOLD
                    .checked_sub(Duration::from_millis(1))
                    .expect("the slow command threshold should exceed 1 ms"),
            );
            watch.warn_if_slow(SLOW_COMMAND_THRESHOLD + Duration::from_millis(1));
        }

        let events = logs.events();
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0].field("command"), Some("register_job.insert"));
        assert_eq!(events[0].field("sql_bytes"), None);
        assert_eq!(events[0].field("rows_affected"), None);
    }
}
