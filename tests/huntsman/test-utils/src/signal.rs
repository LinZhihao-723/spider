//! File-based signals between a test and the `signal_and_wait` tasks it runs in executor processes.

use std::path::PathBuf;
use std::time::Duration;

use spider_core::types::id::JobId;
use spider_core::types::io::TaskInput;

/// A temporary directory whose files are the signals. Removed on drop.
pub struct SignalDir {
    path: PathBuf,
}

impl SignalDir {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created directory in which no signal is raised.
    ///
    /// # Panics
    ///
    /// Panics if the directory cannot be created.
    #[must_use]
    pub fn new() -> Self {
        let path = std::env::temp_dir().join(format!("spider-signals-{}", JobId::random()));
        std::fs::create_dir(&path).expect("signal directory should be created");
        Self { path }
    }

    /// Raises `signal`, releasing the tasks that wait for it.
    ///
    /// # Panics
    ///
    /// Panics if the signal's file cannot be written.
    pub fn raise(&self, signal: &str) {
        std::fs::write(self.path.join(signal), []).expect("signal file should be written");
    }

    /// Waits until `signal` is raised, bounded by `timeout`.
    ///
    /// # Returns
    ///
    /// Whether the signal was raised before `timeout` elapsed.
    pub async fn wait_for(&self, signal: &str, timeout: Duration) -> bool {
        let path = self.path.join(signal);
        tokio::time::timeout(timeout, async {
            while !path.exists() {
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .is_ok()
    }

    /// # Returns
    ///
    /// The inputs of a `signal_and_wait` task that raises `signal` and then waits for `awaited`.
    ///
    /// # Panics
    ///
    /// Panics if msgpack encoding fails.
    #[must_use]
    pub fn task_inputs(&self, signal: &str, awaited: &[&str]) -> Vec<TaskInput> {
        let awaited: Vec<_> = awaited.iter().map(|name| self.path.join(name)).collect();
        vec![
            TaskInput::ValuePayload(
                rmp_serde::to_vec(&self.path.join(signal)).expect("msgpack encode signal"),
            ),
            TaskInput::ValuePayload(
                rmp_serde::to_vec(&awaited).expect("msgpack encode awaited signals"),
            ),
        ]
    }
}

impl Default for SignalDir {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SignalDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Interval at which [`SignalDir::wait_for`] checks for the signal.
const POLL_INTERVAL: Duration = Duration::from_millis(5);
