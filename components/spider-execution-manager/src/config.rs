//! Execution manager configuration.

use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use serde::Deserialize;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_proto_rust::storage::MAX_TASK_HOLD;
use spider_utils::config::EndpointConfig;

use crate::runtime::RuntimeConfig;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    /// The endpoint of the storage gRPC server.
    pub storage: EndpointConfig,

    /// The endpoint of the scheduler gRPC server.
    pub scheduler: EndpointConfig,

    /// Liveness configuration.
    pub liveness: LivenessConfig,

    /// Task executor configuration.
    pub task_executor: TaskExecutorConfig,

    /// The number of connections each gRPC client pool eagerly establishes. The pools for tasks
    /// have at least one connection per executor. See [`Self::task_connection_pool_size`].
    ///
    /// Must be greater than zero.
    pub connection_pool_size: NonZeroUsize,

    /// How long, in milliseconds, the scheduler is asked to block each polling request before
    /// returning an empty response on task dispatching.
    pub scheduler_poll_wait_ms: u64,

    #[serde(default = "default_next_task_max_wait_ms")]
    pub next_task_max_wait_ms: u64,

    /// Whether this execution manager takes only control tasks. Such tasks are short, so it can
    /// run beside execution managers that use all cores.
    #[serde(default)]
    pub is_control_only: bool,
}

impl Config {
    /// # Returns
    ///
    /// The number of connections to the scheduler, and of those to storage that requests and
    /// reports of tasks go through.
    #[must_use]
    pub fn task_connection_pool_size(&self) -> NonZeroUsize {
        self.connection_pool_size
            .max(self.task_executor.num_executors)
    }

    /// Builds the [`RuntimeConfig`] consumed by the runtime from this configuration.
    ///
    /// External resource group credentials are read from the environment when the corresponding
    /// environment variables are set. See [`ExternalResourceGroupCredentials::from_env`] for
    /// details.
    ///
    /// # Returns
    ///
    /// The derived [`RuntimeConfig`].
    #[must_use]
    pub fn runtime_config(&self) -> RuntimeConfig {
        RuntimeConfig {
            resource_group_credentials: ExternalResourceGroupCredentials::from_env()
                .inspect_err(|error| {
                    tracing::warn!(
                        error = % error,
                        "Failed to load external credentials from environment variables; Continue \
                         without a pinned resource group for this execution manager instance."
                    );
                })
                .ok(),
            heartbeat_interval: Duration::from_secs(
                self.liveness.storage_heartbeat_interval_sec.get(),
            ),
            scheduler_heartbeat_interval: Duration::from_secs(
                self.liveness.scheduler_heartbeat_interval_sec.get(),
            ),
            scheduler_poll_wait_ms: self.scheduler_poll_wait_ms,
            num_executors: self.task_executor.num_executors,
            next_task_max_wait: if self.is_control_only {
                Duration::ZERO
            } else {
                Duration::from_millis(self.next_task_max_wait_ms).min(MAX_TASK_HOLD)
            },
            executor_binary_path: self.task_executor.bin_path.clone(),
            package_dir: self.task_executor.package_dir.clone(),
            max_log_line_bytes: self.task_executor.max_log_line_bytes,
            inherited_env: self.task_executor.inherited_env.clone(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct LivenessConfig {
    /// The interval, in seconds, between liveness heartbeats sent to the storage.
    ///
    /// Must be greater than zero.
    pub storage_heartbeat_interval_sec: NonZeroU64,

    /// The interval, in seconds, between scheduler heartbeats sent to the scheduler.
    ///
    /// Must be greater than zero.
    pub scheduler_heartbeat_interval_sec: NonZeroU64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TaskExecutorConfig {
    /// Absolute path the `spider-task-executor` binary the process pool spawns.
    pub bin_path: PathBuf,

    /// Directory of TDL packages exposed to executors via `SPIDER_TDL_PACKAGE_DIR`.
    pub package_dir: PathBuf,

    /// Maximum length, in bytes, of a single log line captured from an executor's stderr and
    /// forwarded to the execution manager's stdout. A longer line is dropped.
    ///
    /// Must be greater than zero.
    #[serde(default = "default_max_log_line_bytes")]
    pub max_log_line_bytes: NonZeroUsize,

    /// The number of `spider-task-executor` processes the process pool keeps running, which is the
    /// number of tasks the execution manager runs concurrently.
    ///
    /// Must be greater than zero.
    #[serde(default = "default_num_executors")]
    pub num_executors: NonZeroUsize,

    /// Names of environment variables forwarded from the execution manager's process into each
    /// spawned `spider-task-executor`. Their values are read from this process's environment at
    /// spawn time.
    #[serde(default)]
    pub inherited_env: Vec<String>,
}

/// Default value of [`Config::next_task_max_wait_ms`].
const DEFAULT_NEXT_TASK_MAX_WAIT_MS: u64 = 50;

/// # Returns
///
/// The default value of [`Config::next_task_max_wait_ms`].
const fn default_next_task_max_wait_ms() -> u64 {
    DEFAULT_NEXT_TASK_MAX_WAIT_MS
}

/// Default value of [`TaskExecutorConfig::max_log_line_bytes`].
const DEFAULT_MAX_LOG_LINE_BYTES: usize = 64 * 1024;

/// # Returns
///
/// The default value of [`TaskExecutorConfig::max_log_line_bytes`].
///
/// # Panics
///
/// Panics if [`DEFAULT_MAX_LOG_LINE_BYTES`] is zero.
const fn default_max_log_line_bytes() -> NonZeroUsize {
    NonZeroUsize::new(DEFAULT_MAX_LOG_LINE_BYTES).expect("default max log line bytes is non-zero")
}

/// # Returns
///
/// The default value of [`TaskExecutorConfig::num_executors`].
const fn default_num_executors() -> NonZeroUsize {
    NonZeroUsize::MIN
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn config(connection_pool_size: usize, task_executor: serde_json::Value) -> Config {
        serde_json::from_value(json!({
            "storage": {"host": "127.0.0.1", "port": 1},
            "scheduler": {"host": "127.0.0.1", "port": 2},
            "liveness": {
                "storage_heartbeat_interval_sec": 1,
                "scheduler_heartbeat_interval_sec": 1,
            },
            "task_executor": task_executor,
            "connection_pool_size": connection_pool_size,
            "scheduler_poll_wait_ms": 1000,
        }))
        .expect("the configuration should be valid")
    }

    #[test]
    fn every_executor_has_a_connection_for_its_tasks() {
        let one_executor = json!({"bin_path": "/bin", "package_dir": "/lib"});
        let four_executors = json!({"bin_path": "/bin", "package_dir": "/lib", "num_executors": 4});
        for (connection_pool_size, task_executor, num_executors, expected) in [
            (1, &one_executor, 1, 1),
            (8, &one_executor, 1, 8),
            (1, &four_executors, 4, 4),
            (8, &four_executors, 4, 8),
        ] {
            let config = config(connection_pool_size, task_executor.clone());
            assert_eq!(config.runtime_config().num_executors.get(), num_executors);
            assert_eq!(config.task_connection_pool_size().get(), expected);
        }
    }

    #[test]
    fn a_control_only_manager_runs_all_its_executors_and_fetches_nothing_ahead() {
        let task_executor = json!({"bin_path": "/bin", "package_dir": "/lib", "num_executors": 2});
        for is_control_only in [false, true] {
            let config = Config {
                is_control_only,
                ..config(1, task_executor.clone())
            };
            let runtime_config = config.runtime_config();
            assert_eq!(runtime_config.num_executors.get(), 2);
            assert_eq!(runtime_config.next_task_max_wait.is_zero(), is_control_only);
        }
    }
}
