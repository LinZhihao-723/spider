pub mod aggregator;
pub mod cache;
mod config;
pub mod db;
pub mod grpc;
pub mod inbound_queue;
pub mod job_submission;
pub mod limits;
mod partial_mutation;
pub mod state;
pub mod task_instance_pool;
pub mod test_hooks;

#[cfg(test)]
#[path = "../tests/db_proxy.rs"]
pub mod db_proxy_test_infra;
#[cfg(test)]
#[path = "../tests/log_capture.rs"]
pub mod log_capture_test_infra;
#[cfg(test)]
#[path = "../tests/mariadb_infra.rs"]
pub mod mariadb_test_infra;

pub use config::CredentialsError;
pub use config::DEFAULT_MAX_PENDING_RESET_STREAMS;
pub use config::DatabaseConfig;
pub use config::DatabaseCredentials;
pub use config::DatabasePoolConfig;
pub use config::PayloadTransport;
pub use config::ServerConfig;

#[cfg(test)]
use crate as storage;
