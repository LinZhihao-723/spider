//! Execution manager — the per-node service that drives Spider task execution against a
//! `spider-task-executor` subprocess.

mod ahead;
pub mod client;
mod config;
pub mod executor_log_collection;
mod ledger;
pub mod liveness;
pub mod process_pool;
pub mod runtime;

pub use config::*;
