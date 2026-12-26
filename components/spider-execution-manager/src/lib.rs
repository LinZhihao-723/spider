//! Execution manager — the per-node service that drives Spider task execution against a pool of
//! `spider-task-executor` subprocesses.

pub mod client;
mod config;
pub mod executor_log_collection;
pub mod liveness;
pub mod process_pool;
pub mod runtime;

pub use config::*;
