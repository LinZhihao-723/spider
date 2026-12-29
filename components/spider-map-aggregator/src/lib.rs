// `try_update` needs a newer compiler than some of our machines have.
#![allow(deprecated)]

pub mod alloc;
pub mod block;
pub mod cache;
pub mod channel;
pub mod config;
pub mod db;
pub mod deleter;
pub mod job;
pub mod map;
pub mod metrics;
pub mod pool;
pub mod proxy;
pub mod quota;
pub mod region;
pub mod result;
pub mod scheduler;
pub mod service;
pub mod store;
pub mod testkit;
pub mod writer;
