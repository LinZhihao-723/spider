//! Crash tests of the maps of tasks against the real storage service, which runs as a process of
//! its own and is ended by `SIGKILL`.
//!
//! They need `SPIDER_CRASH_DB_PORT`, a MariaDB server on which they may do anything as `root`, and
//! `SPIDER_CRASH_KILL_DB`, the name of a container with another one, which is killed, and
//! `SPIDER_CRASH_KILL_DB_PORT`. Without them, they do nothing. `SEED` and `SEEDS` choose other
//! random runs, and `POLICY` the policy of the scheduler: `adaptive_round_robin` (the default) or
//! `round_robin`. With `SPIDER_TEST_EARLY_PUBLICATION`, jobs are submitted and started in one call,
//! and their tasks are published before the jobs are stored.

mod cluster;
mod continuation;
mod database;
mod driver;
mod large;
mod mistakes;
mod old_service;
mod outcomes;
mod plan;
mod provisional;
mod reads;
mod service;
mod storage_kills;
mod world;

/// # Returns
///
/// The number in the environment variable `name`, or `default`.
pub fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

/// # Returns
///
/// Whether the tests publish jobs before they are stored, unless a test says so itself.
pub fn is_early() -> bool {
    std::env::var_os("SPIDER_TEST_EARLY_PUBLICATION").is_some()
}

/// # Returns
///
/// The port of the database, or `None` if the tests should do nothing.
pub fn db_port() -> Option<u16> {
    let Ok(port) = std::env::var("SPIDER_CRASH_DB_PORT") else {
        println!("skipped: SPIDER_CRASH_DB_PORT isn't set");
        return None;
    };
    Some(port.parse().expect("a port"))
}
