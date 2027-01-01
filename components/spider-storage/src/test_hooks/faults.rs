//! Faults of a whole storage process, for tests that run it as a process of its own.
//!
//! They are read from environment variables, as lists separated by `;`:
//!
//! * `SPIDER_TEST_FAULTS`: `kill=<step>#<n>` and `stop=<step>#<n>` send the process a `SIGKILL` or
//!   a `SIGSTOP` at the n-th hit of a step. The step `any` counts the hits of all steps.
//! * `SPIDER_TEST_DELAYS`: `<step>=<milliseconds>` for hook points and steps of the map aggregator.
//! * `SPIDER_TEST_MAP_AGGREGATOR`: `<setting>=<value>` for settings of the map aggregator, and
//!   `broken=<mistake>`.

use std::sync::LazyLock;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use spider_map_aggregator::config::Broken;
use spider_map_aggregator::config::Config;

unsafe extern "C" {
    fn getpid() -> i32;
    fn kill(pid: i32, signal: i32) -> i32;
}

const SIGKILL: i32 = 9;
const SIGSTOP: i32 = 19;

struct Fault {
    signal: i32,
    step: String,
    num_hits_left: AtomicI64,
}

static FAULTS: LazyLock<Vec<Fault>> = LazyLock::new(|| {
    entries("SPIDER_TEST_FAULTS")
        .into_iter()
        .map(|(kind, at)| {
            let (step, num_hits) = at.rsplit_once('#').expect("a fault should have a count");
            Fault {
                signal: match kind.as_str() {
                    "kill" => SIGKILL,
                    "stop" => SIGSTOP,
                    _ => panic!("unknown fault {kind}"),
                },
                step: step.to_owned(),
                num_hits_left: AtomicI64::new(num_hits.parse().expect("the count of a fault")),
            }
        })
        .collect()
});

static DELAYS: LazyLock<Vec<(String, Duration)>> = LazyLock::new(|| {
    entries("SPIDER_TEST_DELAYS")
        .into_iter()
        .map(|(step, delay)| {
            (step, Duration::from_millis(delay.parse().expect("a delay in milliseconds")))
        })
        .collect()
});

/// Counts a hit of `name`, and ends or stops the process if a fault is due.
pub fn step(name: &str) {
    for fault in &*FAULTS {
        if (fault.step == name || fault.step == "any")
            && fault.num_hits_left.fetch_sub(1, Ordering::SeqCst) == 1
        {
            eprintln!("fault: signal {} at {name}", fault.signal);
            // SAFETY: neither call touches memory of this process.
            unsafe { kill(getpid(), fault.signal) };
        }
    }
}

/// # Returns
///
/// How long the hook point or the step of the map aggregator `name` is delayed.
pub(super) fn delay(name: &str) -> Option<Duration> {
    DELAYS.iter().find(|(step, _)| step == name).map(|(_, delay)| *delay)
}

/// # Returns
///
/// `config` with the settings of the environment.
///
/// # Panics
///
/// Panics if a setting is unknown or has an invalid value.
pub(super) fn adjust(mut config: Config) -> Config {
    const MISTAKES: [Broken; 10] = [
        Broken::OldRowsKept,
        Broken::TasksBeforeDelete,
        Broken::NoBatchNumber,
        Broken::NoFence,
        Broken::EndIgnoresReports,
        Broken::EndIgnoresWriter,
        Broken::OneRowPerKey,
        Broken::DeletesWholeMap,
        Broken::CleanerIgnoresRoot,
        Broken::PairsNotHeld,
    ];

    for (name, value) in entries("SPIDER_TEST_MAP_AGGREGATOR") {
        let number = || -> usize { value.parse().expect("the setting should be a number") };
        match name.as_str() {
            "broken" => {
                let mistake = MISTAKES.into_iter().find(|mistake| format!("{mistake:?}") == value);
                config.broken = Some(mistake.expect("the mistake should be known"));
            }
            "cache_bytes" => config.cache_bytes = number(),
            "channel_bytes" => config.channel_bytes = number(),
            "rows_per_transaction" => config.rows_per_transaction = number(),
            "evicted_rows_per_transaction" => config.evicted_rows_per_transaction = number(),
            "delete_range" => config.delete_range = number(),
            "writer_port" => {
                config.database.writer_port = Some(value.parse().expect("a port"));
            }
            _ => panic!("unknown setting {name}"),
        }
    }
    config
}

fn entries(variable: &str) -> Vec<(String, String)> {
    std::env::var(variable)
        .unwrap_or_default()
        .split(';')
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (name, value) = entry.split_once('=').expect("an entry should have a value");
            (name.to_owned(), value.to_owned())
        })
        .collect()
}
