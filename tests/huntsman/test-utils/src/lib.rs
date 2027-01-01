//! Shared test utilities for the huntsman integration suites.
//!
//! Three concern areas:
//!
//! * [`executor`] — the `spider-task-executor` subprocess harness ([`ExecutorHandle`]) plus the TDL
//!   wire-payload helpers and environment readers the suites share.
//! * [`mock`] — in-process mock implementations of the execution manager's client traits.
//! * [`signal`] — file-based signals between a test and the `signal_and_wait` tasks it runs.
//!
//! The modules' items are re-exported at the crate level, so tests can `use test_utils::*`-style
//! imports without naming the submodule.

mod executor;
mod mock;
mod signal;

pub use executor::*;
pub use mock::*;
pub use signal::*;
