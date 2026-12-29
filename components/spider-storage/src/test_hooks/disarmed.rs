//! The test hooks of a build without the `test-hooks` feature: no hook point ever fires.

use spider_map_aggregator::config::Config;
use spider_map_aggregator::config::Hook;
use spider_utils::shutdown::ShutdownHandle;

use crate::cache::error::CacheError;
use crate::test_hooks::HookContext;
use crate::test_hooks::HookPoint;

/// A fault that a hook injects. Without the `test-hooks` feature, no fault exists.
///
/// The enum has no variants, so no value of it can exist: a `Result<_, InjectedFault>` is always
/// `Ok`, and the compiler removes the error path of every `?` on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectedFault {}

impl From<InjectedFault> for CacheError {
    fn from(fault: InjectedFault) -> Self {
        match fault {}
    }
}

/// The hooks of one storage runtime, none of which can be armed.
#[derive(Clone, Default)]
pub struct TestHooks {}

impl TestHooks {
    /// Does nothing: there is no hook to release a runtime to.
    pub const fn register_runtime(&self, _shutdown_handle: &ShutdownHandle) {}

    /// # Returns
    ///
    /// [`None`], because no hook can be armed.
    #[must_use]
    pub const fn map_aggregator_hook(&self) -> Option<Hook> {
        None
    }

    /// # Returns
    ///
    /// `config`, because no test can change it.
    #[must_use]
    pub const fn adjust_map_aggregator(&self, config: Config) -> Config {
        config
    }

    /// Fires no hook.
    ///
    /// # Returns
    ///
    /// A future that is ready at once.
    pub fn hit(
        &self,
        _point: HookPoint,
        _context: impl FnOnce() -> HookContext,
    ) -> std::future::Ready<Result<(), InjectedFault>> {
        std::future::ready(Ok(()))
    }
}

/// Does nothing: no fault is due at any step.
pub const fn step(_name: &str) {}
