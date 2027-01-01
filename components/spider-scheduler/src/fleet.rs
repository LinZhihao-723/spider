//! The connected execution managers and the wakeup signal of the scheduler core.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::atomic::fence;

use dashmap::DashMap;
use dashmap::Entry;
use spider_core::types::id::ExecutionManagerId;
use spider_core::types::id::ResourceGroupId;
use tokio::sync::Notify;

/// A signal that wakes the scheduler core at most once each time the core arms it.
#[derive(Clone, Debug, Default)]
pub struct CoreSignal {
    inner: Arc<CoreSignalInner>,
}

impl CoreSignal {
    /// Wakes the core if the signal is armed. The state the core must observe has to be changed
    /// before this call.
    pub fn raise(&self) {
        fence(Ordering::SeqCst);
        if self.inner.is_armed.load(Ordering::Relaxed)
            && self.inner.is_armed.swap(false, Ordering::SeqCst)
        {
            self.inner.num_wakeups.fetch_add(1, Ordering::Relaxed);
            self.inner.notify.notify_one();
        }
    }

    /// Same as [`Self::raise`], but only if the core has work to offer.
    pub fn raise_if_work(&self) {
        fence(Ordering::SeqCst);
        if self.inner.has_work.load(Ordering::Relaxed) {
            self.raise();
        }
    }

    pub(crate) fn set_has_work(&self, has_work: bool) {
        self.inner.has_work.store(has_work, Ordering::SeqCst);
    }

    /// Arms the signal. Any state the core reads after this call is covered by a later wakeup.
    pub(crate) fn arm(&self) {
        self.inner.is_armed.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    pub(crate) fn is_armed(&self) -> bool {
        self.inner.is_armed.load(Ordering::SeqCst)
    }

    pub(crate) async fn notified(&self) {
        self.inner.notify.notified().await;
    }

    pub(crate) fn num_wakeups(&self) -> u64 {
        self.inner.num_wakeups.load(Ordering::Relaxed)
    }
}

/// Tracks the number of executors connected through each execution manager.
#[derive(Clone, Debug, Default)]
pub struct FleetTracker {
    inner: Arc<FleetTrackerInner>,
}

impl FleetTracker {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// A newly created tracker with no execution manager, which raises `signal` when the fleet
    /// changes.
    #[must_use]
    pub fn new(signal: CoreSignal) -> Self {
        Self {
            inner: Arc::new(FleetTrackerInner {
                signal,
                ..FleetTrackerInner::default()
            }),
        }
    }

    /// Updates an already tracked execution manager that requests tasks of `rg_id`.
    ///
    /// # Returns
    ///
    /// Whether the execution manager is tracked.
    #[must_use]
    pub fn touch(
        &self,
        em_id: ExecutionManagerId,
        rg_id: Option<ResourceGroupId>,
        num_executors: usize,
    ) -> bool {
        let updated = EmInfo {
            rg_id,
            num_executors,
        };
        let Some(tracked) = self.inner.ems.get(&em_id).map(|em| *em) else {
            return false;
        };
        if tracked == updated {
            return true;
        }
        let Some(mut em) = self.inner.ems.get_mut(&em_id) else {
            return false;
        };
        self.inner.replace(*em, updated);
        *em = updated;
        drop(em);
        self.inner.publish_change();
        true
    }

    /// Tracks an execution manager that requests tasks of `rg_id`.
    pub fn track(
        &self,
        em_id: ExecutionManagerId,
        rg_id: Option<ResourceGroupId>,
        num_executors: usize,
    ) {
        self.upsert(em_id, |_| EmInfo {
            rg_id,
            num_executors,
        });
    }

    /// Updates the number of executors of an execution manager, tracking it first if it is new.
    pub fn heartbeat(&self, em_id: ExecutionManagerId, num_executors: usize) {
        self.upsert(em_id, |em| EmInfo {
            rg_id: em.and_then(|em| em.rg_id),
            num_executors,
        });
    }

    /// Stops tracking an execution manager.
    pub fn remove(&self, em_id: ExecutionManagerId) {
        if let Some((_, em)) = self.inner.ems.remove(&em_id) {
            self.inner.replace(
                em,
                EmInfo {
                    num_executors: 0,
                    ..em
                },
            );
            self.inner.publish_change();
        }
    }

    /// # Returns
    ///
    /// A number that changes each time the fleet does.
    pub(crate) fn version(&self) -> usize {
        self.inner.version.load(Ordering::SeqCst)
    }

    pub(crate) fn num_executors(&self, rg_id: Option<ResourceGroupId>) -> usize {
        rg_id.map_or_else(
            || self.inner.num_general.load(Ordering::SeqCst),
            |rg_id| self.inner.num_pinned.get(&rg_id).map_or(0, |entry| *entry),
        )
    }

    pub(crate) fn snapshot(&self) -> FleetSnapshot {
        FleetSnapshot {
            num_general: self.inner.num_general.load(Ordering::SeqCst),
            num_pinned: self
                .inner
                .num_pinned
                .iter()
                .map(|entry| (*entry.key(), *entry.value()))
                .collect(),
        }
    }

    fn upsert<Update: FnOnce(Option<EmInfo>) -> EmInfo>(
        &self,
        em_id: ExecutionManagerId,
        update: Update,
    ) {
        match self.inner.ems.entry(em_id) {
            Entry::Occupied(mut entry) => {
                let current = *entry.get();
                let updated = update(Some(current));
                if updated == current {
                    return;
                }
                self.inner.replace(current, updated);
                entry.insert(updated);
            }
            Entry::Vacant(entry) => {
                let added = update(None);
                self.inner.replace(
                    EmInfo {
                        num_executors: 0,
                        ..added
                    },
                    added,
                );
                entry.insert(added);
            }
        }
        self.inner.publish_change();
    }
}

/// The number of connected executors at one point in time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FleetSnapshot {
    pub(crate) num_general: usize,
    pub(crate) num_pinned: HashMap<ResourceGroupId, usize>,
}

#[derive(Debug, Default)]
struct CoreSignalInner {
    has_work: AtomicBool,
    is_armed: AtomicBool,
    notify: Notify,
    num_wakeups: AtomicU64,
}

#[derive(Debug, Default)]
struct FleetTrackerInner {
    ems: DashMap<ExecutionManagerId, EmInfo>,
    num_general: AtomicUsize,
    num_pinned: DashMap<ResourceGroupId, usize>,
    version: AtomicUsize,
    signal: CoreSignal,
}

impl FleetTrackerInner {
    fn replace(&self, removed: EmInfo, added: EmInfo) {
        if let Some(rg_id) = added.rg_id {
            *self.num_pinned.entry(rg_id).or_default() += added.num_executors;
        } else {
            self.num_general
                .fetch_add(added.num_executors, Ordering::SeqCst);
        }
        if let Some(rg_id) = removed.rg_id {
            if let Entry::Occupied(mut entry) = self.num_pinned.entry(rg_id) {
                *entry.get_mut() -= removed.num_executors;
                if *entry.get() == 0 {
                    entry.remove();
                }
            }
        } else {
            self.num_general
                .fetch_sub(removed.num_executors, Ordering::SeqCst);
        }
    }

    fn publish_change(&self) {
        self.version.fetch_add(1, Ordering::SeqCst);
        self.signal.raise_if_work();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EmInfo {
    rg_id: Option<ResourceGroupId>,
    num_executors: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    const RG_A: ResourceGroupId = ResourceGroupId::from(1);
    const RG_B: ResourceGroupId = ResourceGroupId::from(2);
    const EM_A: ExecutionManagerId = ExecutionManagerId::from(10);
    const EM_B: ExecutionManagerId = ExecutionManagerId::from(11);

    fn snapshot(num_general: usize, num_pinned: &[(ResourceGroupId, usize)]) -> FleetSnapshot {
        FleetSnapshot {
            num_general,
            num_pinned: num_pinned.iter().copied().collect(),
        }
    }

    #[test]
    fn executors_are_counted_by_their_latest_group() {
        let fleet = FleetTracker::default();
        assert!(!fleet.touch(EM_A, None, 1));
        assert_eq!(fleet.snapshot(), snapshot(0, &[]));

        fleet.heartbeat(EM_A, 1);
        assert_eq!(fleet.snapshot(), snapshot(1, &[]));
        assert!(fleet.touch(EM_A, Some(RG_A), 1));
        assert_eq!(fleet.snapshot(), snapshot(0, &[(RG_A, 1)]));

        fleet.track(EM_B, None, 2);
        fleet.heartbeat(EM_B, 4);
        assert_eq!(fleet.snapshot(), snapshot(4, &[(RG_A, 1)]));
        assert!(fleet.touch(EM_B, Some(RG_A), 4));
        assert_eq!(fleet.snapshot(), snapshot(0, &[(RG_A, 5)]));
        assert!(fleet.touch(EM_A, Some(RG_B), 2));
        assert_eq!(fleet.snapshot(), snapshot(0, &[(RG_A, 4), (RG_B, 2)]));

        assert!(fleet.touch(EM_A, Some(RG_B), 3));
        assert_eq!(fleet.snapshot(), snapshot(0, &[(RG_A, 4), (RG_B, 3)]));

        fleet.remove(EM_B);
        fleet.remove(EM_B);
        assert_eq!(fleet.snapshot(), snapshot(0, &[(RG_B, 3)]));
        assert!(!fleet.touch(EM_B, None, 4));
    }

    #[test]
    fn only_a_change_advances_the_version() {
        let fleet = FleetTracker::default();
        fleet.track(EM_A, Some(RG_A), 1);
        let version = fleet.version();
        assert!(fleet.touch(EM_A, Some(RG_A), 1));
        fleet.track(EM_A, Some(RG_A), 1);
        fleet.heartbeat(EM_A, 1);
        assert_eq!(fleet.version(), version);
        fleet.heartbeat(EM_A, 2);
        assert_ne!(fleet.version(), version);
    }
}
