//! The state of the inbound polls: the scheduler that owns them and its unacknowledged batch.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;

use spider_core::types::id::SchedulerId;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::inbound_queue::InboundBatch;
use crate::state::StorageServerError;

#[derive(Default)]
pub(super) struct InboundSlot {
    state: Mutex<InboundSlotState>,
}

impl InboundSlot {
    /// # Returns
    ///
    /// Whether any scheduler has polled through the slot before.
    pub(super) fn register(&self, scheduler_id: SchedulerId) -> bool {
        let mut state = self.lock();
        state.set_owner(scheduler_id);
        state.has_consumer
    }

    /// # Returns
    ///
    /// The begun poll on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::SchedulerReplaced`] if the owner is newer than `scheduler_id`.
    pub(super) fn begin_poll(
        &self,
        scheduler_id: SchedulerId,
    ) -> Result<InboundPoll, StorageServerError> {
        let mut state = self.lock();
        let has_replaced_owner = state.owner.is_some_and(|owner| owner != scheduler_id);
        match state.owner {
            Some(owner) if scheduler_id.get() < owner.get() => {
                return Err(StorageServerError::SchedulerReplaced {
                    scheduler_id,
                    current: owner,
                });
            }
            Some(owner) if scheduler_id == owner => {}
            _ => state.set_owner(scheduler_id),
        }
        state.generation += 1;
        state.has_consumer = true;
        Ok(InboundPoll {
            generation: state.generation,
            has_replaced_owner,
        })
    }

    /// # Returns
    ///
    /// The next batch on success, or [`None`] if there is no entry.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`StorageServerError::SchedulerReplaced`] if `scheduler_id` is no longer the owner.
    /// * [`StorageServerError::InboundPollSuperseded`] if a newer poll has begun.
    ///
    /// ## Forwarded from calls
    ///
    /// * `drain`'s errors, as [`CacheError::Internal`].
    pub(super) fn next_batch(
        &self,
        scheduler_id: SchedulerId,
        generation: u64,
        acked_seq: u64,
        drain: impl FnOnce() -> Result<InboundBatch, InternalError>,
    ) -> Result<Option<Arc<InboundBatch>>, StorageServerError> {
        let mut state = self.lock();
        if let Some(current) = state.owner.filter(|owner| *owner != scheduler_id) {
            return Err(StorageServerError::SchedulerReplaced {
                scheduler_id,
                current,
            });
        }
        if state.generation != generation {
            return Err(StorageServerError::InboundPollSuperseded);
        }
        if state
            .unacked
            .as_ref()
            .is_some_and(|batch| batch.seq <= acked_seq)
        {
            state.unacked = None;
        }
        if state.unacked.is_none() {
            let batch = drain().map_err(CacheError::Internal)?;
            if !batch.is_empty() {
                state.seq += 1;
                state.unacked = Some(Arc::new(InboundBatch {
                    seq: state.seq,
                    ..batch
                }));
            }
        }
        Ok(state.unacked.clone())
    }

    fn lock(&self) -> MutexGuard<'_, InboundSlotState> {
        self.state
            .lock()
            .expect("the inbound slot's mutex should not be poisoned")
    }
}

pub(super) struct InboundPoll {
    pub(super) generation: u64,

    /// Whether the poll took the slot from an older scheduler, which may have received tasks that
    /// the new owner does not know.
    pub(super) has_replaced_owner: bool,
}

#[derive(Default)]
struct InboundSlotState {
    owner: Option<SchedulerId>,
    generation: u64,
    seq: u64,
    unacked: Option<Arc<InboundBatch>>,
    has_consumer: bool,
}

impl InboundSlotState {
    fn set_owner(&mut self, scheduler_id: SchedulerId) {
        self.owner = Some(scheduler_id);
        self.seq = 0;
        self.unacked = None;
    }
}
