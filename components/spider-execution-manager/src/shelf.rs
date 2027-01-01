use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;

use tokio::sync::Notify;
use tokio::sync::oneshot;

use crate::ahead::HeldTask;
use crate::client::StorageResponseError;

pub enum NextTask {
    Held(HeldTask),
    Poll(PollGuard),
}

#[derive(Clone, Default)]
pub struct TaskShelf {
    inner: Arc<TaskShelfInner>,
}

impl TaskShelf {
    pub async fn next(&self) -> Result<NextTask, StorageResponseError> {
        let receiver = {
            let mut state = self.lock();
            if let Some(error) = state.error.take() {
                return Err(error);
            }
            if let Some((_, held)) = state.held.pop_front() {
                return Ok(NextTask::Held(held));
            }
            if state.num_fetches <= state.waiters.len() {
                state.num_polls += 1;
                return Ok(NextTask::Poll(self.poll_guard()));
            }
            let (sender, receiver) = oneshot::channel();
            state.waiters.push_back(sender);
            receiver
        };
        receiver
            .await
            .expect("every fetch should be followed by an answer to a waiting executor")
    }

    /// Waits until no executor of the execution manager is polling the scheduler.
    pub async fn begin_fetch(&self) -> FetchGuard {
        loop {
            let polls_ended = self.inner.polls_ended.notified();
            {
                let mut state = self.lock();
                if state.num_polls == 0 {
                    state.num_fetches += 1;
                    return FetchGuard {
                        shelf: Some(self.clone()),
                    };
                }
            }
            polls_ended.await;
        }
    }

    pub fn remove(&self, place: u64) -> Option<HeldTask> {
        let mut state = self.lock();
        let index = state.held.iter().position(|(other, _)| *other == place)?;
        state.held.remove(index).map(|(_, held)| held)
    }

    fn poll_guard(&self) -> PollGuard {
        PollGuard {
            shelf: self.clone(),
        }
    }

    fn end_fetch(&self, result: Result<(), StorageResponseError>) {
        let mut state = self.lock();
        state.num_fetches -= 1;
        if let Err(error) = result {
            match state.waiters.pop_front() {
                Some(waiter) => drop(waiter.send(Err(error))),
                None => state.error = Some(error),
            }
            return;
        }
        if state.waiters.len() <= state.num_fetches {
            return;
        }
        let waiter = state.waiters.pop_back();
        state.num_polls += 1;
        drop(state);
        let poll = NextTask::Poll(self.poll_guard());
        if let Some(waiter) = waiter {
            drop(waiter.send(Ok(poll)));
        }
    }

    fn lock(&self) -> MutexGuard<'_, TaskShelfState> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct PollGuard {
    shelf: TaskShelf,
}

impl Drop for PollGuard {
    fn drop(&mut self) {
        let mut state = self.shelf.lock();
        state.num_polls -= 1;
        if state.num_polls == 0 {
            self.shelf.inner.polls_ended.notify_waiters();
        }
    }
}

pub struct FetchGuard {
    shelf: Option<TaskShelf>,
}

impl FetchGuard {
    pub fn end(mut self, result: Result<(), StorageResponseError>) {
        if let Some(shelf) = self.shelf.take() {
            shelf.end_fetch(result);
        }
    }

    /// # Returns
    ///
    /// The place of the task on the shelf, or `None` if a waiting executor got it.
    pub fn put(mut self, mut held: HeldTask) -> Option<u64> {
        let shelf = self.shelf.take()?;
        let mut state = shelf.lock();
        state.num_fetches -= 1;
        while let Some(waiter) = state.waiters.pop_front() {
            match waiter.send(Ok(NextTask::Held(held))) {
                Err(Ok(NextTask::Held(unsent))) => held = unsent,
                _ => return None,
            }
        }
        let place = state.next_place;
        state.next_place += 1;
        state.held.push_back((place, held));
        drop(state);
        Some(place)
    }
}

impl Drop for FetchGuard {
    fn drop(&mut self) {
        if let Some(shelf) = self.shelf.take() {
            shelf.end_fetch(Ok(()));
        }
    }
}

#[derive(Default)]
struct TaskShelfInner {
    state: Mutex<TaskShelfState>,
    polls_ended: Notify,
}

#[derive(Default)]
struct TaskShelfState {
    held: VecDeque<(u64, HeldTask)>,
    next_place: u64,
    num_fetches: usize,
    num_polls: usize,

    /// Free executors, each of which waits for one of the fetches.
    waiters: VecDeque<oneshot::Sender<Result<NextTask, StorageResponseError>>>,

    error: Option<StorageResponseError>,
}
