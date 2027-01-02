use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;

use spider_core::types::id::JobId;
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
    ///
    /// # Returns
    ///
    /// `None` if `max_num_tasks` tasks that no executor waits for are held or being fetched.
    pub async fn begin_fetch(&self, max_num_tasks: usize) -> Option<FetchGuard> {
        loop {
            let polls_ended = self.inner.polls_ended.notified();
            {
                let mut state = self.lock();
                if state.num_polls == 0 {
                    return self.add_fetch(&mut state, max_num_tasks);
                }
            }
            polls_ended.await;
        }
    }

    /// # Returns
    ///
    /// `None` if an executor is polling the scheduler, or if `max_num_tasks` tasks that no executor
    /// waits for are held or being fetched.
    pub fn try_begin_fetch(&self, max_num_tasks: usize) -> Option<FetchGuard> {
        let mut state = self.lock();
        if state.num_polls > 0 {
            return None;
        }
        self.add_fetch(&mut state, max_num_tasks)
    }

    fn add_fetch(&self, state: &mut TaskShelfState, max_num_tasks: usize) -> Option<FetchGuard> {
        let num_tasks = (state.held.len() + state.num_fetches).saturating_sub(state.waiters.len());
        if num_tasks >= max_num_tasks {
            return None;
        }
        state.num_fetches += 1;
        Some(FetchGuard {
            shelf: Some(self.clone()),
        })
    }

    /// # Returns
    ///
    /// The oldest task on the shelf if it belongs to the job `job_id`, or [`None`] otherwise.
    pub fn take_of_job(&self, job_id: JobId) -> Option<HeldTask> {
        let mut state = self.lock();
        let (_, held) = state.held.front()?;
        if held.response.task_assignment.job_id != job_id {
            return None;
        }
        state.held.pop_front().map(|(_, held)| held)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn no_more_tasks_are_fetched_than_allowed() {
        let shelf = TaskShelf::default();
        let guards = [shelf.try_begin_fetch(2), shelf.try_begin_fetch(2)];
        assert!(guards.iter().all(Option::is_some));
        assert!(shelf.try_begin_fetch(2).is_none());
        assert!(shelf.begin_fetch(2).await.is_none());
        assert!(shelf.try_begin_fetch(3).is_some());
        drop(guards);
        assert!(shelf.try_begin_fetch(1).is_some());
    }

    #[tokio::test]
    async fn nothing_is_fetched_while_an_executor_polls() {
        let shelf = TaskShelf::default();
        let Ok(NextTask::Poll(poll)) = shelf.next().await else {
            panic!("there should be nothing to wait for");
        };
        assert!(shelf.try_begin_fetch(1).is_none());
        drop(poll);
        assert!(shelf.try_begin_fetch(1).is_some());
    }

    #[tokio::test]
    async fn a_task_that_an_executor_waits_for_does_not_count() {
        let shelf = TaskShelf::default();
        let guard = shelf.try_begin_fetch(1).expect("nothing is held");
        let waiter = tokio::spawn({
            let shelf = shelf.clone();
            async move { shelf.next().await.is_ok() }
        });
        while shelf.lock().waiters.is_empty() {
            tokio::task::yield_now().await;
        }
        assert!(shelf.try_begin_fetch(1).is_some());
        drop(guard);
        assert!(waiter.await.expect("the waiter should not panic"));
    }
}
