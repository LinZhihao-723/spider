use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::{Notify, Semaphore};

use crate::job::{Instance, Job, Slot};

/// A task instance that an executor works on.
#[derive(Clone)]
pub struct Assignment {
    pub job: Arc<Job>,
    pub task: u32,
    pub instance: u32,
}

type Entry = (Arc<Job>, VecDeque<u32>);

#[derive(Default)]
struct Queues {
    ready: VecDeque<Entry>,
    /// Tasks of slowed jobs. They need a slot. The job with the fewest slots is next.
    slowed: VecDeque<Entry>,
}

/// A stand-in for Spider's ready queue. Jobs take turns.
pub struct Scheduler {
    queues: Mutex<Queues>,
    notify: Notify,
    slots: Option<Arc<Semaphore>>,
}

impl Scheduler {
    #[must_use]
    pub fn new(slots: Option<usize>) -> Self {
        Self {
            queues: Mutex::default(),
            notify: Notify::new(),
            slots: slots.map(|n| Arc::new(Semaphore::new(n))),
        }
    }

    pub fn push(&self, job: &Arc<Job>, tasks: impl Iterator<Item = u32>) {
        self.queues.lock().ready.push_back((job.clone(), tasks.collect()));
        self.notify.notify_waiters();
    }

    /// To be called when a slot may have become free.
    pub fn wake(&self) {
        self.notify.notify_waiters();
    }

    pub fn free_slots(&self) -> Option<usize> {
        self.slots.as_ref().map(|s| s.available_permits())
    }

    /// A slot for a task of a slowed job. `Err` if there is none.
    ///
    /// # Errors
    ///
    /// `()` if all slots are taken.
    pub fn slot(&self, job: &Job) -> Result<Option<Slot>, ()> {
        match &self.slots {
            Some(s) if job.is_slowed() => {
                let p = s.clone().try_acquire_owned().map_err(|_| ())?;
                Ok(Some(Slot::new(job.core.clone(), p)))
            }
            _ => Ok(None),
        }
    }

    fn start(e: &mut Entry, slot: Option<Slot>) -> Option<Assignment> {
        while let Some(task) = e.1.pop_front() {
            let mut t = e.0.tasks[task as usize].lock();
            if t.done.is_none() {
                t.last_instance += 1;
                let instance = t.last_instance;
                t.instances.push(Instance { id: instance, slot, grant: None, busy: false });
                drop(t);
                return Some(Assignment { job: e.0.clone(), task, instance });
            }
        }
        None
    }

    pub fn try_next(&self) -> Option<Assignment> {
        let mut q = self.queues.lock();
        while self.free_slots().is_none_or(|n| n > 0) {
            q.slowed.retain(|e| !e.0.core.is_cancelled());
            let jobs = q.slowed.iter().enumerate();
            let Some((i, _)) = jobs.min_by_key(|(_, e)| e.0.core.slots.load(SeqCst)) else { break };
            let mut e = q.slowed.remove(i).unwrap();
            let Ok(slot) = self.slot(&e.0) else {
                q.slowed.push_front(e);
                break;
            };
            let a = Self::start(&mut e, slot);
            if !e.1.is_empty() {
                q.slowed.push_back(e);
            }
            if a.is_some() {
                return a;
            }
        }
        while let Some(mut e) = q.ready.pop_front() {
            if e.0.core.is_cancelled() {
                continue;
            }
            let Ok(slot) = self.slot(&e.0) else {
                q.slowed.push_back(e);
                continue;
            };
            let a = Self::start(&mut e, slot);
            if !e.1.is_empty() {
                q.ready.push_back(e);
            }
            if a.is_some() {
                return a;
            }
        }
        None
    }

    pub async fn next(&self) -> Assignment {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(a) = self.try_next() {
                return a;
            }
            // A slot can also become free without a call of `wake`.
            let _ = tokio::time::timeout(Duration::from_secs(1), notified).await;
        }
    }
}
