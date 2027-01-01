use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;

use spider_core::types::scheduler::RequestProgress;
use spider_core::types::scheduler::TaskAssignmentRecord;

use crate::client::SchedulerResponse;

#[derive(Clone, Default)]
pub struct RequestLedger {
    progress: Arc<Mutex<RequestProgress>>,
}

impl RequestLedger {
    pub fn progress(&self) -> RequestProgress {
        self.lock().clone()
    }

    pub fn begin_request(&self) -> (u64, RequestProgress) {
        let mut progress = self.lock();
        progress.requests.num_requests += 1;
        let request = progress.requests.num_requests;
        progress.requests.open_requests.push(request);
        (request, progress.clone())
    }

    pub fn acknowledge(&self, sent: &RequestProgress) {
        self.lock()
            .prev_assignments
            .retain(|record| !sent.prev_assignments.contains(record));
    }

    pub fn end_request(&self, request: u64, consumed: Option<&SchedulerResponse>) {
        let mut progress = self.lock();
        progress
            .requests
            .open_requests
            .retain(|open_request| *open_request != request);
        progress.prev_assignments.extend(consumed.map(|response| {
            TaskAssignmentRecord::new(response.task_assignment.id, response.scheduler_id)
        }));
    }

    fn lock(&self) -> MutexGuard<'_, RequestProgress> {
        self.progress.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
