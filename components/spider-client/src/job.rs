//! Job types returned by the [`SpiderClient`](crate::SpiderClient).

use spider_core::job::JobState;
use spider_core::types::id::JobId;

/// The job that a [`SpiderClient::submit_and_start_job`](crate::SpiderClient::submit_and_start_job)
/// call submitted, or that its submission token already named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmittedJob {
    /// The job's ID.
    pub job_id: JobId,
    /// The job's state when the storage server answered: [`JobState::Running`] for a newly created
    /// job, and its current state for a repeated submission token.
    pub state: JobState,
}
