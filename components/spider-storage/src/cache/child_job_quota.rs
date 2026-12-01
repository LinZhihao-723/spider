//! Success reports of a job's tasks, and the child job quota that their children count against.

use spider_core::types::io::TaskOutput;
use tokio::sync::Mutex;
use tokio::sync::MutexGuard;
use tokio::task::JoinError;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::ReportRejection;
use crate::cache::task::PreparedChild;
use crate::cache::tree::ChildJobUsage;
use crate::job_submission::CompressedJobSubmission;
use crate::job_submission::JobSubmissionError;
use crate::job_submission::ValidatedJobSubmission;
use crate::limits::MAX_CHILD_JOB_DECOMPRESSED_SIZE;
use crate::limits::MAX_CHILDREN_PER_JOB;
use crate::limits::MAX_JOB_CHILDREN_SIZE;
use crate::limits::MAX_REPORT_OUTPUTS_SIZE;
use crate::limits::MAX_TASK_CHILDREN_SIZE;

/// A success report of a task instance that is within the limits of one report.
pub struct CheckedSuccessReport {
    task_outputs: Vec<TaskOutput>,
    reported_children: ReportedChildren,
}

impl CheckedSuccessReport {
    /// Factory function.
    ///
    /// Checks a success report of a task instance against the limits of one report that don't
    /// depend on the report's job.
    ///
    /// # Returns
    ///
    /// The checked report on success.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// * [`ReportRejection::OutputsTooLarge`] if the outputs exceed [`MAX_REPORT_OUTPUTS_SIZE`].
    /// * [`ReportRejection::ChildTooLarge`] if a child exceeds `max_child_size`.
    /// * [`ReportRejection::ChildrenTooLarge`] if the children exceed [`MAX_TASK_CHILDREN_SIZE`].
    ///
    /// # Panics
    ///
    /// Panics if an output's length doesn't fit in `u64`.
    pub fn create(
        task_outputs: Vec<TaskOutput>,
        children: Vec<CompressedJobSubmission>,
        max_child_size: u64,
    ) -> Result<Self, ReportRejection> {
        let outputs_size: u64 = task_outputs
            .iter()
            .map(|output| u64::try_from(output.len()).expect("`usize` should fit in `u64`"))
            .sum();
        if outputs_size > MAX_REPORT_OUTPUTS_SIZE {
            return Err(ReportRejection::OutputsTooLarge {
                size: outputs_size,
                limit: MAX_REPORT_OUTPUTS_SIZE,
            });
        }
        if let Some((index, child)) = children
            .iter()
            .enumerate()
            .find(|(_, child)| child.size() > max_child_size)
        {
            return Err(ReportRejection::ChildTooLarge {
                index,
                size: child.size(),
                limit: max_child_size,
            });
        }
        let children_size: u64 = children.iter().map(CompressedJobSubmission::size).sum();
        if children_size > MAX_TASK_CHILDREN_SIZE {
            return Err(ReportRejection::ChildrenTooLarge {
                size: children_size,
                limit: MAX_TASK_CHILDREN_SIZE,
            });
        }
        Ok(Self {
            task_outputs,
            reported_children: ReportedChildren {
                usage: ChildJobUsage {
                    count: children.len(),
                    size: children_size,
                },
                children,
            },
        })
    }

    /// Consumes the report and returns its outputs and its children.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The report's task outputs.
    /// * The report's children.
    pub(super) fn into_parts(self) -> (Vec<TaskOutput>, ReportedChildren) {
        (self.task_outputs, self.reported_children)
    }
}

/// The children that a [`CheckedSuccessReport`] submits, still compressed, with their usage.
pub(super) struct ReportedChildren {
    children: Vec<CompressedJobSubmission>,
    usage: ChildJobUsage,
}

impl ReportedChildren {
    /// # Returns
    ///
    /// Whether the report has no children.
    pub(super) const fn is_empty(&self) -> bool {
        self.children.is_empty()
    }

    /// Decompresses each child in report order and validates it into a [`ValidatedJobSubmission`],
    /// stopping at the first invalid child.
    ///
    /// # Returns
    ///
    /// The validated submissions of the children, in report order, on success.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// * [`ReportRejection::ChildDecompressedTooLarge`] if a child decompresses to more than
    ///   `max_decompressed_size` bytes.
    /// * [`ReportRejection::InvalidChild`] if [`ValidatedJobSubmission::create_bounded`] fails
    ///   otherwise for a child.
    fn decode(
        self,
        max_decompressed_size: u64,
    ) -> Result<Vec<ValidatedJobSubmission>, ReportRejection> {
        self.children
            .into_iter()
            .enumerate()
            .map(|(index, child)| {
                let CompressedJobSubmission {
                    compressed_serialized_task_graph,
                    compressed_serialized_job_inputs,
                } = child;
                ValidatedJobSubmission::create_bounded(
                    compressed_serialized_task_graph,
                    compressed_serialized_job_inputs,
                    max_decompressed_size,
                )
                .map_err(|source| match source {
                    JobSubmissionError::DecompressedTooLarge { .. } => {
                        ReportRejection::ChildDecompressedTooLarge {
                            index,
                            limit: max_decompressed_size,
                        }
                    }
                    source => ReportRejection::InvalidChild { index, source },
                })
            })
            .collect()
    }
}

/// The child job quota of one job, which counts the children of the job's succeeded tasks against
/// the job's per-job child limits.
///
/// A success report with children holds the quota's lock from before its admission until its task
/// instance succeeds, or until the report ends otherwise:
///
/// * No other report with children of the job is in flight, so the report is checked against the
///   exact usage of the job's children.
/// * Only one report's children of the job are decoded and built at a time.
/// * Reports take the lock in the order they reach it.
///
/// A report without children never takes the lock.
#[derive(Default)]
pub(super) struct ChildJobQuota {
    committed_usage: Mutex<ChildJobUsage>,
}

impl ChildJobQuota {
    /// Waits for the job's reports with children that reached the lock before this one to end.
    ///
    /// # Returns
    ///
    /// The guard of the quota's lock.
    pub(super) async fn lock(&self) -> ChildJobQuotaGuard<'_> {
        ChildJobQuotaGuard {
            committed_usage: self.committed_usage.lock().await,
        }
    }
}

/// The lock of a job's [`ChildJobQuota`], held by a success report with children.
///
/// Dropping the guard unlocks the quota with nothing counted.
///
/// # Type Parameters
///
/// * `'quota` - The lifetime of the locked quota.
#[must_use = "dropping the guard unlocks the quota"]
pub(super) struct ChildJobQuotaGuard<'quota> {
    committed_usage: MutexGuard<'quota, ChildJobUsage>,
}

impl<'quota> ChildJobQuotaGuard<'quota> {
    /// Checks `reported_children` against the job's per-job child limits, then decodes and builds
    /// every child.
    ///
    /// # Returns
    ///
    /// The prepared children, which keep the quota locked, on success.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// * [`ReportRejection::JobChildrenTooLarge`] if the children of the job's succeeded tasks
    ///   leave no room for `reported_children`.
    /// * [`CacheError::ServiceStopping`] if the runtime shuts down before the children are decoded.
    /// * [`InternalError::ChildDecodingPanicked`] if decoding the children panics.
    /// * Forwards [`ReportedChildren::decode`]'s return values on failure.
    /// * Forwards [`PreparedChild::create`]'s return values on failure.
    pub(super) async fn prepare_children(
        self,
        reported_children: ReportedChildren,
    ) -> Result<PreparedChildren<'quota>, CacheError> {
        let usage = *self.committed_usage + reported_children.usage;
        if !usage.is_within_job_limits() {
            return Err(ReportRejection::JobChildrenTooLarge {
                count: usage.count,
                size: usage.size,
                count_limit: MAX_CHILDREN_PER_JOB,
                size_limit: MAX_JOB_CHILDREN_SIZE,
            }
            .into());
        }
        let validated_submissions = tokio::task::spawn_blocking(move || {
            reported_children.decode(MAX_CHILD_JOB_DECOMPRESSED_SIZE)
        })
        .await
        .map_err(decoding_join_error_to_cache_error)??;
        let mut children = Vec::with_capacity(validated_submissions.len());
        for validated_submission in validated_submissions {
            // Building a child is CPU-bound and its awaits complete immediately, so without this
            // yield, a report of many children would hold its runtime worker until all are built.
            tokio::task::yield_now().await;
            let prepared_child_future = Box::pin(PreparedChild::create(validated_submission));
            children.push(prepared_child_future.await?);
        }
        Ok(PreparedChildren {
            quota_guard: self,
            children,
        })
    }
}

/// The children that a success report prepared within its job's per-job child limits, with the lock
/// of the job's [`ChildJobQuota`].
///
/// Dropping the prepared children unlocks the quota with nothing counted.
///
/// # Type Parameters
///
/// * `'quota` - The lifetime of the locked quota.
#[must_use = "dropping the prepared children unlocks the quota"]
pub(super) struct PreparedChildren<'quota> {
    quota_guard: ChildJobQuotaGuard<'quota>,
    children: Vec<PreparedChild>,
}

impl PreparedChildren<'_> {
    /// Counts the children of a report whose task instance has succeeded against the job's limits
    /// for as long as the job lives, and unlocks the quota.
    ///
    /// # Returns
    ///
    /// The prepared children, in report order, for the task to store.
    pub(super) fn commit(mut self) -> Vec<PreparedChild> {
        *self.quota_guard.committed_usage =
            *self.quota_guard.committed_usage + ChildJobUsage::of(&self.children);
        self.children
    }
}

/// # Returns
///
/// The cache error of `join_error`, the failure of the blocking task that decodes a report's
/// children:
///
/// * [`CacheError::ServiceStopping`] if the task was cancelled.
/// * [`InternalError::ChildDecodingPanicked`] if the task panicked.
fn decoding_join_error_to_cache_error(join_error: JoinError) -> CacheError {
    if join_error.is_cancelled() {
        CacheError::ServiceStopping
    } else {
        InternalError::ChildDecodingPanicked(join_error).into()
    }
}
