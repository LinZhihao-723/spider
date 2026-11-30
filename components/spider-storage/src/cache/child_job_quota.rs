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
    checked_children: CheckedChildren,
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
            checked_children: CheckedChildren {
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
    /// * The report's checked children.
    pub(super) fn into_parts(self) -> (Vec<TaskOutput>, CheckedChildren) {
        (self.task_outputs, self.checked_children)
    }
}

/// The children of a [`CheckedSuccessReport`], with their usage.
pub(super) struct CheckedChildren {
    children: Vec<CompressedJobSubmission>,
    usage: ChildJobUsage,
}

impl CheckedChildren {
    /// # Returns
    ///
    /// Whether the report has no children.
    pub(super) const fn is_empty(&self) -> bool {
        self.children.is_empty()
    }

    /// Decodes and validates the children in report order, stopping at the first invalid child.
    ///
    /// Each child's task graph and job inputs may decompress to at most `max_decompressed_size`
    /// bytes, whatever the other children decompress to.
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
    fn validate(
        self,
        max_decompressed_size: u64,
    ) -> Result<Vec<ValidatedJobSubmission>, ReportRejection> {
        let mut validated_submissions = Vec::with_capacity(self.children.len());
        for (index, child) in self.children.into_iter().enumerate() {
            let CompressedJobSubmission {
                compressed_serialized_task_graph,
                compressed_serialized_job_inputs,
            } = child;
            let validated_submission = ValidatedJobSubmission::create_bounded(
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
            })?;
            validated_submissions.push(validated_submission);
        }
        Ok(validated_submissions)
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
/// * Waiting reports proceed in arrival order.
///
/// A report without children never takes the lock.
#[derive(Default)]
pub(super) struct ChildJobQuota {
    committed_usage: Mutex<ChildJobUsage>,
}

impl ChildJobQuota {
    /// Waits for the job's other reports with children that arrived earlier to end.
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
    /// Checks `checked_children` against the job's per-job child limits, then decodes, validates
    /// and builds every child.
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
    ///   leave no room for `checked_children`.
    /// * [`CacheError::ServiceStopping`] if the runtime shuts down before the children are
    ///   validated.
    /// * [`InternalError::ChildValidationPanicked`] if validating the children panics.
    /// * Forwards [`CheckedChildren::validate`]'s return values on failure.
    /// * Forwards [`PreparedChild::create`]'s return values on failure.
    pub(super) async fn prepare_children(
        self,
        checked_children: CheckedChildren,
    ) -> Result<PreparedChildren<'quota>, CacheError> {
        let usage = *self.committed_usage + checked_children.usage;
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
            checked_children.validate(MAX_CHILD_JOB_DECOMPRESSED_SIZE)
        })
        .await
        .map_err(validation_join_error_to_cache_error)??;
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
/// The cache error of `join_error`, the failure of the blocking task that validates a report's
/// children:
///
/// * [`CacheError::ServiceStopping`] if the task was cancelled.
/// * [`InternalError::ChildValidationPanicked`] if the task panicked.
fn validation_join_error_to_cache_error(join_error: JoinError) -> CacheError {
    if join_error.is_cancelled() {
        CacheError::ServiceStopping
    } else {
        InternalError::ChildValidationPanicked(join_error).into()
    }
}
