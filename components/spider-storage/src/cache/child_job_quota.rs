//! Success reports of a job's tasks, and the child job quota that their children count against.

use spider_core::types::io::TaskOutput;
use tokio::sync::Mutex;
use tokio::sync::MutexGuard;
use tokio::task::JoinError;

use crate::cache::aggregator::JobAggregators;
use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::error::ReportRejection;
use crate::cache::task::PreparedChild;
use crate::cache::tree::ChildJobUsage;
use crate::job_submission::ChildJobSubmission;
use crate::job_submission::JobSubmissionError;
use crate::job_submission::ValidatedJobSubmission;
use crate::limits::MAX_AGGREGATOR_MAPS_SIZE;
use crate::limits::MAX_CHILD_JOB_DECOMPRESSED_SIZE;
use crate::limits::MAX_CHILDREN_PER_JOB;
use crate::limits::MAX_JOB_CHILDREN_SIZE;
use crate::limits::MAX_REPORT_OUTPUTS_SIZE;
use crate::limits::MAX_TASK_CHILDREN_SIZE;

/// A success report of a task instance that is within the limits of one report.
pub struct CheckedSuccessReport {
    task_outputs: Vec<TaskOutput>,
    reported_children: ReportedChildren,

    /// Not checked yet, because the checks depend on the report's job. Empty if there are none.
    serialized_aggregator_updates: Vec<u8>,

    /// Not checked yet, apart from their size. Empty if there are none.
    serialized_aggregator_maps: Vec<u8>,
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
    /// ## Returned directly
    ///
    /// * [`ReportRejection::OutputsTooLarge`] if the outputs exceed [`MAX_REPORT_OUTPUTS_SIZE`].
    /// * [`ReportRejection::ChildTooLarge`] if a child exceeds `max_child_size`.
    /// * [`ReportRejection::ChildrenTooLarge`] if the children exceed [`MAX_TASK_CHILDREN_SIZE`].
    /// * [`ReportRejection::AggregatorMapsTooLarge`] if the aggregator maps exceed
    ///   [`MAX_AGGREGATOR_MAPS_SIZE`].
    ///
    /// # Panics
    ///
    /// Panics if an output's length doesn't fit in `u64`.
    pub fn create(
        task_outputs: Vec<TaskOutput>,
        children: Vec<ChildJobSubmission>,
        serialized_aggregator_updates: Vec<u8>,
        serialized_aggregator_maps: Vec<u8>,
        max_child_size: u64,
    ) -> Result<Self, ReportRejection> {
        if serialized_aggregator_maps.len() > MAX_AGGREGATOR_MAPS_SIZE {
            return Err(ReportRejection::AggregatorMapsTooLarge {
                size: serialized_aggregator_maps.len(),
                limit: MAX_AGGREGATOR_MAPS_SIZE,
            });
        }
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
        let children_size: u64 = children.iter().map(ChildJobSubmission::size).sum();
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
                    num_continuations: children
                        .iter()
                        .filter(|child| child.is_continuation)
                        .count(),
                    size: children_size,
                },
                children,
            },
            serialized_aggregator_updates,
            serialized_aggregator_maps,
        })
    }

    /// Consumes the report and returns its contents.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The report's task outputs.
    /// * The report's children.
    /// * The report's serialized aggregator updates.
    /// * The report's serialized aggregator maps.
    pub(super) fn into_parts(self) -> (Vec<TaskOutput>, ReportedChildren, Vec<u8>, Vec<u8>) {
        (
            self.task_outputs,
            self.reported_children,
            self.serialized_aggregator_updates,
            self.serialized_aggregator_maps,
        )
    }
}

/// The children that a [`CheckedSuccessReport`] submits, still compressed, with their usage.
pub(super) struct ReportedChildren {
    children: Vec<ChildJobSubmission>,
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
    /// The validated submission of each child, and whether the child is the continuation, in report
    /// order, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ValidatedJobSubmission::create_bounded`]'s errors, for the first invalid child, mapped
    ///   into [`ReportRejection::ChildDecompressedTooLarge`] if the child decompresses to more than
    ///   `max_decompressed_size` bytes, and into [`ReportRejection::InvalidChild`] otherwise.
    fn decode(
        self,
        max_decompressed_size: u64,
    ) -> Result<Vec<(ValidatedJobSubmission, bool)>, ReportRejection> {
        self.children
            .into_iter()
            .enumerate()
            .map(|(index, child)| {
                ValidatedJobSubmission::create_bounded(child.job, max_decompressed_size)
                    .map(|submission| (submission, child.is_continuation))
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
    applied_usage: Mutex<ChildJobUsage>,
}

impl ChildJobQuota {
    /// Waits for the job's reports with children that reached the lock before this one to end.
    ///
    /// # Returns
    ///
    /// The guard of the quota's lock.
    pub(super) async fn lock(&self) -> ChildJobQuotaGuard<'_> {
        ChildJobQuotaGuard {
            applied_usage: self.applied_usage.lock().await,
        }
    }
}

#[cfg(test)]
impl ChildJobQuota {
    /// # Returns
    ///
    /// The usage of the children of the job's succeeded tasks.
    ///
    /// # Panics
    ///
    /// Panics if the quota is locked.
    pub(super) fn applied_usage(&self) -> ChildJobUsage {
        *self
            .applied_usage
            .try_lock()
            .expect("the quota should be unlocked once its reports have ended")
    }

    /// Prepares `children` under the quota's lock, with no limit on the size of a child.
    ///
    /// # Returns
    ///
    /// The prepared children, which keep the quota locked, or `None` if there are no children.
    ///
    /// # Panics
    ///
    /// Panics if the children are over a child limit, or if a child is invalid.
    pub(super) async fn prepare_test_children(
        &self,
        children: Vec<ChildJobSubmission>,
    ) -> Option<PreparedChildren<'_>> {
        if children.is_empty() {
            return None;
        }
        let (_, reported_children, ..) =
            CheckedSuccessReport::create(
                Vec::new(),
                children,
                Vec::new(),
                Vec::new(),
                u64::MAX,
            )
                .expect("the report should be within the limits of one report")
                .into_parts();
        Some(
            self.lock()
                .await
                .prepare_children(reported_children)
                .await
                .expect("the children should be prepared"),
        )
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
    applied_usage: MutexGuard<'quota, ChildJobUsage>,
}

impl<'quota> ChildJobQuotaGuard<'quota> {
    /// Checks `reported_children` against the job's per-job child limits and its at most one
    /// continuation, then decodes and builds every child.
    ///
    /// # Returns
    ///
    /// The prepared children, which keep the quota locked, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`ReportRejection::JobChildrenTooLarge`], as [`CacheError::ReportRejected`], if the
    ///   children of the job's succeeded tasks leave no room for `reported_children`.
    /// * [`ReportRejection::SecondContinuation`], as [`CacheError::ReportRejected`], if the job
    ///   would have more than one continuation.
    /// * [`ReportRejection::StageResultOutsideContinuation`], as [`CacheError::ReportRejected`], if
    ///   a child that isn't the continuation reads the stage result.
    /// * [`tokio::task::JoinError`] if the blocking task that decodes the children fails, mapped
    ///   into [`CacheError::ServiceStopping`] if the runtime shuts down before the children are
    ///   decoded, and into [`InternalError::ChildDecodingPanicked`] if decoding the children
    ///   panics.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`ReportedChildren::decode`]'s errors.
    /// * [`PreparedChild::create`]'s errors.
    pub(super) async fn prepare_children(
        self,
        reported_children: ReportedChildren,
    ) -> Result<PreparedChildren<'quota>, CacheError> {
        let usage = *self.applied_usage + reported_children.usage;
        if !usage.is_within_job_limits() {
            return Err(ReportRejection::JobChildrenTooLarge {
                count: usage.count,
                size: usage.size,
                count_limit: MAX_CHILDREN_PER_JOB,
                size_limit: MAX_JOB_CHILDREN_SIZE,
            }
            .into());
        }
        if usage.num_continuations > 1 {
            return Err(ReportRejection::SecondContinuation.into());
        }
        let validated_submissions = tokio::task::spawn_blocking(move || {
            reported_children.decode(MAX_CHILD_JOB_DECOMPRESSED_SIZE)
        })
        .await
        .map_err(decoding_join_error_to_cache_error)??;
        if let Some(index) =
            validated_submissions
                .iter()
                .position(|(validated_submission, is_continuation)| {
                    !is_continuation && validated_submission.task_graph().reads_stage_result()
                })
        {
            return Err(ReportRejection::StageResultOutsideContinuation { index }.into());
        }
        let mut children = Vec::with_capacity(validated_submissions.len());
        for (validated_submission, is_continuation) in validated_submissions {
            // Building a child is CPU-bound and its awaits complete immediately, so without this
            // yield, a report of many children would hold its runtime worker until all are built.
            tokio::task::yield_now().await;
            let prepared_child_future = Box::pin(PreparedChild::create(
                validated_submission,
                is_continuation,
            ));
            children.push(prepared_child_future.await?);
        }
        Ok(PreparedChildren {
            quota_guard: self,
            children,
            usage_after_apply: usage,
        })
    }
}

/// The children that a success report prepared within its job's per-job child limits, with the lock
/// of the job's [`ChildJobQuota`] and the usage of the job's children once they're applied.
///
/// Dropping the prepared children unlocks the quota with nothing counted.
///
/// # Type Parameters
///
/// * `'quota` - The lifetime of the locked quota.
#[must_use = "dropping the prepared children unlocks the quota without applying them"]
pub(super) struct PreparedChildren<'quota> {
    quota_guard: ChildJobQuotaGuard<'quota>,
    children: Vec<PreparedChild>,
    usage_after_apply: ChildJobUsage,
}

impl PreparedChildren<'_> {
    /// Checks the aggregator IDs and the aggregator connections of the children against
    /// `aggregators`, those of the job that submits them, in report order.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::check_child`]'s errors, as [`ReportRejection::InvalidChild`], for the
    ///   first child whose aggregators aren't numbered after those of the job.
    /// * [`JobAggregators::check_connections`]'s errors, as [`ReportRejection::InvalidChild`].
    pub(super) fn check_aggregator_ids(
        &self,
        aggregators: &JobAggregators,
    ) -> Result<(), ReportRejection> {
        for (index, child) in self.children.iter().enumerate() {
            aggregators
                .check_child(child.first_aggregator_id(), child.aggregators())
                .and_then(|()| aggregators.check_connections(child.connected_aggregators()))
                .map_err(|source| ReportRejection::InvalidChild { index, source })?;
        }
        Ok(())
    }

    /// Applies the children of a report whose task instance has succeeded: counts them against the
    /// job's limits for as long as the job lives, and unlocks the quota.
    ///
    /// # Returns
    ///
    /// The prepared children, in report order, for the task to store.
    pub(super) fn apply(mut self) -> Vec<PreparedChild> {
        *self.quota_guard.applied_usage = self.usage_after_apply;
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use spider_core::compression::decode_zstd_bytes;
    use spider_core::compression::encode_zstd_bytes;
    use spider_core::task::TaskDescriptor;
    use spider_core::task::TaskGraph;
    use spider_core::task::TdlContext;
    use spider_core::types::io::TaskGraphInputBuilder;

    use super::*;
    use crate::job_submission::CompressedJobSubmission;
    use crate::job_submission::compress_job_inputs;
    use crate::job_submission::compress_task_graph;
    use crate::state::test_utils::create_test_child_submission;
    use crate::state::test_utils::create_test_child_submissions;
    use crate::state::test_utils::create_test_child_task_graph;
    use crate::state::test_utils::create_test_task_graph;

    /// # Returns
    ///
    /// A report of task outputs of `output_sizes` and children of `child_sizes`, checked against a
    /// limit of `max_child_size` per child.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`CheckedSuccessReport::create`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if a size doesn't fit in `usize`.
    fn checked_report(
        output_sizes: &[u64],
        child_sizes: &[u64],
        max_child_size: u64,
    ) -> Result<CheckedSuccessReport, ReportRejection> {
        let bytes = |size: u64| {
            vec![0u8; usize::try_from(size).expect("a test size should fit in `usize`")]
        };
        CheckedSuccessReport::create(
            output_sizes.iter().copied().map(bytes).collect(),
            child_sizes
                .iter()
                .map(|size| {
                    CompressedJobSubmission {
                        compressed_serialized_task_graph: bytes(*size),
                        compressed_serialized_job_inputs: Vec::new(),
                    }
                    .into()
                })
                .collect(),
            Vec::new(),
            Vec::new(),
            max_child_size,
        )
    }

    #[test]
    fn a_report_within_the_limits_of_one_report_is_checked_with_its_children_in_order()
    -> anyhow::Result<()> {
        const MAX_CHILD_SIZE: u64 = 64;

        for (output_sizes, child_sizes, max_child_size) in [
            (
                vec![MAX_REPORT_OUTPUTS_SIZE - 1, 1],
                Vec::new(),
                MAX_CHILD_SIZE,
            ),
            (Vec::new(), vec![1, MAX_CHILD_SIZE], MAX_CHILD_SIZE),
            (Vec::new(), vec![MAX_TASK_CHILDREN_SIZE - 1, 1], u64::MAX),
        ] {
            let (task_outputs, reported_children, ..) =
                checked_report(&output_sizes, &child_sizes, max_child_size)?.into_parts();
            assert_eq!(
                task_outputs
                    .iter()
                    .map(|output| u64::try_from(output.len()))
                    .collect::<Result<Vec<_>, _>>()?,
                output_sizes
            );
            assert_eq!(
                reported_children.usage,
                ChildJobUsage {
                    count: child_sizes.len(),
                    num_continuations: 0,
                    size: child_sizes.iter().sum(),
                }
            );
            assert_eq!(
                reported_children
                    .children
                    .iter()
                    .map(ChildJobSubmission::size)
                    .collect::<Vec<_>>(),
                child_sizes
            );
        }
        Ok(())
    }

    #[test]
    fn a_report_one_byte_over_a_limit_of_one_report_is_rejected() {
        const MAX_CHILD_SIZE: u64 = 64;

        let result = checked_report(&[MAX_REPORT_OUTPUTS_SIZE, 1], &[], MAX_CHILD_SIZE);
        assert!(
            matches!(
                result,
                Err(ReportRejection::OutputsTooLarge { size, limit: MAX_REPORT_OUTPUTS_SIZE })
                    if size == MAX_REPORT_OUTPUTS_SIZE + 1
            ),
            "outputs one byte over the limit gave {:?}",
            result.err()
        );

        let result = checked_report(&[], &[1, MAX_CHILD_SIZE + 1], MAX_CHILD_SIZE);
        assert!(
            matches!(
                result,
                Err(ReportRejection::ChildTooLarge { index: 1, size, limit: MAX_CHILD_SIZE })
                    if size == MAX_CHILD_SIZE + 1
            ),
            "a child one byte over the limit gave {:?}",
            result.err()
        );

        let result = checked_report(&[], &[MAX_TASK_CHILDREN_SIZE, 1], u64::MAX);
        assert!(
            matches!(
                result,
                Err(ReportRejection::ChildrenTooLarge { size, limit: MAX_TASK_CHILDREN_SIZE })
                    if size == MAX_TASK_CHILDREN_SIZE + 1
            ),
            "children one byte over the limit gave {:?}",
            result.err()
        );
    }

    /// # Returns
    ///
    /// The [`ReportedChildren`] of a report with `children`.
    ///
    /// # Panics
    ///
    /// Panics if the report is over a limit of one report.
    fn reported_children(children: Vec<ChildJobSubmission>) -> ReportedChildren {
        let (_, reported_children, ..) =
            CheckedSuccessReport::create(
                Vec::new(),
                children,
                Vec::new(),
                Vec::new(),
                u64::MAX,
            )
                .expect("the report should be within the limits of one report")
                .into_parts();
        reported_children
    }

    #[tokio::test]
    async fn a_failed_decoding_task_maps_to_the_cache_error_of_its_failure() -> anyhow::Result<()> {
        const JOIN_TIMEOUT: Duration = Duration::from_secs(10);

        type IsExpected = fn(&CacheError) -> bool;

        let mut cancelled_task = tokio::spawn(std::future::pending::<()>());
        cancelled_task.abort();
        let mut panicked_task = tokio::spawn(async { panic!("decoding panicked") });
        let cases: [(_, IsExpected); 2] = [
            (&mut cancelled_task, |cache_error| {
                matches!(cache_error, CacheError::ServiceStopping)
            }),
            (&mut panicked_task, |cache_error| {
                matches!(
                    cache_error,
                    CacheError::Internal(InternalError::ChildDecodingPanicked(join_error))
                        if join_error.is_panic()
                )
            }),
        ];
        for (task, is_expected) in cases {
            let join_error = tokio::time::timeout(JOIN_TIMEOUT, task)
                .await?
                .expect_err("the task should fail");
            let cache_error = decoding_join_error_to_cache_error(join_error);
            assert!(
                is_expected(&cache_error),
                "the task's failure gave {cache_error:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_child_with_wrong_aggregator_ids_is_reported_by_its_index() -> anyhow::Result<()> {
        let mut invalid_child = create_test_child_submission(0);
        invalid_child.job.compressed_serialized_task_graph =
            compress_task_graph(&create_test_child_task_graph(1, &[]));
        let quota = ChildJobQuota::default();
        let result = quota
            .lock()
            .await
            .prepare_children(reported_children(vec![
                create_test_child_submission(0),
                invalid_child,
            ]))
            .await?
            .check_aggregator_ids(&JobAggregators::default());
        assert!(
            matches!(
                result,
                Err(ReportRejection::InvalidChild {
                    index: 1,
                    source: JobSubmissionError::InvalidFirstAggregatorId { .. },
                })
            ),
            "unexpected result {result:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_job_has_one_continuation_over_all_its_reports_and_only_that_reads_the_stage_result()
    -> anyhow::Result<()> {
        let child = || create_test_child_submission(0);
        let continuation = || ChildJobSubmission {
            is_continuation: true,
            ..child()
        };
        let reader = |is_continuation| {
            let mut graph = TaskGraph::default();
            graph
                .insert_task(TaskDescriptor {
                    tdl_context: TdlContext {
                        package: "package".to_owned(),
                        task_func: "task".to_owned(),
                    },
                    execution_policy: None,
                    inputs: vec![graph.stage_result()],
                    outputs: Vec::new(),
                    input_sources: None,
                    wait_for: Vec::new(),
                })
                .expect("the task should be valid");
            ChildJobSubmission {
                job: CompressedJobSubmission {
                    compressed_serialized_task_graph: compress_task_graph(&graph),
                    compressed_serialized_job_inputs: compress_job_inputs(
                        &TaskGraphInputBuilder::new().build(),
                    ),
                },
                is_continuation,
            }
        };
        let second = || Some(ReportRejection::SecondContinuation.to_string());
        let outside =
            |index| Some(ReportRejection::StageResultOutsideContinuation { index }.to_string());
        for (applied, reported, expected_error) in [
            (None, vec![continuation(), continuation()], second()),
            (Some(continuation()), vec![continuation()], second()),
            (None, vec![child(), continuation()], None),
            (Some(child()), vec![continuation()], None),
            (Some(continuation()), vec![child()], None),
            (None, vec![child(), reader(true)], None),
            (None, vec![reader(true)], None),
            (None, vec![reader(false)], outside(0)),
            (None, vec![continuation(), child(), reader(false)], outside(2)),
        ] {
            let what = format!("{applied:?}, then {reported:?}");
            let quota = ChildJobQuota::default();
            if let Some(applied) = applied {
                let prepared = quota
                    .lock()
                    .await
                    .prepare_children(reported_children(vec![applied.clone()]))
                    .await?;
                assert_eq!(
                    prepared.apply()[0].is_continuation(),
                    applied.is_continuation
                );
            }
            let usage = quota.applied_usage();
            let result = quota
                .lock()
                .await
                .prepare_children(reported_children(reported))
                .await
                .map(drop);
            let error = match result {
                Ok(()) => None,
                Err(CacheError::ReportRejected(rejection)) => Some(rejection.to_string()),
                Err(error) => panic!("{what}: {error:?}"),
            };
            assert_eq!(error, expected_error, "{what}");
            assert_eq!(quota.applied_usage(), usage);
        }
        Ok(())
    }

    #[test]
    fn a_report_is_accepted_up_to_the_limit_of_its_maps() {
        let create = |size: usize| {
            CheckedSuccessReport::create(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![0; size],
                u64::MAX,
            )
        };
        assert!(create(MAX_AGGREGATOR_MAPS_SIZE).is_ok());
        assert!(matches!(
            create(MAX_AGGREGATOR_MAPS_SIZE + 1),
            Err(ReportRejection::AggregatorMapsTooLarge { .. })
        ));
    }

    #[tokio::test]
    async fn only_applied_children_count_against_the_job_limits() -> anyhow::Result<()> {
        let child_size = create_test_child_submission(0).size();
        let quota = ChildJobQuota::default();

        drop(
            quota
                .lock()
                .await
                .prepare_children(reported_children(create_test_child_submissions(2)))
                .await?,
        );
        let result = quota
            .lock()
            .await
            .prepare_children(reported_children(vec![
                create_test_child_submission(0),
                CompressedJobSubmission {
                    compressed_serialized_task_graph: vec![0],
                    compressed_serialized_job_inputs: Vec::new(),
                }
                .into(),
            ]))
            .await
            .map(drop);
        assert!(
            matches!(
                result,
                Err(CacheError::ReportRejected(ReportRejection::InvalidChild {
                    index: 1,
                    source: JobSubmissionError::TaskGraphDeserialization(_),
                }))
            ),
            "an invalid child gave {:?}",
            result.err()
        );
        assert_eq!(quota.applied_usage(), ChildJobUsage::default());

        let applied_children = quota
            .lock()
            .await
            .prepare_children(reported_children(create_test_child_submissions(2)))
            .await?
            .apply();
        assert_eq!(applied_children.len(), 2);
        assert_eq!(
            quota.applied_usage(),
            ChildJobUsage {
                count: 2,
                num_continuations: 0,
                size: 2 * child_size,
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn the_prepared_children_keep_the_quota_locked_until_they_are_dropped()
    -> anyhow::Result<()> {
        let quota = ChildJobQuota::default();

        let prepared_children = quota
            .lock()
            .await
            .prepare_children(reported_children(create_test_child_submissions(2)))
            .await?;
        assert!(
            quota.applied_usage.try_lock().is_err(),
            "the prepared children should keep the quota locked"
        );

        drop(prepared_children);
        assert_eq!(quota.applied_usage(), ChildJobUsage::default());
        Ok(())
    }

    #[tokio::test]
    async fn children_over_a_job_limit_with_the_applied_ones_are_rejected() -> anyhow::Result<()> {
        let child_size = create_test_child_submission(0).size();
        for applied_usage in [
            ChildJobUsage {
                count: MAX_CHILDREN_PER_JOB - 1,
                size: 0,
                num_continuations: 0,
            },
            ChildJobUsage {
                count: 0,
                num_continuations: 0,
                size: MAX_JOB_CHILDREN_SIZE - child_size,
            },
        ] {
            let quota = ChildJobQuota {
                applied_usage: Mutex::new(applied_usage),
            };
            let result = quota
                .lock()
                .await
                .prepare_children(reported_children(create_test_child_submissions(2)))
                .await
                .map(drop);
            let over_limits = applied_usage
                + ChildJobUsage {
                    count: 2,
                    num_continuations: 0,
                    size: 2 * child_size,
                };
            assert!(
                matches!(
                    result,
                    Err(CacheError::ReportRejected(ReportRejection::JobChildrenTooLarge {
                        count,
                        size,
                        count_limit: MAX_CHILDREN_PER_JOB,
                        size_limit: MAX_JOB_CHILDREN_SIZE,
                    })) if count == over_limits.count && size == over_limits.size
                ),
                "children over a limit gave {:?}",
                result.err()
            );
            assert_eq!(quota.applied_usage(), applied_usage);

            drop(
                quota
                    .lock()
                    .await
                    .prepare_children(reported_children(create_test_child_submissions(1)))
                    .await?
                    .apply(),
            );
            assert_eq!(
                quota.applied_usage(),
                applied_usage
                    + ChildJobUsage {
                        count: 1,
                        num_continuations: 0,
                        size: child_size,
                    }
            );
        }
        Ok(())
    }

    /// # Returns
    ///
    /// The submission of a child job with [`create_test_task_graph`]'s task graph and one input,
    /// whose task graph and job inputs decompress to `decompressed_size` bytes together.
    ///
    /// # Panics
    ///
    /// Panics if:
    ///
    /// * `decompressed_size` is too small for the task graph and the framing of its input.
    /// * A size doesn't fit in `usize` or `u64`.
    /// * Appending the task input fails.
    /// * The decompression fails.
    /// * The task graph and job inputs don't decompress to `decompressed_size` bytes.
    fn child_decompressing_to(decompressed_size: u64) -> ChildJobSubmission {
        let decoded_size = |compressed: &[u8]| {
            u64::try_from(
                decode_zstd_bytes(compressed)
                    .expect("the decompression should succeed")
                    .len(),
            )
            .expect("`usize` should fit in `u64`")
        };
        let job_inputs_of_size = |input_size: u64| {
            let mut builder = TaskGraphInputBuilder::new();
            builder
                .append_task_input(
                    "a".repeat(
                        usize::try_from(input_size).expect("a test size should fit in `usize`"),
                    )
                    .as_str(),
                )
                .expect("task input appending should succeed");
            compress_job_inputs(&builder.build())
        };

        let compressed_serialized_task_graph = compress_task_graph(&create_test_task_graph());
        let job_inputs_size = decompressed_size
            .checked_sub(decoded_size(&compressed_serialized_task_graph))
            .expect("the size should cover the task graph");
        let framing_size = decoded_size(&job_inputs_of_size(job_inputs_size)) - job_inputs_size;
        let compressed_serialized_job_inputs = job_inputs_of_size(
            job_inputs_size
                .checked_sub(framing_size)
                .expect("the size should cover the framing of the input"),
        );
        assert_eq!(
            decoded_size(&compressed_serialized_task_graph)
                + decoded_size(&compressed_serialized_job_inputs),
            decompressed_size
        );
        CompressedJobSubmission {
            compressed_serialized_task_graph,
            compressed_serialized_job_inputs,
        }
        .into()
    }

    #[test]
    fn a_child_decompressing_to_the_limit_is_accepted_whatever_its_siblings_decompress_to()
    -> anyhow::Result<()> {
        const MAX_DECOMPRESSED_SIZE: u64 = 16 * 1024;

        let child = child_decompressing_to(MAX_DECOMPRESSED_SIZE);
        let validated_submissions =
            reported_children(vec![child.clone(), child.clone()]).decode(MAX_DECOMPRESSED_SIZE)?;
        assert_eq!(validated_submissions.len(), 2);

        let result = reported_children(vec![
            child,
            child_decompressing_to(MAX_DECOMPRESSED_SIZE + 1),
        ])
        .decode(MAX_DECOMPRESSED_SIZE)
        .map(drop);
        assert!(
            matches!(
                result,
                Err(ReportRejection::ChildDecompressedTooLarge {
                    index: 1,
                    limit: MAX_DECOMPRESSED_SIZE,
                })
            ),
            "a child decompressing to one byte over the limit gave {:?}",
            result.err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_child_is_checked_against_the_decompressed_size_limit_whatever_the_job_applied()
    -> anyhow::Result<()> {
        let child_size = create_test_child_submission(0).size();
        let quota = ChildJobQuota::default();
        drop(
            quota
                .lock()
                .await
                .prepare_children(reported_children(create_test_child_submissions(1)))
                .await?
                .apply(),
        );

        let compressed_serialized_task_graph =
            encode_zstd_bytes(&vec![
                0;
                usize::try_from(MAX_CHILD_JOB_DECOMPRESSED_SIZE + 1)?
            ])?;
        let result = quota
            .lock()
            .await
            .prepare_children(reported_children(vec![
                create_test_child_submission(0),
                CompressedJobSubmission {
                    compressed_serialized_task_graph,
                    compressed_serialized_job_inputs: Vec::new(),
                }
                .into(),
            ]))
            .await
            .map(drop);
        assert!(
            matches!(
                result,
                Err(CacheError::ReportRejected(
                    ReportRejection::ChildDecompressedTooLarge {
                        index: 1,
                        limit: MAX_CHILD_JOB_DECOMPRESSED_SIZE,
                    }
                ))
            ),
            "a child decompressing to one byte over the limit gave {:?}",
            result.err()
        );
        assert_eq!(
            quota.applied_usage(),
            ChildJobUsage {
                count: 1,
                num_continuations: 0,
                size: child_size,
            }
        );
        Ok(())
    }
}
