//! Success reports of a job's tasks, and the child job quota that their children reserve room in.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;

use spider_core::types::id::TaskInstanceId;
use spider_core::types::io::TaskOutput;
use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;

use crate::cache::error::InternalError;
use crate::cache::error::ReportRejection;
use crate::cache::tree::ChildJobUsage;
use crate::job_submission::CompressedJobSubmission;
use crate::limits::MAX_REPORT_CHILDREN_SIZE;
use crate::limits::MAX_REPORT_OUTPUTS_SIZE;

/// A success report of a task instance that is within the limits of one report.
pub struct CheckedReport {
    task_outputs: Vec<TaskOutput>,
    checked_children: CheckedChildren,
}

impl CheckedReport {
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
    /// * [`ReportRejection::ChildrenTooLarge`] if the children exceed [`MAX_REPORT_CHILDREN_SIZE`].
    ///
    /// # Panics
    ///
    /// Panics if the length of a task output doesn't fit in `u64`.
    pub fn create(
        task_outputs: Vec<TaskOutput>,
        children: Vec<CompressedJobSubmission>,
        max_child_size: u64,
    ) -> Result<Self, ReportRejection> {
        let outputs_size: u64 = task_outputs
            .iter()
            .map(|output| u64::try_from(output.len()).expect("`usize` always fits in `u64`"))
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
        if children_size > MAX_REPORT_CHILDREN_SIZE {
            return Err(ReportRejection::ChildrenTooLarge {
                size: children_size,
                limit: MAX_REPORT_CHILDREN_SIZE,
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

/// The children of a [`CheckedReport`], with their usage.
pub(super) struct CheckedChildren {
    children: Vec<CompressedJobSubmission>,
    usage: ChildJobUsage,
}

impl CheckedChildren {
    /// # Returns
    ///
    /// The usage of the children.
    pub(super) const fn usage(&self) -> ChildJobUsage {
        self.usage
    }

    /// # Returns
    ///
    /// Whether the report has no children.
    pub(super) const fn is_empty(&self) -> bool {
        self.children.is_empty()
    }

    /// # Returns
    ///
    /// The children, in report order.
    pub(super) fn into_children(self) -> Vec<CompressedJobSubmission> {
        self.children
    }
}

/// The child job quota of one job, which counts the job's children against its per-job child
/// limits: the children of its succeeded tasks, and the children of its success reports in flight.
///
/// A success report with children reserves room for them before it builds them, and commits the
/// reservation once its task instance succeeds:
///
/// * Only the children of succeeded tasks can make a report fail its task instance.
/// * A report that only the reports in flight leave no room for waits until one of them ends.
/// * A copy of a report in flight is turned away.
///
/// The quota isn't fair: a report that arrives later may take the room that a waiting report waits
/// for. A waiting report is delayed by the reports in flight, never failed by them.
#[derive(Default)]
pub(super) struct ChildJobQuota {
    state: Mutex<QuotaState>,
    released: Arc<Notify>,
}

impl ChildJobQuota {
    /// Reserves room for `children_usage`, the children of a success report of the task instance
    /// `task_instance_id`.
    ///
    /// # Returns
    ///
    /// * [`Reservation::InFlight`] if a copy of the report holds a reservation.
    /// * [`Reservation::OverLimits`] if the children of the job's succeeded tasks leave no room for
    ///   the report's.
    /// * [`Reservation::Wait`] if only the reports in flight leave no room for the report's
    ///   children.
    /// * [`Reservation::Reserved`] otherwise.
    pub(super) fn reserve(
        self: &Arc<Self>,
        task_instance_id: TaskInstanceId,
        children_usage: ChildJobUsage,
    ) -> Reservation {
        let mut state = self.lock();
        if state.in_flight.contains_key(&task_instance_id) {
            return Reservation::InFlight;
        }
        let committed_usage = state.committed + children_usage;
        if !committed_usage.is_within_job_limits() {
            return Reservation::OverLimits(committed_usage);
        }
        if !(committed_usage + state.in_flight_total).is_within_job_limits() {
            let mut notified = Box::pin(Arc::clone(&self.released).notified_owned());
            notified.as_mut().enable();
            drop(state);
            return Reservation::Wait(RoomWait { notified });
        }
        let reservation_id = state.next_reservation_id;
        state.next_reservation_id = ReservationId {
            value: reservation_id.value.wrapping_add(1),
        };
        state.in_flight.insert(
            task_instance_id,
            InFlightReport {
                reservation_id,
                children_usage,
            },
        );
        state.in_flight_total = state.in_flight_total + children_usage;
        state.debug_assert_invariant();
        drop(state);
        Reservation::Reserved(ChildJobReservation {
            child_job_quota: Some(Arc::clone(self)),
            task_instance_id,
            reservation_id,
            children_usage,
        })
    }

    /// Releases the reservation of the report of the task instance `task_instance_id`, if any,
    /// whose instance has left its task's instance pool.
    pub(super) fn release(&self, task_instance_id: TaskInstanceId) {
        let mut state = self.lock();
        if state.release(task_instance_id) {
            self.released.notify_waiters();
        }
        drop(state);
    }

    /// Releases the reservation `reservation_id` of the report of the task instance
    /// `task_instance_id`, if the quota still holds it.
    fn release_reservation(&self, task_instance_id: TaskInstanceId, reservation_id: ReservationId) {
        let mut state = self.lock();
        if state.release_reservation(task_instance_id, reservation_id) {
            self.released.notify_waiters();
        }
        drop(state);
    }

    fn lock(&self) -> MutexGuard<'_, QuotaState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The outcome of [`ChildJobQuota::reserve`].
pub(super) enum Reservation {
    /// The report holds room for its children.
    Reserved(ChildJobReservation),

    /// A copy of the report holds a reservation, so the report is stale.
    InFlight,

    /// The children of the job's succeeded tasks leave no room for the report's, which would bring
    /// the job's children to this usage.
    OverLimits(ChildJobUsage),

    /// Only the reports in flight leave no room for the report's children, so the report waits for
    /// one of them to end, then tries again.
    Wait(RoomWait),
}

/// The room that a success report's reservation holds for its children in its job's child job
/// quota.
///
/// Dropping the reservation releases the room.
#[must_use = "dropping the reservation releases the room for the report's children"]
pub(super) struct ChildJobReservation {
    child_job_quota: Option<Arc<ChildJobQuota>>,
    task_instance_id: TaskInstanceId,
    reservation_id: ReservationId,
    children_usage: ChildJobUsage,
}

impl ChildJobReservation {
    /// # Returns
    ///
    /// The ID of the task instance whose report holds the reservation.
    pub(super) const fn task_instance_id(&self) -> TaskInstanceId {
        self.task_instance_id
    }

    /// Commits the reservation of a report whose task instance has succeeded, so that its children
    /// count against the job's limits for as long as the job lives.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// * [`InternalError::ChildJobReservationLost`] if the quota no longer holds the reservation.
    ///
    /// # Panics
    ///
    /// Panics if the reservation no longer refers to its quota.
    pub(super) fn commit(mut self) -> Result<(), InternalError> {
        let child_job_quota = self
            .child_job_quota
            .take()
            .expect("a reservation should hold its quota until it is committed or dropped");
        let mut state = child_job_quota.lock();
        if !state.release_reservation(self.task_instance_id, self.reservation_id) {
            return Err(InternalError::ChildJobReservationLost(
                self.task_instance_id,
            ));
        }
        state.committed = state.committed + self.children_usage;
        state.debug_assert_invariant();
        child_job_quota.released.notify_waiters();
        drop(state);
        Ok(())
    }
}

impl Drop for ChildJobReservation {
    fn drop(&mut self) {
        if let Some(child_job_quota) = self.child_job_quota.take() {
            child_job_quota.release_reservation(self.task_instance_id, self.reservation_id);
        }
    }
}

/// A wait of a success report for the reports in flight in its job's child job quota to end.
#[must_use = "a report that doesn't wait for room should not try to reserve again"]
pub(super) struct RoomWait {
    notified: Pin<Box<OwnedNotified>>,
}

impl RoomWait {
    /// Waits until a report in flight in the quota ends, by releasing or committing its
    /// reservation, after the reservation attempt that returned this wait.
    pub(super) async fn wait(self) {
        self.notified.await;
    }
}

/// The identity of one reservation in a job's child job quota, which no other reservation of the
/// quota shares while it is in flight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReservationId {
    value: u64,
}

/// A success report in flight in a job's child job quota.
struct InFlightReport {
    reservation_id: ReservationId,
    children_usage: ChildJobUsage,
}

#[derive(Default)]
struct QuotaState {
    committed: ChildJobUsage,
    in_flight: HashMap<TaskInstanceId, InFlightReport>,
    in_flight_total: ChildJobUsage,
    next_reservation_id: ReservationId,
}

impl QuotaState {
    /// Removes the reservation of the report of the task instance `task_instance_id`, if any, from
    /// the reports in flight.
    ///
    /// # Returns
    ///
    /// Whether the quota held a reservation of the report.
    fn release(&mut self, task_instance_id: TaskInstanceId) -> bool {
        let Some(in_flight_report) = self.in_flight.remove(&task_instance_id) else {
            return false;
        };
        self.in_flight_total = self.in_flight_total - in_flight_report.children_usage;
        self.debug_assert_invariant();
        true
    }

    /// Removes the reservation `reservation_id` of the report of the task instance
    /// `task_instance_id` from the reports in flight, if the quota still holds it.
    ///
    /// # Returns
    ///
    /// Whether the quota held the reservation.
    fn release_reservation(
        &mut self,
        task_instance_id: TaskInstanceId,
        reservation_id: ReservationId,
    ) -> bool {
        let is_held = self
            .in_flight
            .get(&task_instance_id)
            .is_some_and(|in_flight_report| in_flight_report.reservation_id == reservation_id);
        is_held && self.release(task_instance_id)
    }

    /// Asserts, in debug builds, that the job's committed and in-flight children stay within the
    /// limits of one job, and that the in-flight total is the sum of the reports in flight.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if either assertion fails.
    fn debug_assert_invariant(&self) {
        debug_assert!(
            (self.committed + self.in_flight_total).is_within_job_limits(),
            "the job's committed and in-flight children should stay within the limits of one job"
        );
        debug_assert_eq!(
            self.in_flight_total,
            self.in_flight
                .values()
                .fold(ChildJobUsage::default(), |total, in_flight_report| {
                    total + in_flight_report.children_usage
                }),
            "the in-flight total should be the sum of the reports in flight"
        );
    }
}
