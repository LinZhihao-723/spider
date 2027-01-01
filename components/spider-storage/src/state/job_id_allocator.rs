//! The allocator of job IDs: every job ID of a storage service comes from it, out of ranges that it
//! reserves ahead of time in the database.

use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::time::Duration;

use serde::Deserialize;
use spider_core::types::id::JobId;
use spider_utils::shutdown::ShutdownHandle;
use tokio::sync::watch;
use tokio_util::task::TaskTracker;

use crate::cache::error::InternalError;
use crate::db::DbError;
use crate::db::JobIdRange;
use crate::db::JobIdRangeReservation;
use crate::db::JobIdReservationError;
use crate::limits::MAX_CHILDREN_PER_JOB;
use crate::test_hooks::HookContext;
use crate::test_hooks::HookPoint;
use crate::test_hooks::TestHooks;

/// The configuration of a [`JobIdAllocator`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(try_from = "UncheckedJobIdAllocatorConfig")]
pub struct JobIdAllocatorConfig {
    range_size: NonZeroU64,
    refill_threshold: NonZeroU64,
    reservation_timeout: Duration,
}

impl JobIdAllocatorConfig {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The configuration of an allocator that reserves `range_size` IDs at a time, reserves the
    /// next range in the background once fewer than `refill_threshold` IDs are left, and abandons a
    /// reservation that takes longer than `reservation_timeout`, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::JobIdAllocatorInvalidConfig`] if:
    ///   * `range_size` is smaller than [`MAX_CHILDREN_PER_JOB`].
    ///   * `refill_threshold` is zero or larger than `range_size`.
    ///   * `reservation_timeout` is zero.
    pub fn new(
        range_size: u64,
        refill_threshold: u64,
        reservation_timeout: Duration,
    ) -> Result<Self, InternalError> {
        let range_size = NonZeroU64::new(range_size)
            .filter(|range_size| {
                u64::try_from(MAX_CHILDREN_PER_JOB)
                    .is_ok_and(|max_children| range_size.get() >= max_children)
            })
            .ok_or(InternalError::JobIdAllocatorInvalidConfig(
                "range_size must be at least the maximum number of children of a job",
            ))?;
        let refill_threshold = NonZeroU64::new(refill_threshold)
            .filter(|refill_threshold| *refill_threshold <= range_size)
            .ok_or(InternalError::JobIdAllocatorInvalidConfig(
                "refill_threshold must be greater than zero and at most range_size",
            ))?;
        if reservation_timeout.is_zero() {
            return Err(InternalError::JobIdAllocatorInvalidConfig(
                "reservation_timeout_ms must be greater than zero",
            ));
        }
        Ok(Self {
            range_size,
            refill_threshold,
            reservation_timeout,
        })
    }
}

impl Default for JobIdAllocatorConfig {
    fn default() -> Self {
        let UncheckedJobIdAllocatorConfig {
            range_size,
            refill_threshold,
            reservation_timeout_ms,
        } = UncheckedJobIdAllocatorConfig::default();
        Self::new(
            range_size,
            refill_threshold,
            Duration::from_millis(reservation_timeout_ms),
        )
        .expect("the default job ID allocator configuration should be valid")
    }
}

impl TryFrom<UncheckedJobIdAllocatorConfig> for JobIdAllocatorConfig {
    type Error = InternalError;

    fn try_from(config: UncheckedJobIdAllocatorConfig) -> Result<Self, Self::Error> {
        Self::new(
            config.range_size,
            config.refill_threshold,
            Duration::from_millis(config.reservation_timeout_ms),
        )
    }
}

/// A cloneable handle of the allocator of a storage service's job IDs.
///
/// The allocator hands out IDs from the ranges that it has reserved in the database, in strictly
/// increasing order: if one allocation returns before another starts, every ID of the second is
/// larger than every ID of the first. An ID is handed out at most once, and an ID that an
/// allocation took but did not return is never handed out.
///
/// # Type Parameters
///
/// * `DbConnectorType` - The type of the DB-layer connector that reserves the ranges.
#[derive(Clone)]
pub struct JobIdAllocator<DbConnectorType: JobIdRangeReservation> {
    inner: Arc<Inner<DbConnectorType>>,
}

impl<DbConnectorType: JobIdRangeReservation + 'static> JobIdAllocator<DbConnectorType> {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// An allocator that holds no ID yet, which reserves ranges through `db` as `config` sets, runs
    /// its reservations in `task_tracker`, fires `hooks` before each reservation, and shuts the
    /// service down fatally through `shutdown_handle` once a reservation finds the service fenced
    /// off or the database corrupted.
    #[must_use]
    pub fn new(
        db: DbConnectorType,
        config: JobIdAllocatorConfig,
        task_tracker: TaskTracker,
        shutdown_handle: ShutdownHandle,
        hooks: TestHooks,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                db,
                config,
                task_tracker,
                shutdown_handle,
                hooks,
                state: Mutex::new(State::default()),
            }),
        }
    }

    /// Allocates `num_ids` job IDs. The caller waits for the database only if the allocator holds
    /// fewer IDs than it asks for. Once fewer than the refill threshold are left, a reservation of
    /// the next range starts in the background.
    ///
    /// # Returns
    ///
    /// The allocated IDs, in strictly increasing order, on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`wait_for_reservation`]'s errors, if the allocator holds fewer IDs than `num_ids`. The
    ///   IDs that the allocation has taken before such a failure are never handed out.
    pub async fn allocate(&self, num_ids: usize) -> Result<Vec<JobId>, DbError> {
        let mut ids = Vec::with_capacity(num_ids);
        while let Some(reservation) = self.take_ids_or_reserve(&mut ids, num_ids) {
            wait_for_reservation(reservation).await?;
        }
        Ok(ids)
    }

    /// Allocates one job ID, as [`Self::allocate`] does.
    ///
    /// # Returns
    ///
    /// The allocated ID on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`Self::allocate`]'s errors.
    ///
    /// # Panics
    ///
    /// Panics if the allocation of one ID returns no ID, which [`Self::allocate`] rules out.
    pub async fn allocate_one(&self) -> Result<JobId, DbError> {
        Ok(self
            .allocate(1)
            .await?
            .pop()
            .expect("an allocation of one ID should return one ID"))
    }

    /// Reserves a range ahead of the first allocation, and waits for the reservation to finish.
    ///
    /// # Errors
    ///
    /// ## Forwarded from calls
    ///
    /// * [`wait_for_reservation`]'s errors.
    pub async fn prefetch(&self) -> Result<(), DbError> {
        let (reservation, started) = {
            let mut state = self.inner.lock_state();
            self.start_or_join_reservation(&mut state, self.inner.config.range_size)
        };
        if let Some(started) = started {
            started.spawn();
        }
        wait_for_reservation(reservation).await
    }

    /// Moves the lowest IDs that the allocator holds into `ids` until `ids` holds `num_ids` IDs or
    /// the allocator holds none. If `ids` is then short, starts a reservation of at least the
    /// missing IDs unless one is in flight; otherwise, starts a reservation of a range in the
    /// background if fewer IDs than the refill threshold are left and none is in flight.
    ///
    /// # Returns
    ///
    /// A receiver of the outcome of the reservation in flight if `ids` is short, or [`None`] if
    /// `ids` holds `num_ids` IDs.
    fn take_ids_or_reserve(
        &self,
        ids: &mut Vec<JobId>,
        num_ids: usize,
    ) -> Option<ReservationReceiver> {
        let range_size = self.inner.config.range_size;
        let mut state = self.inner.lock_state();
        state.take_ids(ids, num_ids);
        let (reservation, started) =
            if let Some(deficit) = NonZeroU64::new(to_u64(num_ids - ids.len())) {
                let (reservation, started) =
                    self.start_or_join_reservation(&mut state, deficit.max(range_size));
                (Some(reservation), started)
            } else if state.num_ids() < self.inner.config.refill_threshold.get() {
                let (_, started) = self.start_or_join_reservation(&mut state, range_size);
                (None, started)
            } else {
                (None, None)
            };
        drop(state);
        if let Some(started) = started {
            started.spawn();
        }
        reservation
    }

    /// Starts a reservation of `num_ids` IDs unless one is in flight. A started reservation is
    /// returned unspawned, and the caller must spawn it only after it releases the state's mutex:
    /// spawning on a runtime that is shutting down drops the reservation on the spot, and dropping
    /// it locks the state.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * A receiver of the outcome of the reservation in flight.
    /// * The reservation that this call started, to spawn with [`ReservationGuard::spawn`], or
    ///   [`None`] if one was already in flight.
    fn start_or_join_reservation(
        &self,
        state: &mut State,
        num_ids: NonZeroU64,
    ) -> (
        ReservationReceiver,
        Option<ReservationGuard<DbConnectorType>>,
    ) {
        if let Some(reservation) = &state.reservation {
            return (reservation.clone(), None);
        }
        let (sender, receiver) = watch::channel(None);
        state.reservation = Some(receiver.clone());
        let guard = ReservationGuard {
            inner: self.inner.clone(),
            sender,
            num_ids,
        };
        (receiver, Some(guard))
    }
}

/// The configuration of a [`JobIdAllocator`] as written in the storage service's configuration.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct UncheckedJobIdAllocatorConfig {
    /// The number of IDs that a reservation reserves, unless one allocation needs more.
    range_size: u64,

    /// The number of IDs left below which an allocation reserves the next range in the background.
    refill_threshold: u64,

    /// The number of milliseconds after which a reservation is abandoned.
    reservation_timeout_ms: u64,
}

impl Default for UncheckedJobIdAllocatorConfig {
    fn default() -> Self {
        Self {
            range_size: 4096,
            refill_threshold: 2048,
            reservation_timeout_ms: 5000,
        }
    }
}

/// The state that every handle of one allocator shares.
///
/// # Type Parameters
///
/// * `DbConnectorType` - The type of the DB-layer connector that reserves the ranges.
struct Inner<DbConnectorType: JobIdRangeReservation> {
    db: DbConnectorType,
    config: JobIdAllocatorConfig,
    task_tracker: TaskTracker,
    shutdown_handle: ShutdownHandle,
    hooks: TestHooks,
    state: Mutex<State>,
}

impl<DbConnectorType: JobIdRangeReservation> Inner<DbConnectorType> {
    /// Clears the reservation in flight and, if `outcome` is a reserved range, installs it after
    /// the ranges that the allocator holds.
    ///
    /// # Returns
    ///
    /// `outcome` without its range.
    fn finish_reservation(
        &self,
        outcome: Result<JobIdRange, JobIdReservationError>,
    ) -> ReservationOutcome {
        let mut state = self.lock_state();
        state.reservation = None;
        let outcome = outcome.map(|range| state.ranges.push_back(range));
        drop(state);
        outcome
    }

    /// # Returns
    ///
    /// The guard of the allocator's state.
    ///
    /// # Panics
    ///
    /// Panics if the mutex of the state is poisoned.
    fn lock_state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .expect("the job ID allocator's mutex should not be poisoned")
    }
}

/// The ranges that an allocator holds, and its reservation in flight.
#[derive(Default)]
struct State {
    /// The reserved ranges, in the order of their reservations, which is the order of their IDs.
    ranges: VecDeque<JobIdRange>,

    /// The receiver of the outcome of the reservation in flight, if any.
    reservation: Option<ReservationReceiver>,
}

impl State {
    /// Moves the lowest IDs that the state holds into `ids` until `ids` holds `num_ids` IDs or the
    /// state holds none.
    fn take_ids(&mut self, ids: &mut Vec<JobId>, num_ids: usize) {
        while ids.len() < num_ids
            && let Some(range) = self.ranges.front_mut()
        {
            ids.extend(range.take(to_u64(num_ids - ids.len())));
            if range.is_empty() {
                self.ranges.pop_front();
            }
        }
    }

    /// # Returns
    ///
    /// The number of IDs that the state holds.
    fn num_ids(&self) -> u64 {
        self.ranges.iter().map(JobIdRange::len).sum()
    }
}

/// The outcome of a reservation: [`Ok`] once its range is installed in the allocator.
type ReservationOutcome = Result<(), JobIdReservationError>;

/// A receiver of a reservation's outcome, which is [`None`] until the reservation finishes.
type ReservationReceiver = watch::Receiver<Option<ReservationOutcome>>;

/// The reservation in flight of an allocator. Dropping it, finished or not, clears the allocator's
/// reservation in flight, so that the next allocation that runs short starts a new one.
///
/// # Type Parameters
///
/// * `DbConnectorType` - The type of the DB-layer connector that reserves the range.
struct ReservationGuard<DbConnectorType: JobIdRangeReservation> {
    inner: Arc<Inner<DbConnectorType>>,
    sender: watch::Sender<Option<ReservationOutcome>>,
    num_ids: NonZeroU64,
}

impl<DbConnectorType: JobIdRangeReservation + 'static> ReservationGuard<DbConnectorType> {
    /// Runs the reservation in the background, on the allocator's task tracker.
    fn spawn(self) {
        let task_tracker = self.inner.task_tracker.clone();
        task_tracker.spawn(self.reserve());
    }

    /// Reserves a range of `num_ids` IDs, abandoning the reservation after the configured timeout,
    /// installs the range in the allocator on success, and sends the outcome to every allocation
    /// that waits for it. A reservation that finds the service fenced off or the database corrupted
    /// shuts the service down fatally, whether or not an allocation waits for it.
    async fn reserve(self) {
        let num_ids = self.num_ids;
        let reservation_timeout = self.inner.config.reservation_timeout;
        let outcome = match self
            .inner
            .hooks
            .hit(HookPoint::JobIdAllocatorBeforeReserve, HookContext::default)
            .await
        {
            Err(fault) => Err(JobIdReservationError::InjectedFault(fault)),
            Ok(()) => match tokio::time::timeout(
                reservation_timeout,
                self.inner
                    .db
                    .reserve_job_id_range(num_ids, reservation_timeout),
            )
            .await
            {
                Ok(Ok(range)) => Ok(range),
                Ok(Err(error)) => Err(JobIdReservationError::Db(Arc::new(error))),
                Err(_) => Err(JobIdReservationError::TimedOut(reservation_timeout)),
            },
        };
        match &outcome {
            Err(error) if error.is_fatal() => {
                tracing::error!(
                    num_ids = num_ids.get(),
                    error = % error,
                    "Job ID range reservation failed fatally; shutting down."
                );
                self.inner.shutdown_handle.shut_down_fatally();
            }
            Err(error) => {
                tracing::warn!(
                    num_ids = num_ids.get(),
                    error = % error,
                    "Job ID range reservation failed."
                );
            }
            Ok(_) => {}
        }
        let outcome = self.inner.finish_reservation(outcome);
        self.sender.send_replace(Some(outcome));
    }
}

impl<DbConnectorType: JobIdRangeReservation> Drop for ReservationGuard<DbConnectorType> {
    fn drop(&mut self) {
        if self.sender.borrow().is_none() {
            self.inner.lock_state().reservation = None;
        }
    }
}

/// Waits for the reservation of `reservation` to finish.
///
/// # Errors
///
/// ## Forwarded from values
///
/// * The reservation's failure, converted into [`DbError`]:
///   * [`DbError::Fenced`] if the reservation is fenced off.
///   * [`DbError::CorruptedDbState`] if the reservation finds the database corrupted.
///   * [`DbError::JobIdReservationFailed`] if the reservation fails otherwise, times out, or ends
///     without a result.
///
/// # Panics
///
/// Panics if the reservation has no outcome once it reports that it finished.
async fn wait_for_reservation(mut reservation: ReservationReceiver) -> Result<(), DbError> {
    let outcome = reservation.wait_for(Option::is_some).await.map_or_else(
        |_| Err(JobIdReservationError::Abandoned),
        |outcome| {
            outcome
                .clone()
                .expect("a finished reservation should have an outcome")
        },
    );
    // yscope-linter: allow(errors-doc-opaque): the reservation's outcome carries its failure,
    // documented under `Forwarded from values`
    Ok(outcome?)
}

/// # Returns
///
/// `value` as a [`u64`].
///
/// # Panics
///
/// Panics if `value` does not fit in a [`u64`], which no supported platform allows.
fn to_u64(value: usize) -> u64 {
    u64::try_from(value).expect("a `usize` should fit in a `u64`")
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use async_trait::async_trait;
    use rand::Rng;
    use rand::SeedableRng;
    use tokio::sync::oneshot;

    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(5);

    /// What one reservation of a [`FakeReservations`] does.
    enum Reply {
        /// Reserves the next range.
        Reserve,

        /// Fails with the error without reserving anything.
        Fail(DbError),

        /// Reserves the next range, then returns it once the sender of the receiver sends or drops.
        ReserveThenWait(oneshot::Receiver<()>),

        /// Never returns.
        Hang,
    }

    /// A fake database that reserves consecutive ranges from 1 and replies to each reservation as
    /// scripted, by default by reserving the next range after `delay`.
    #[derive(Clone)]
    struct FakeReservations {
        inner: Arc<FakeReservationsInner>,
    }

    impl FakeReservations {
        /// # Returns
        ///
        /// A fake that replies to its first reservations with `replies`, in order, and to the later
        /// ones by reserving the next range after `delay`.
        fn new(delay: Duration, replies: impl IntoIterator<Item = Reply>) -> Self {
            Self {
                inner: Arc::new(FakeReservationsInner {
                    next_id: AtomicU64::new(1),
                    delay,
                    replies: Mutex::new(replies.into_iter().collect()),
                    requests: Mutex::new(Vec::new()),
                    num_in_flight: AtomicUsize::new(0),
                    max_num_in_flight: AtomicUsize::new(0),
                }),
            }
        }

        /// # Returns
        ///
        /// The number of IDs of each reservation, in the order the reservations started.
        ///
        /// # Panics
        ///
        /// Panics if the mutex of the requests is poisoned.
        fn requests(&self) -> Vec<u64> {
            self.inner
                .requests
                .lock()
                .expect("the fake's requests' mutex should not be poisoned")
                .clone()
        }

        /// # Returns
        ///
        /// The largest number of reservations that were in flight at once.
        fn max_num_in_flight(&self) -> usize {
            self.inner.max_num_in_flight.load(Ordering::SeqCst)
        }

        /// Reserves the next `num_ids` IDs.
        ///
        /// # Returns
        ///
        /// The reserved range on success.
        ///
        /// # Errors
        ///
        /// ## Forwarded from calls
        ///
        /// * [`JobIdRange::new`]'s errors.
        fn reserve(&self, num_ids: NonZeroU64) -> Result<JobIdRange, DbError> {
            let first = self
                .inner
                .next_id
                .fetch_add(num_ids.get(), Ordering::SeqCst);
            JobIdRange::new(JobId::from(first), num_ids)
        }
    }

    #[async_trait]
    impl JobIdRangeReservation for FakeReservations {
        async fn reserve_job_id_range(
            &self,
            num_ids: NonZeroU64,
            _lock_wait_timeout: Duration,
        ) -> Result<JobIdRange, DbError> {
            self.inner
                .requests
                .lock()
                .expect("the fake's requests' mutex should not be poisoned")
                .push(num_ids.get());
            let num_in_flight = self.inner.num_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.inner
                .max_num_in_flight
                .fetch_max(num_in_flight, Ordering::SeqCst);
            let _in_flight = InFlight { fake: &self.inner };
            let reply = self
                .inner
                .replies
                .lock()
                .expect("the fake's replies' mutex should not be poisoned")
                .pop_front()
                .unwrap_or(Reply::Reserve);
            match reply {
                Reply::Reserve => {
                    if self.inner.delay.is_zero() {
                        tokio::task::yield_now().await;
                    } else {
                        tokio::time::sleep(self.inner.delay).await;
                    }
                    self.reserve(num_ids)
                }
                Reply::Fail(error) => Err(error),
                Reply::ReserveThenWait(release) => {
                    let range = self.reserve(num_ids);
                    match release.await {
                        Ok(()) | Err(oneshot::error::RecvError { .. }) => range,
                    }
                }
                Reply::Hang => std::future::pending().await,
            }
        }
    }

    /// The state that every handle of one [`FakeReservations`] shares.
    struct FakeReservationsInner {
        next_id: AtomicU64,
        delay: Duration,
        replies: Mutex<VecDeque<Reply>>,

        /// The number of IDs of each reservation, in the order the reservations started.
        requests: Mutex<Vec<u64>>,

        num_in_flight: AtomicUsize,
        max_num_in_flight: AtomicUsize,
    }

    /// Counts a reservation of a [`FakeReservations`] as in flight until it drops.
    ///
    /// # Type Parameters
    ///
    /// * `'fake_lifetime` - The lifetime of the borrowed state of the fake.
    struct InFlight<'fake_lifetime> {
        fake: &'fake_lifetime FakeReservationsInner,
    }

    impl Drop for InFlight<'_> {
        fn drop(&mut self) {
            self.fake.num_in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// One allocation of a concurrent workload: the IDs it returned, and the positions in one
    /// global order of its start and of its return.
    struct Allocation {
        started_at: u64,
        returned_at: u64,
        ids: Vec<JobId>,
    }

    /// # Returns
    ///
    /// An allocator that reserves through `fake` with the given configuration.
    ///
    /// # Panics
    ///
    /// Panics if the configuration is invalid.
    fn allocator(
        fake: &FakeReservations,
        range_size: u64,
        refill_threshold: u64,
        reservation_timeout: Duration,
    ) -> JobIdAllocator<FakeReservations> {
        JobIdAllocator::new(
            fake.clone(),
            JobIdAllocatorConfig::new(range_size, refill_threshold, reservation_timeout)
                .expect("the test's configuration should be valid"),
            TaskTracker::new(),
            ShutdownHandle::new(),
            TestHooks::default(),
        )
    }

    /// # Returns
    ///
    /// The job IDs of `range`, in increasing order.
    fn ids(range: std::ops::Range<u64>) -> Vec<JobId> {
        range.map(JobId::from).collect()
    }

    /// # Returns
    ///
    /// Whether `allocator` has a reservation in flight.
    fn has_reservation_in_flight(allocator: &JobIdAllocator<FakeReservations>) -> bool {
        allocator.inner.lock_state().reservation.is_some()
    }

    /// Waits until `fake` has started `num_requests` reservations and `allocator` has none in
    /// flight.
    ///
    /// # Panics
    ///
    /// Panics if that does not happen within [`TIMEOUT`].
    async fn wait_for_finished_requests(
        fake: &FakeReservations,
        allocator: &JobIdAllocator<FakeReservations>,
        num_requests: usize,
    ) {
        tokio::time::timeout(TIMEOUT, async {
            while fake.requests().len() < num_requests || has_reservation_in_flight(allocator) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the reservations should finish in time");
    }

    /// Waits until `fake` has started `num_requests` reservations.
    ///
    /// # Panics
    ///
    /// Panics if that does not happen within [`TIMEOUT`].
    async fn wait_for_requests(fake: &FakeReservations, num_requests: usize) {
        tokio::time::timeout(TIMEOUT, async {
            while fake.requests().len() < num_requests {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the reservations should start in time");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn concurrent_allocations_hand_out_unique_increasing_ids_with_one_reservation_at_a_time()
    -> anyhow::Result<()> {
        const NUM_TASKS: u64 = 16;
        const NUM_ALLOCATIONS_PER_TASK: usize = 200;
        const MAX_NUM_SMALL_IDS: usize = 300;
        const MAX_NUM_LARGE_IDS: usize = 1500;

        let seed: u64 = rand::random();
        println!("seed = {seed}");
        let fake = FakeReservations::new(Duration::ZERO, []);
        let allocator = allocator(&fake, 1024, 512, TIMEOUT);
        let clock = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(usize::try_from(NUM_TASKS)?));

        let tasks: Vec<_> = (0..NUM_TASKS)
            .map(|task_index| {
                let allocator = allocator.clone();
                let clock = clock.clone();
                let barrier = barrier.clone();
                tokio::spawn(async move {
                    let mut rng = rand::rngs::StdRng::seed_from_u64(seed + task_index);
                    barrier.wait().await;
                    let mut allocations = Vec::with_capacity(NUM_ALLOCATIONS_PER_TASK);
                    for _ in 0..NUM_ALLOCATIONS_PER_TASK {
                        let num_ids = if rng.random_bool(0.05) {
                            rng.random_range(MAX_NUM_SMALL_IDS..=MAX_NUM_LARGE_IDS)
                        } else {
                            rng.random_range(0..=MAX_NUM_SMALL_IDS)
                        };
                        let started_at = clock.fetch_add(1, Ordering::SeqCst);
                        let ids = allocator.allocate(num_ids).await?;
                        let returned_at = clock.fetch_add(1, Ordering::SeqCst);
                        anyhow::ensure!(ids.len() == num_ids, "seed {seed}: got {ids:?}");
                        allocations.push(Allocation {
                            started_at,
                            returned_at,
                            ids,
                        });
                        tokio::task::yield_now().await;
                    }
                    anyhow::Ok(allocations)
                })
            })
            .collect();
        let mut allocations = Vec::new();
        for task in tasks {
            allocations.extend(tokio::time::timeout(TIMEOUT, task).await???);
        }

        let mut handed_out = HashSet::new();
        for allocation in &allocations {
            assert!(
                allocation
                    .ids
                    .is_sorted_by(|lhs, rhs| lhs.get() < rhs.get()),
                "seed {seed}: an allocation's IDs should be strictly increasing"
            );
            for id in &allocation.ids {
                assert!(
                    handed_out.insert(*id),
                    "seed {seed}: the ID {id:?} was handed out twice"
                );
            }
        }
        for earlier in &allocations {
            let Some(earlier_max) = earlier.ids.last() else {
                continue;
            };
            for later in allocations
                .iter()
                .filter(|later| later.started_at > earlier.returned_at)
            {
                if let Some(later_min) = later.ids.first() {
                    assert!(
                        later_min.get() > earlier_max.get(),
                        "seed {seed}: an allocation that started after another returned should \
                         get larger IDs"
                    );
                }
            }
        }
        assert_eq!(fake.max_num_in_flight(), 1, "seed {seed}");
        Ok(())
    }

    #[tokio::test]
    async fn an_allocation_that_leaves_fewer_ids_than_the_threshold_reserves_in_the_background()
    -> anyhow::Result<()> {
        let (release, released) = oneshot::channel();
        let fake = FakeReservations::new(
            Duration::ZERO,
            [Reply::Reserve, Reply::ReserveThenWait(released)],
        );
        let allocator = allocator(&fake, 1024, 512, TIMEOUT);
        allocator.prefetch().await?;

        assert_eq!(allocator.allocate(512).await?, ids(1..513));
        assert!(
            !has_reservation_in_flight(&allocator),
            "an allocation that leaves the threshold should not reserve"
        );
        assert_eq!(allocator.allocate(1).await?, ids(513..514));
        assert!(
            has_reservation_in_flight(&allocator),
            "an allocation that leaves fewer IDs than the threshold should reserve"
        );
        wait_for_requests(&fake, 2).await;
        assert_eq!(
            tokio::time::timeout(TIMEOUT, allocator.allocate(500)).await??,
            ids(514..1014),
            "the IDs left should be handed out while the reservation is in flight"
        );

        drop(release);
        wait_for_finished_requests(&fake, &allocator, 2).await;
        assert_eq!(
            allocator.allocate(20).await?,
            ids(1014..1034),
            "the IDs left should be handed out before the new range's"
        );
        assert_eq!(fake.requests(), vec![1024, 1024]);
        Ok(())
    }

    #[tokio::test]
    async fn a_large_allocation_keeps_its_partial_ids_and_completes_from_the_shared_reservation()
    -> anyhow::Result<()> {
        let (release, released) = oneshot::channel();
        let fake = FakeReservations::new(
            Duration::ZERO,
            [Reply::Reserve, Reply::ReserveThenWait(released)],
        );
        let allocator = allocator(&fake, 1024, 1, TIMEOUT);
        allocator.prefetch().await?;
        assert_eq!(allocator.allocate(100).await?, ids(1..101));

        let large = tokio::spawn({
            let allocator = allocator.clone();
            async move { allocator.allocate(2000).await }
        });
        wait_for_requests(&fake, 2).await;
        let small = tokio::spawn({
            let allocator = allocator.clone();
            async move { allocator.allocate(10).await }
        });
        tokio::task::yield_now().await;
        drop(release);
        let large = tokio::time::timeout(TIMEOUT, large).await???;
        let small = tokio::time::timeout(TIMEOUT, small).await???;

        assert_eq!(
            fake.requests()[..2],
            [1024, 2000 - 924],
            "the large allocation should reserve its whole deficit"
        );
        assert_eq!(
            large[..924],
            ids(101..1025),
            "the large allocation should keep the IDs that were left"
        );
        assert!(large.is_sorted_by(|lhs, rhs| lhs.get() < rhs.get()));
        assert_eq!(large.len(), 2000);
        assert!(small.iter().all(|id| !large.contains(id)));
        assert_eq!(fake.max_num_in_flight(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn a_reservation_that_never_returns_does_not_block_allocations_that_need_no_new_range()
    -> anyhow::Result<()> {
        let fake = FakeReservations::new(Duration::ZERO, [Reply::Reserve, Reply::Hang]);
        let allocator = allocator(&fake, 1024, 1024, TIMEOUT);
        allocator.prefetch().await?;

        let allocated = tokio::time::timeout(TIMEOUT, async {
            let mut allocated = Vec::new();
            for _ in 0..1024 {
                allocated.extend(allocator.allocate(1).await?);
            }
            Ok::<_, DbError>(allocated)
        })
        .await??;

        assert_eq!(allocated, ids(1..1025));
        wait_for_requests(&fake, 2).await;
        assert_eq!(
            fake.requests(),
            vec![1024, 1024],
            "only one reservation should be in flight"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_timed_out_reservation_is_abandoned_and_the_next_reserves_above_it()
    -> anyhow::Result<()> {
        const RESERVATION_TIMEOUT: Duration = Duration::from_millis(50);

        let (_release, released) = oneshot::channel();
        let fake = FakeReservations::new(Duration::ZERO, [Reply::ReserveThenWait(released)]);
        let allocator = allocator(&fake, 1024, 1, RESERVATION_TIMEOUT);

        let result = tokio::time::timeout(TIMEOUT, allocator.allocate(1)).await?;
        assert!(
            matches!(
                result,
                Err(DbError::JobIdReservationFailed(JobIdReservationError::TimedOut(timeout)))
                    if timeout == RESERVATION_TIMEOUT
            ),
            "a reservation over the timeout gave {result:?}"
        );
        assert_eq!(
            tokio::time::timeout(TIMEOUT, allocator.allocate(1)).await??,
            ids(1025..1026),
            "the next allocation should reserve a new range above the abandoned one"
        );
        assert_eq!(allocator.allocate(1).await?, ids(1026..1027));
        assert_eq!(fake.requests(), vec![1024, 1024]);
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_reservation_burns_the_ids_that_the_allocation_running_short_took()
    -> anyhow::Result<()> {
        let fake = FakeReservations::new(
            Duration::ZERO,
            [
                Reply::Reserve,
                Reply::Fail(DbError::Sql(sqlx::Error::PoolTimedOut)),
            ],
        );
        let allocator = allocator(&fake, 1024, 1, TIMEOUT);
        allocator.prefetch().await?;

        let result = allocator.allocate(2000).await;
        assert!(
            matches!(
                result,
                Err(DbError::JobIdReservationFailed(JobIdReservationError::Db(
                    _
                )))
            ),
            "a failed reservation gave {result:?}"
        );
        assert_eq!(
            allocator.allocate(1).await?,
            ids(1025..1026),
            "the IDs that the failed allocation took should never be handed out"
        );
        Ok(())
    }

    #[cfg(feature = "test-hooks")]
    #[tokio::test]
    async fn a_reservation_waits_for_its_hook_and_a_crash_there_fails_it_before_it_reserves()
    -> anyhow::Result<()> {
        use crate::test_hooks::HookAction;
        use crate::test_hooks::HookCount;
        use crate::test_hooks::HookFilter;

        let fake = FakeReservations::new(Duration::ZERO, []);
        let hooks = TestHooks::default();
        let allocator = JobIdAllocator::new(
            fake.clone(),
            JobIdAllocatorConfig::new(1024, 1, TIMEOUT)?,
            TaskTracker::new(),
            ShutdownHandle::new(),
            hooks.clone(),
        );

        let crash = hooks.arm(
            HookPoint::JobIdAllocatorBeforeReserve,
            HookFilter::default(),
            HookAction::Crash,
            HookCount::Once,
        );
        let result = allocator.allocate(1).await;
        assert!(
            matches!(
                result,
                Err(DbError::JobIdReservationFailed(
                    JobIdReservationError::InjectedFault(_)
                ))
            ),
            "a reservation crashed at its hook gave {result:?}"
        );
        assert_eq!(fake.requests(), Vec::<u64>::new());
        drop(crash);

        let pause = hooks.arm(
            HookPoint::JobIdAllocatorBeforeReserve,
            HookFilter::default(),
            HookAction::Pause,
            HookCount::Once,
        );
        let allocation = tokio::spawn({
            let allocator = allocator.clone();
            async move { allocator.allocate(1).await }
        });
        pause.reached(1, TIMEOUT).await?;
        assert_eq!(fake.requests(), Vec::<u64>::new());
        pause.release();
        assert_eq!(
            tokio::time::timeout(TIMEOUT, allocation).await???,
            ids(1..2)
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_fenced_or_corrupted_reservation_keeps_its_error() -> anyhow::Result<()> {
        type ErrorPredicate = fn(&DbError) -> bool;

        let cases: [(DbError, ErrorPredicate); 3] = [
            (
                DbError::Fenced {
                    current: 1,
                    newer: 2,
                },
                |error| {
                    matches!(
                        error,
                        DbError::Fenced {
                            current: 1,
                            newer: 2
                        }
                    )
                },
            ),
            (
                DbError::CorruptedDbState("no counter".to_owned()),
                |error| matches!(error, DbError::CorruptedDbState(m) if m == "no counter"),
            ),
            (DbError::Sql(sqlx::Error::PoolTimedOut), |error| {
                matches!(
                    error,
                    DbError::JobIdReservationFailed(JobIdReservationError::Db(db_error))
                        if matches!(**db_error, DbError::Sql(sqlx::Error::PoolTimedOut))
                )
            }),
        ];
        for (error, is_expected) in cases {
            let error_message = error.to_string();
            let fake = FakeReservations::new(Duration::ZERO, [Reply::Fail(error)]);
            let allocator = allocator(&fake, 1024, 1, TIMEOUT);

            let result = allocator.allocate(1).await;
            assert!(
                result.as_ref().is_err_and(is_expected),
                "a reservation that failed with {error_message} gave {result:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_background_reservation_is_retried_by_the_next_allocation_that_runs_short()
    -> anyhow::Result<()> {
        let fake = FakeReservations::new(
            Duration::ZERO,
            [
                Reply::Reserve,
                Reply::Fail(DbError::Sql(sqlx::Error::PoolTimedOut)),
                Reply::Fail(DbError::Sql(sqlx::Error::PoolTimedOut)),
            ],
        );
        let allocator = allocator(&fake, 1024, 1024, TIMEOUT);
        allocator.prefetch().await?;

        assert_eq!(allocator.allocate(1).await?, ids(1..2));
        wait_for_finished_requests(&fake, &allocator, 2).await;
        let result = allocator.allocate(1024).await;
        assert!(
            matches!(
                result,
                Err(DbError::JobIdReservationFailed(JobIdReservationError::Db(
                    _
                )))
            ),
            "an allocation whose own reservation fails gave {result:?}"
        );
        assert_eq!(allocator.allocate(1).await?, ids(1025..1026));
        assert_eq!(fake.requests(), vec![1024, 1024, 1024, 1024]);
        Ok(())
    }

    #[tokio::test]
    async fn a_background_reservation_shuts_the_service_down_only_if_fenced_or_corrupted()
    -> anyhow::Result<()> {
        for (error, is_fatal) in [
            (DbError::Sql(sqlx::Error::PoolTimedOut), false),
            (
                DbError::Fenced {
                    current: 1,
                    newer: 2,
                },
                true,
            ),
            (DbError::CorruptedDbState("no counter".to_owned()), true),
        ] {
            let error_message = error.to_string();
            let fake = FakeReservations::new(Duration::ZERO, [Reply::Reserve, Reply::Fail(error)]);
            let allocator = allocator(&fake, 1024, 1024, TIMEOUT);
            allocator.prefetch().await?;

            assert_eq!(allocator.allocate(1).await?, ids(1..2));
            wait_for_finished_requests(&fake, &allocator, 2).await;
            assert_eq!(
                allocator.inner.shutdown_handle.is_fatal(),
                is_fatal,
                "a background reservation that failed with {error_message} should shut the \
                 service down fatally only if fenced or corrupted"
            );
        }
        Ok(())
    }

    #[test]
    fn a_reservation_dropped_by_a_shut_down_runtime_clears_itself_without_deadlocking()
    -> anyhow::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let handle = runtime.handle().clone();
        drop(runtime);
        let fake = FakeReservations::new(Duration::ZERO, []);
        let allocator = allocator(&fake, 1024, 512, TIMEOUT);

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _runtime_context = handle.enter();
            let mut ids = Vec::new();
            let reservation = allocator.take_ids_or_reserve(&mut ids, 1);
            sender.send((
                ids.is_empty(),
                reservation.is_some(),
                has_reservation_in_flight(&allocator),
            ))
        });
        let (has_no_ids, is_short, has_in_flight) = receiver.recv_timeout(TIMEOUT)?;
        assert!(
            has_no_ids && is_short,
            "an allocator with no IDs should run short"
        );
        assert!(
            !has_in_flight,
            "a reservation that the runtime dropped should clear itself"
        );
        assert_eq!(fake.requests(), [] as [u64; 0]);
        Ok(())
    }

    #[test]
    fn the_config_deserializes_its_defaults_and_its_timeout_in_milliseconds() {
        let cases = [
            (
                serde_json::json!({}),
                Some((4096, 2048, Duration::from_secs(5))),
            ),
            (
                serde_json::json!({
                    "range_size": 2048,
                    "refill_threshold": 1,
                    "reservation_timeout_ms": 250,
                }),
                Some((2048, 1, Duration::from_millis(250))),
            ),
            (serde_json::json!({"refill_threshold": 0}), None),
            (serde_json::json!({"reservation_timeout_ms": 0}), None),
        ];
        for (snippet, expected) in cases {
            let config = serde_json::from_value::<JobIdAllocatorConfig>(snippet.clone());
            let fields = config.as_ref().ok().map(|config| {
                (
                    config.range_size.get(),
                    config.refill_threshold.get(),
                    config.reservation_timeout,
                )
            });
            assert_eq!(fields, expected, "{snippet} gave {config:?}");
        }
    }

    #[test]
    fn the_config_rejects_a_small_range_a_threshold_outside_it_and_no_timeout() {
        let max_children = u64::try_from(MAX_CHILDREN_PER_JOB).expect("should fit in a `u64`");
        let timeout = Duration::from_secs(1);
        for (range_size, refill_threshold, reservation_timeout, is_valid) in [
            (max_children, 1, timeout, true),
            (max_children, max_children, timeout, true),
            (max_children - 1, 1, timeout, false),
            (0, 0, timeout, false),
            (max_children, 0, timeout, false),
            (max_children, max_children + 1, timeout, false),
            (max_children, 1, Duration::ZERO, false),
        ] {
            let config =
                JobIdAllocatorConfig::new(range_size, refill_threshold, reservation_timeout);
            assert_eq!(
                config.is_ok(),
                is_valid,
                "range size {range_size}, refill threshold {refill_threshold} and reservation \
                 timeout {reservation_timeout:?} gave {config:?}"
            );
        }
    }
}
