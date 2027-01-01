//! The maps that the tasks of one job add to aggregators.

use std::sync::Arc;

use spider_core::task::AggregatorId;
use spider_core::task::MapResult;
use spider_core::types::id::JobId;
use spider_map_aggregator::result::Outcome;
use spider_map_aggregator::store::JobMaps as ContributedMaps;
use spider_map_aggregator::store::MapStore;
use spider_map_aggregator::store::Prepared;
use spider_map_aggregator::store::RaiseError;
use spider_map_aggregator::store::Raised;
use spider_map_aggregator::store::Refusal;

use crate::cache::aggregator::JobAggregators;
use crate::cache::error::CacheError;
use crate::cache::error::ReportRejection;
use crate::cache::error::StaleStateError;
use crate::cache::job::Visibility;
use crate::cache::tree::TreeControlBlock;

/// The maps that a job contributes to aggregators, its own ones or those of its ancestors, while
/// its regular tasks run.
///
/// Each regular task must be applied once, also if it adds no map. The store reports the job as
/// stored after the last one.
pub(super) struct JobMaps {
    store: Arc<MapStore>,

    /// Has a place for each aggregator that the job's tasks can use, so that the index of a map in
    /// a report is the aggregator's ID.
    contributed: Arc<ContributedMaps>,
}

impl JobMaps {
    /// Factory function.
    ///
    /// # Returns
    ///
    /// The maps of the job `job_id` in `tree`, which has to run `num_tasks` regular tasks and can
    /// use `aggregators`, held until [`Self::release`] if `visibility` is provisional, or [`None`] if there are no regular tasks to run, if no aggregator adds
    /// up maps, or if the service can't add up maps.
    pub(super) fn create(
        job_id: JobId,
        num_tasks: usize,
        aggregators: &JobAggregators,
        tree: &TreeControlBlock,
        visibility: Visibility,
    ) -> Option<Self> {
        if !aggregators.has_maps() {
            return None;
        }
        let store = tree.use_map_store()?.clone();
        if num_tasks == 0 {
            return None;
        }
        let maps = aggregators
            .owners()
            .into_iter()
            .map(|(owner_id, position)| (owner_id.get(), position))
            .collect();
        let results = aggregators
            .map_results()
            .into_iter()
            .map(|result| result.unwrap_or(MapResult::AllPairs))
            .collect();
        let contributed = store.job_with_results(job_id.get(), maps, results, num_tasks as u64);
        if visibility == Visibility::Provisional {
            store.hold(&contributed);
        }
        Some(Self { store, contributed })
    }

    /// Lets pairs reach the database that were held while the job was provisional. To be called
    /// once the write that inserts the job's row has committed.
    pub(super) fn release(&self) {
        self.store.release(&self.contributed);
    }

    /// Makes the store keep all pairs, because the job's children can add to the same maps. To be
    /// called before the maps of the report that creates the first child are applied.
    pub(super) fn keep_pairs(&self) {
        self.contributed.keep_pairs();
    }

    /// # Returns
    ///
    /// What the map at `position` among those that the job defines leaves behind, or [`None`] if
    /// its pairs are stored. To be called once the job's regular tasks are stored, and before
    /// [`Self::forget_outcomes`].
    pub(super) fn outcome(&self, position: u16) -> Option<Outcome> {
        let map_id = (self.contributed.core.id, position);
        self.contributed
            .outcomes()
            .into_iter()
            .find_map(|(id, outcome)| (id == map_id).then_some(outcome))
    }

    /// Drops what the job's maps leave behind. To be called once the database has it, or if nobody
    /// needs it any more.
    pub(super) fn forget_outcomes(&self) {
        self.contributed.forget_outcomes();
    }

    /// Reserves memory for `serialized_maps`, the maps of a report, and decodes them. A large
    /// report waits for its memory. `aggregators` are those of the job.
    ///
    /// # Returns
    ///
    /// The decoded maps, which don't count yet, on success.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`CacheError::Busy`] if there is no memory for a small report at the moment, or if too many
    ///   large ones wait already.
    /// * [`CacheError::ServiceStopping`] if the service stops.
    /// * [`StaleStateError::JobNoLongerRunning`], as [`CacheError::StaleState`], if the job stops
    ///   running while the report waits.
    /// * [`ReportRejection::InvalidAggregatorMaps`], as [`CacheError::ReportRejected`], if the
    ///   maps are malformed.
    ///
    /// ## Forwarded from calls
    ///
    /// * [`JobAggregators::locate_map`]'s errors, as [`CacheError::ReportRejected`].
    pub(super) async fn prepare(
        &self,
        serialized_maps: &[u8],
        aggregators: &JobAggregators,
    ) -> Result<Prepared, CacheError> {
        let prepared = self
            .store
            .prepare(&self.contributed, serialized_maps)
            .await
            .map_err(|refusal| match refusal {
                Refusal::Busy => CacheError::Busy,
                Refusal::Rejected(reason) => ReportRejection::InvalidAggregatorMaps(reason).into(),
                Refusal::Cancelled => StaleStateError::JobNoLongerRunning.into(),
                Refusal::Stopped => CacheError::ServiceStopping,
            })?;
        for index in prepared.indices() {
            aggregators.locate_map(AggregatorId::new(index.into()))?;
        }
        Ok(prepared)
    }

    /// Drops what is in memory, once the database knows that the job doesn't succeed.
    pub(super) fn cancel(&self) {
        self.store.cancel(&self.contributed);
    }
}

/// Counts the maps of a report whose task is about to succeed.
///
/// # Returns
///
/// The counted maps, which are taken back if they are dropped instead of applied, on success.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`ReportRejection::AggregatorMapOverflow`], as [`CacheError::ReportRejected`], if the absolute
///   values that the job adds to an aggregator would reach 2^63.
/// * [`StaleStateError::JobNoLongerRunning`], as [`CacheError::StaleState`], if the job has ended.
pub(super) fn raise(prepared: Prepared) -> Result<Raised, CacheError> {
    prepared.raise().map_err(|error| match error {
        RaiseError::Overflow => ReportRejection::AggregatorMapOverflow.into(),
        RaiseError::Over => StaleStateError::JobNoLongerRunning.into(),
    })
}
