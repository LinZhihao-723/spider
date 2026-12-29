//! The part of the service that adds up the maps of tasks and stores them.

use std::sync::Arc;

use secrecy::ExposeSecret;
use serde::Deserialize;
use spider_core::types::id::JobId;
use spider_core::types::id::SessionId;
use spider_map_aggregator::config::Config;
use spider_map_aggregator::config::Database;
use spider_map_aggregator::db::DbError as MapDbError;
use spider_map_aggregator::store::MapStore;
use spider_map_aggregator::writer::Event;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio_util::sync::CancellationToken;

use crate::cache::error::CacheError;
use crate::cache::error::InternalError;
use crate::cache::job::SharedJobControlBlock;
use crate::config::DatabaseConfig;
use crate::db::DbError;
use crate::db::DbStorage;
use crate::inbound_queue::InboundQueueSender;
use crate::partial_mutation::PartialMutationGuard;
use crate::state::ServiceState;
use crate::state::StorageServerError;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::TestHooks;

/// Configuration for adding up the maps of tasks.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct MapAggregatorConfig {
    /// The memory for the maps of all jobs, in MiB. A sixteenth of it is the most that the maps of
    /// one task can take, up to 10 MiB. Requests that wait for a part of it can take half as much
    /// besides.
    pub memory_limit_mib: usize,
}

impl MapAggregatorConfig {
    const MIN_MEMORY_LIMIT_MIB: usize = 8;

    /// Validates the configuration parameters.
    ///
    /// # Errors
    ///
    /// ## Returned directly
    ///
    /// * [`InternalError::MapAggregatorInvalidConfig`] if `memory_limit_mib` is less than
    ///   [`Self::MIN_MEMORY_LIMIT_MIB`].
    pub const fn validate(&self) -> Result<(), InternalError> {
        if self.memory_limit_mib < Self::MIN_MEMORY_LIMIT_MIB {
            return Err(InternalError::MapAggregatorInvalidConfig(
                "memory_limit_mib must be at least 8",
            ));
        }
        Ok(())
    }
}

impl Default for MapAggregatorConfig {
    fn default() -> Self {
        Self {
            memory_limit_mib: 512,
        }
    }
}

/// Starts to add up maps for the storage session `session_id`, which must hold the fence
/// `fence_id`, and deletes the pairs that earlier sessions stored for jobs that are still running.
/// The store ends with `shutdown`.
///
/// # Returns
///
/// A tuple on success, containing:
///
/// * The store of the maps.
/// * The receiver of the store's events, for [`ServiceState::spawn_map_event_loop`].
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`MapAggregatorConfig::validate`]'s errors, as [`CacheError::Internal`].
/// * [`MapStore::start`]'s errors, converted by [`to_server_error`].
/// * [`MapStore::purge`]'s errors, converted by [`to_server_error`].
pub(super) async fn start_map_store(
    config: &MapAggregatorConfig,
    db_config: &DatabaseConfig,
    fence_id: u64,
    session_id: SessionId,
    hooks: &TestHooks,
    shutdown: CancellationToken,
) -> Result<(Arc<MapStore>, UnboundedReceiver<Event>), StorageServerError> {
    config.validate().map_err(CacheError::from)?;
    let database = Database {
        host: db_config.host.clone(),
        port: db_config.port,
        user: db_config.credentials.username.clone(),
        password: db_config.credentials.password.expose_secret().to_owned(),
        name: db_config.name.clone(),
        writer_port: None,
        tls: true,
    };
    let store_config = hooks.adjust_map_aggregator(Config {
        slots: None,
        hook: hooks.map_aggregator_hook(),
        ..Config::new(database, config.memory_limit_mib << 20)
    });
    let to_error = |error| to_server_error(error, session_id);
    let (map_store, events) = MapStore::start(store_config, session_id, fence_id, shutdown)
        .await
        .map_err(to_error)?;
    map_store.purge().await.map_err(to_error)?;
    Ok((map_store, events))
}

impl<
    InboundQueueSenderType: InboundQueueSender + 'static,
    DbConnectorType: DbStorage + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
> ServiceState<InboundQueueSenderType, DbConnectorType, TaskInstancePoolConnectorType>
{
    /// Spawns into the service's task tracker a coroutine that handles `events`, those of
    /// `map_store`, until the service shuts down, and then stops `map_store`:
    ///
    /// * Moves a job on once all maps of its regular tasks are stored.
    /// * Fails a job if the database refuses a pair of its maps.
    /// * Shuts the service down fatally if `map_store` has stopped because of an error.
    pub(super) fn spawn_map_event_loop(
        &self,
        map_store: Arc<MapStore>,
        mut events: UnboundedReceiver<Event>,
    ) {
        let this = self.clone();
        self.task_tracker().spawn(async move {
            let shutdown_handle = this.inner.shutdown_handle.clone();
            loop {
                let event = tokio::select! {
                    biased;
                    () = shutdown_handle.cancelled() => break,
                    event = events.recv() => event,
                };
                match event {
                    Some(Event::Stored(job_id)) => {
                        this.spawn_map_event_body(JobId::from(job_id), |jcb| async move {
                            jcb.finish_regular_tasks().await
                        });
                    }
                    Some(Event::Refused(job_id, reason)) => {
                        this.spawn_map_event_body(JobId::from(job_id), |jcb| async move {
                            jcb.fail_refused_maps(&reason).await
                        });
                    }
                    Some(Event::Fatal(_)) | None => break,
                }
            }
            let shut_down_if_failed = || {
                if let Some(error) = map_store.fatal() {
                    tracing::error!(
                        error = % error,
                        "The map aggregator failed. Cancelling service."
                    );
                    shutdown_handle.shut_down_fatally();
                }
            };
            shut_down_if_failed();
            map_store.stop().await;
            shut_down_if_failed();
        });
    }

    /// Spawns into the service's task tracker `body` on the control block of `job_id`, for an event
    /// of the map store. Does nothing if the job isn't cached any more, since it is terminal then.
    ///
    /// Any error of `body` other than a stale state or the service's shutdown, and any panic, shuts
    /// the service down fatally.
    fn spawn_map_event_body<BodyType, FutureType>(&self, job_id: JobId, body: BodyType)
    where
        BodyType: FnOnce(
                SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
            ) -> FutureType
            + Send
            + 'static,
        FutureType: Future<Output = Result<spider_core::job::JobState, CacheError>> + Send, {
        let this = self.clone();
        self.task_tracker().spawn(async move {
            let guard = PartialMutationGuard::new(&this.inner.shutdown_handle, job_id);
            let Some(jcb) = this.inner.job_cache.get(job_id).await else {
                guard.disarm();
                return;
            };
            match body(jcb).await {
                Ok(state) => {
                    tracing::info!(
                        job_id = ? job_id,
                        job_state = ? state,
                        "Handled an event of the job's aggregator maps."
                    );
                    guard.disarm();
                }
                Err(error @ (CacheError::StaleState(_) | CacheError::ServiceStopping)) => {
                    tracing::info!(
                        job_id = ? job_id,
                        error = % error,
                        "An event of the job's aggregator maps came too late."
                    );
                    guard.disarm();
                }
                Err(error) => {
                    tracing::error!(
                        job_id = ? job_id,
                        error = % error,
                        "Failed to handle an event of the job's aggregator maps."
                    );
                }
            }
        });
    }
}

/// # Returns
///
/// `error`, an error of the map store of the session `session_id`, as an error of the service.
fn to_server_error(error: MapDbError, session_id: SessionId) -> StorageServerError {
    match error {
        MapDbError::Sql(error) => DbError::Sql(error).into(),
        MapDbError::Fenced(newer) => DbError::Fenced {
            current: session_id,
            newer,
        }
        .into(),
        MapDbError::Corrupt(reason) => DbError::CorruptedDbState(reason).into(),
        MapDbError::Stopped => {
            StorageServerError::Stopping("the map aggregator has stopped".to_owned())
        }
    }
}
