//! The fixtures shared by the storage service state's tests.

use spider_core::types::id::SessionId;
use spider_core::types::io::TaskOutputsSerializer;
use spider_utils::shutdown::ShutdownHandle;

use crate::cache::job::SharedJobControlBlock;
use crate::cache::tree::EventReceivers;
use crate::inbound_queue::InboundQueueReceiverHandle;
use crate::inbound_queue::InboundQueueSender;
use crate::job_submission::compress_job_inputs;
use crate::job_submission::compress_task_graph;
use crate::state::JobCache;
use crate::state::JobCacheGcHandle;
use crate::state::JobCreationConfig;
use crate::state::JobIdAllocatorConfig;
use crate::state::StorageServerError;
use crate::state::service::ServiceState;
use crate::state::service::ServiceStateParams;
use crate::state::test_utils::MockDbConnector;
use crate::state::test_utils::MockInboundQueueSender;
use crate::state::test_utils::MockTaskInstancePoolConnector;
use crate::state::test_utils::create_test_task_graph;
use crate::state::test_utils::create_test_task_graph_input;
use crate::task_instance_pool::TaskInstancePoolConnector;
use crate::test_hooks::TestHooks;

pub(super) const TEST_SESSION_ID: SessionId = 0;

pub(super) type TestServiceState =
    ServiceState<MockInboundQueueSender, MockDbConnector, MockTaskInstancePoolConnector>;

pub(super) fn create_test_service() -> TestServiceState {
    create_test_service_with_db(MockDbConnector::default())
}

pub(super) fn create_test_service_with_db(db: MockDbConnector) -> TestServiceState {
    create_test_service_with_db_and_session(db, TEST_SESSION_ID)
}

pub(super) fn create_test_service_with_db_and_session(
    db: MockDbConnector,
    session_id: SessionId,
) -> TestServiceState {
    TestServiceState::new(ServiceStateParams {
        db,
        session_id,
        job_cache: JobCache::new(),
        inbound_queue_sender: MockInboundQueueSender,
        inbound_queue_receiver: create_inbound_queue_receiver(),
        task_instance_pool_connector: MockTaskInstancePoolConnector,
        job_cache_gc_handle: JobCacheGcHandle::new(tokio::sync::mpsc::unbounded_channel().0),
        job_id_allocator_config: JobIdAllocatorConfig::default(),
        job_creation_config: JobCreationConfig::default(),
        shutdown_handle: ShutdownHandle::new(),
        hooks: TestHooks::default(),
        map_store: None,
    })
}

/// Inserts `root`, a provisional root job, into the cache of `service`, then makes it visible and
/// spawns its tree's committer, which receives the tree's events from `receivers`.
///
/// # Type Parameters
///
/// * `InboundQueueSenderType` - The type of the inbound queue sender.
/// * `TaskInstancePoolConnectorType` - The type of the task instance pool connector.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`JobCache::insert`]'s errors.
pub(super) async fn insert_tree<
    InboundQueueSenderType: InboundQueueSender + 'static,
    TaskInstancePoolConnectorType: TaskInstancePoolConnector + 'static,
>(
    service: &ServiceState<InboundQueueSenderType, MockDbConnector, TaskInstancePoolConnectorType>,
    root: SharedJobControlBlock<InboundQueueSenderType, TaskInstancePoolConnectorType>,
    receivers: EventReceivers,
) -> Result<(), StorageServerError> {
    service.inner.job_cache.insert(root.clone()).await?;
    service.spawn_tree_committer(root, receivers);
    Ok(())
}

pub(super) fn create_inbound_queue_receiver() -> InboundQueueReceiverHandle {
    use crate::inbound_queue::create_inbound_queue;
    let (_sender, receiver) = create_inbound_queue();
    receiver
}

pub(super) fn create_test_job_submission() -> (Vec<u8>, Vec<u8>) {
    let task_graph = create_test_task_graph();
    (
        compress_task_graph(&task_graph),
        compress_job_inputs(&create_test_task_graph_input()),
    )
}

pub(super) fn create_test_serialized_outputs() -> Vec<u8> {
    let output_tuple = (1,);
    TaskOutputsSerializer::from_tuple(&output_tuple).expect("output serialization should succeed")
}
