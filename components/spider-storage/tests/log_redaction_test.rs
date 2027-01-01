//! What a `MariaDB` connector logs while it writes payloads, in each payload transport: its payload
//! transport once at its connection, and no SQL text and no payload, in any encoding.

use std::num::NonZeroU64;
use std::sync::Arc;

use anyhow::bail;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_storage::DatabaseConfig;
use spider_storage::PayloadTransport;
use spider_storage::db::ChildJobInsertion;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::JobIdRangeReservation;
use spider_storage::db::JobStateUpdate;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::RootJobInsertion;
use spider_storage::db::StartedRootCreation;
use spider_storage::db::SubmissionLookup;
use spider_storage::db::TreeTransition;
use spider_storage::job_submission::ValidatedCompressedJobSubmission;

use crate::log_capture::CapturedLogs;
use crate::mariadb_infra::IsolatedTestDb;
use crate::mariadb_infra::TEST_LOCK_WAIT_TIMEOUT;
use crate::mariadb_infra::create_test_resource_group;
use crate::task_graph_builder::submission_with_input;

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_connector_creating_and_ending_a_tree_logs_its_transport_and_no_sql_text_or_payload()
-> anyhow::Result<()> {
    for payload_transport in [PayloadTransport::Binary, PayloadTransport::Text] {
        create_and_end_a_tree_and_check_its_logs(payload_transport).await?;
    }
    Ok(())
}

/// Creates two root jobs, registers a child of one and ends the tree with two connectors in
/// `payload_transport` on a new isolated database, capturing every log event of the current thread,
/// and checks that the events hold each connector's payload transport once and no SQL text or
/// payload.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`MariaDbStorageConnector::connect`]'s errors.
/// * [`InternalJobOrchestration::ensure_resource_group_exists`]'s errors.
/// * [`SerializedTaskOutputs::serialize_with_size_hint`]'s errors.
/// * [`reserve_job_ids`]'s errors.
/// * [`create_root`]'s errors.
/// * [`InternalJobOrchestration::apply_tree_transition`]'s errors.
///
/// # Panics
///
/// Panics if the check fails.
async fn create_and_end_a_tree_and_check_its_logs(
    payload_transport: PayloadTransport,
) -> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let logs = CapturedLogs::default();
    let capture = logs.capture();
    let config = DatabaseConfig {
        payload_transport,
        ..isolated_test_db.config()
    };
    let other = MariaDbStorageConnector::connect(&config).await?;
    let storage = MariaDbStorageConnector::connect(&config).await?;
    let resource_group_id = create_test_resource_group(&other).await;
    storage
        .ensure_resource_group_exists(resource_group_id)
        .await?;

    let root_submission = submission_with_input(&rand::random::<[u8; 256]>())
        .into_parts()
        .2;
    let child_submission = Arc::new(
        submission_with_input(&rand::random::<[u8; 256]>())
            .into_parts()
            .2,
    );
    let root_outputs: Vec<TaskOutput> = vec![rand::random::<[u8; 256]>().to_vec()];
    let child_outputs: Vec<TaskOutput> = vec![rand::random::<[u8; 256]>().to_vec()];
    let token = SubmissionToken::generate();
    let mut payloads = vec![token.as_bytes().to_vec()];
    for submission in [&root_submission, child_submission.as_ref()] {
        payloads.extend(submission_payloads(submission));
    }
    for outputs in [&root_outputs, &child_outputs] {
        payloads.push(SerializedTaskOutputs::serialize_with_size_hint(outputs)?.to_raw());
    }

    let job_ids = reserve_job_ids(&storage, 3).await?;
    let (root_id, first_attempt_id, child_id) = (job_ids[0], job_ids[1], job_ids[2]);
    create_root(
        &storage,
        RootJobInsertion {
            job_id: root_id,
            resource_group_id,
            compressed_job_submission: root_submission,
            submission_token: token,
            first_attempt: false,
        },
    )
    .await?;
    create_root(
        &storage,
        RootJobInsertion {
            job_id: first_attempt_id,
            resource_group_id,
            compressed_job_submission: submission_with_input(&[]).into_parts().2,
            submission_token: token,
            first_attempt: true,
        },
    )
    .await?;

    storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![JobStateUpdate {
                    outputs: Some(root_outputs),
                    ..JobStateUpdate::new(root_id, JobState::Running, JobState::BlockingOnChildren)
                }],
                child_insertions: vec![ChildJobInsertion {
                    parent_id: root_id,
                    root_id,
                    depth: 1,
                    resource_group_id,
                    is_continuation: false,
                    state: JobState::Running,
                    compressed_job_submission: child_submission,
                }],
            },
            &[child_id],
        )
        .await?;
    storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![
                    JobStateUpdate {
                        outputs: Some(child_outputs),
                        ..JobStateUpdate::new(child_id, JobState::Running, JobState::Succeeded)
                    },
                    JobStateUpdate::new(root_id, JobState::BlockingOnChildren, JobState::Succeeded),
                ],
                child_insertions: Vec::new(),
            },
            &[],
        )
        .await?;
    drop(capture);

    assert_logged_transport(&logs, payload_transport, 2);
    assert_no_sql_text(&logs);
    for payload in &payloads {
        logs.assert_no_payload(payload);
    }
    drop((storage, other));
    isolated_test_db.drop_database().await;
    Ok(())
}

/// Creates the root job of `insertion`: opens its creation transaction and finishes it, or, for a
/// first attempt, defers its creation and starts it.
///
/// # Errors
///
/// ## Returned directly
///
/// * [`anyhow::Error`] if a repeated submission finds a job of its token.
///
/// ## Forwarded from calls
///
/// * [`InternalJobOrchestration::open_root_creation`]'s errors.
/// * [`InternalJobOrchestration::start_root_creation`]'s errors.
/// * [`InternalJobOrchestration::finish_root_creation`]'s errors.
async fn create_root(
    storage: &MariaDbStorageConnector,
    insertion: RootJobInsertion,
) -> anyhow::Result<()> {
    let pending = if insertion.first_attempt {
        storage.defer_root_creation(insertion)
    } else {
        let SubmissionLookup::Unsubmitted(pending) = storage.open_root_creation(insertion).await?
        else {
            bail!("a new token should find no job");
        };
        pending
    };
    if let StartedRootCreation::Open(open) = storage.start_root_creation(pending).await? {
        storage.finish_root_creation(open).await?;
    }
    Ok(())
}

/// Checks that `logs` hold `num_connectors` events of a connector's payload transport, one per
/// connector, each an `INFO` event naming `payload_transport`.
///
/// # Panics
///
/// Panics if the check fails.
fn assert_logged_transport(
    logs: &CapturedLogs,
    payload_transport: PayloadTransport,
    num_connectors: usize,
) {
    let transport_events: Vec<_> = logs
        .events()
        .into_iter()
        .filter(|event| event.field("payload_transport").is_some())
        .collect();
    assert_eq!(
        transport_events.len(),
        num_connectors,
        "each connector should log its payload transport once, got {transport_events:?}"
    );
    let expected_transport = payload_transport.to_string();
    assert!(
        transport_events
            .iter()
            .all(|event| event.level == tracing::Level::INFO
                && event.field("payload_transport") == Some(expected_transport.as_str())
                && event.field("message") == Some("Database payload transport configured.")),
        "each connector should log its payload transport, got {transport_events:?}"
    );
}

/// Checks that no event of `logs` holds SQL text: no event of sqlx's statement log, no hex literal
/// and no name of a storage table.
///
/// # Panics
///
/// Panics if an event holds SQL text.
fn assert_no_sql_text(logs: &CapturedLogs) {
    const TABLE_NAMES: [&str; 3] = ["`jobs`", "`storage_fence`", "`resource_groups`"];

    for event in logs.events() {
        let text = event.text();
        assert!(
            !event.target.starts_with("sqlx::query"),
            "sqlx logged a statement: {text}"
        );
        assert!(
            !text.contains("X'"),
            "a log event holds a hex literal: {text}"
        );
        for table_name in TABLE_NAMES {
            assert!(
                !text.contains(table_name),
                "a log event holds SQL text: {text}"
            );
        }
    }
}

/// # Returns
///
/// The compressed serialized task graph and job inputs of `submission`, as the database stores
/// them.
fn submission_payloads(submission: &ValidatedCompressedJobSubmission) -> [Vec<u8>; 2] {
    [
        submission.compressed_serialized_task_graph().to_vec(),
        submission.compressed_serialized_job_inputs().to_vec(),
    ]
}

/// # Returns
///
/// `num_ids` consecutive job IDs reserved from `storage` on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`JobIdRangeReservation::reserve_job_id_range`]'s errors.
///
/// # Panics
///
/// Panics if `num_ids` is zero.
async fn reserve_job_ids(
    storage: &MariaDbStorageConnector,
    num_ids: u64,
) -> anyhow::Result<Vec<JobId>> {
    let first = storage
        .reserve_job_id_range(
            NonZeroU64::new(num_ids).expect("at least one job ID should be reserved"),
            TEST_LOCK_WAIT_TIMEOUT,
        )
        .await?
        .first()
        .get();
    Ok((first..first + num_ids).map(JobId::from).collect())
}
