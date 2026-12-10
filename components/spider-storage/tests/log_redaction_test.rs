//! What a `MariaDB` connector logs while it writes payloads: no SQL text and no payload, in any
//! encoding.

use std::num::NonZeroU64;
use std::sync::Arc;

use anyhow::bail;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::SerializedTaskOutputs;
use spider_core::types::io::TaskOutput;
use spider_storage::db::ChildJobInsertion;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::JobIdRangeReservation;
use spider_storage::db::JobStateUpdate;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::RootJobInsertion;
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
async fn a_connector_that_creates_registers_and_ends_a_tree_logs_no_sql_text_and_no_payload()
-> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let logs = CapturedLogs::default();
    let capture = logs.capture();
    let other = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
    let storage = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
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

    assert_no_sql_text(&logs);
    for payload in &payloads {
        logs.assert_no_payload(payload);
    }
    drop((storage, other));
    isolated_test_db.drop_database().await;
    Ok(())
}

/// Creates the root job of `insertion`: opens its creation transaction, or defers it for a first
/// attempt, and then finishes it.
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
/// * [`InternalJobOrchestration::ensure_root_creation_open`]'s errors.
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
    let open = storage.ensure_root_creation_open(pending).await?;
    storage.finish_root_creation(open).await?;
    Ok(())
}

/// Checks that no event of `logs` holds SQL text: no event of sqlx's statement log, no hex literal
/// and no name of a storage table.
///
/// # Panics
///
/// Panics if an event holds SQL text.
fn assert_no_sql_text(logs: &CapturedLogs) {
    const TABLE_NAMES: [&str; 4] = [
        "`jobs`",
        "`storage_fence`",
        "`job_submission_tokens`",
        "`resource_groups`",
    ];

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
