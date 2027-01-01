//! What a `MariaDB` connector writes and sends in each payload transport: the same rows, with its
//! payload statements prepared in binary transport and batched as text in text transport.

use std::num::NonZeroU64;
use std::sync::Arc;

use anyhow::bail;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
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
use sqlx::MySqlPool;

use crate::db_proxy::Command;
use crate::db_proxy::CommandKind;
use crate::db_proxy::DbProxy;
use crate::mariadb_infra::IsolatedTestDb;
use crate::mariadb_infra::TEST_LOCK_WAIT_TIMEOUT;
use crate::mariadb_infra::create_raw_pool;
use crate::mariadb_infra::create_test_resource_group;
use crate::task_graph_builder::incompressible;
use crate::task_graph_builder::submission_with_input;

/// A committed job row, with its IDs as offsets from the first job ID of its test.
type CommittedJob = (
    u64,
    Option<u64>,
    Option<u64>,
    u16,
    JobState,
    Vec<u8>,
    Vec<u8>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Option<String>,
);

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn both_payload_transports_write_the_same_rows_and_send_payloads_by_their_transport()
-> anyhow::Result<()> {
    let mut committed = Vec::new();
    for payload_transport in [PayloadTransport::Binary, PayloadTransport::Text] {
        let isolated_test_db = IsolatedTestDb::create().await;
        let config = isolated_test_db.config();
        let proxy = DbProxy::start(&config).await;
        let storage = MariaDbStorageConnector::connect(&DatabaseConfig {
            payload_transport,
            ..proxy.config(&config)
        })
        .await?;
        let pool = create_raw_pool(&config).await;
        let resource_group_id = create_test_resource_group(&storage).await;
        let start = proxy.next_command_sequence();

        let first_id = create_and_end_a_tree(&storage, resource_group_id).await?;

        let commands: Vec<Command> = proxy
            .connections()
            .into_iter()
            .flat_map(|connection| connection.commands)
            .filter(|command| command.sequence >= start)
            .collect();
        let is_text_payload_statement = |command: &Command| {
            command.query.as_deref().is_some_and(|query| {
                query.contains("INSERT INTO `jobs`")
                    || query.contains("`serialized_job_outputs` = CASE")
            })
        };
        let num_executions = commands
            .iter()
            .filter(|command| command.kind == CommandKind::StmtExecute)
            .count();
        match payload_transport {
            PayloadTransport::Binary => {
                assert!(
                    !commands.iter().any(is_text_payload_statement),
                    "binary transport should send no payload statement as text"
                );
                assert_eq!(
                    num_executions, 6,
                    "binary transport should prepare two root inserts, a registration's update \
                     and insert, a tree end's update with outputs and its update with an error \
                     message"
                );
            }
            PayloadTransport::Text => {
                assert_eq!(
                    commands
                        .iter()
                        .filter(|command| is_text_payload_statement(command))
                        .count(),
                    4,
                    "text transport should batch the repeat's root insert, a registration's \
                     update and insert, and a tree end's update with outputs as text"
                );
                assert_eq!(
                    num_executions, 2,
                    "text transport should prepare only the first attempt's root insert and the \
                     update with an error message"
                );
            }
        }
        committed.push(committed_rows(&pool, first_id).await?);

        pool.close().await;
        drop(storage);
        drop(proxy);
        isolated_test_db.drop_database().await;
    }
    let [binary, text] = committed.as_slice() else {
        bail!("each transport should have committed rows");
    };
    assert_eq!(binary.0.len(), 5, "every job should be committed");
    assert_eq!(binary, text);
    Ok(())
}

/// Creates two root jobs in `resource_group_id` with `storage`, a repeat and a first attempt of one
/// submission token, registers three children of the first root with its outputs, and ends the
/// children (one succeeded with outputs, one cancelled, one failed with an error message) and the
/// root.
///
/// # Returns
///
/// The first of the jobs' consecutive IDs on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`JobIdRangeReservation::reserve_job_id_range`]'s errors.
/// * [`create_root`]'s errors.
/// * [`InternalJobOrchestration::apply_tree_transition`]'s errors.
async fn create_and_end_a_tree(
    storage: &MariaDbStorageConnector,
    resource_group_id: ResourceGroupId,
) -> anyhow::Result<JobId> {
    let first_id = storage
        .reserve_job_id_range(
            NonZeroU64::new(5).expect("five should be non-zero"),
            TEST_LOCK_WAIT_TIMEOUT,
        )
        .await?
        .first();
    let job_id = |offset: u64| JobId::from(first_id.get() + offset);
    let token = SubmissionToken::from_bytes([7; SubmissionToken::LEN]);
    for (offset, first_attempt) in [(0, false), (1, true)] {
        create_root(
            storage,
            RootJobInsertion {
                job_id: job_id(offset),
                resource_group_id,
                compressed_job_submission: submission_with_input(&incompressible(1_000 + offset))
                    .into_parts()
                    .2,
                submission_token: token,
                first_attempt,
            },
        )
        .await?;
    }

    let root_id = job_id(0);
    let child_ids = [job_id(2), job_id(3), job_id(4)];
    let outputs = |num_bytes: u64| -> Vec<TaskOutput> { vec![incompressible(num_bytes)] };
    storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![JobStateUpdate {
                    outputs: Some(outputs(300)),
                    ..JobStateUpdate::new(root_id, JobState::Running, JobState::BlockingOnChildren)
                }],
                child_insertions: (0..3)
                    .map(|index| ChildJobInsertion {
                        parent_id: root_id,
                        root_id,
                        depth: 1,
                        resource_group_id,
                        is_continuation: false,
                        state: JobState::Running,
                        compressed_job_submission: Arc::new(
                            submission_with_input(&incompressible(2_000 + index))
                                .into_parts()
                                .2,
                        ),
                    })
                    .collect(),
            },
            &child_ids,
        )
        .await?;
    storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![
                    JobStateUpdate {
                        outputs: Some(outputs(400)),
                        ..JobStateUpdate::new(child_ids[0], JobState::Running, JobState::Succeeded)
                    },
                    JobStateUpdate::new(child_ids[1], JobState::Running, JobState::Cancelled),
                    JobStateUpdate {
                        error_message: Some("the task failed".to_owned()),
                        ..JobStateUpdate::new(child_ids[2], JobState::Running, JobState::Failed)
                    },
                    JobStateUpdate::new(root_id, JobState::BlockingOnChildren, JobState::Succeeded),
                ],
                child_insertions: Vec::new(),
            },
            &[],
        )
        .await?;
    Ok(first_id)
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

/// # Returns
///
/// A tuple on success, containing:
///
/// * Every committed job row in `pool`'s database by ascending ID, with its IDs as offsets from
///   `first_id`.
/// * The submission token of every job that carries one, with the job's ID as an offset from
///   `first_id`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryAs::fetch_all`]'s errors.
async fn committed_rows(
    pool: &MySqlPool,
    first_id: JobId,
) -> anyhow::Result<(Vec<CommittedJob>, Vec<(Vec<u8>, u64)>)> {
    let jobs = sqlx::query_as(
        "SELECT `id` - ?, `parent_id` - ?, `root_id` - ?, `depth`, `state`, \
         `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`, `payload`, \
         `serialized_job_outputs`, `error_message` FROM `jobs` ORDER BY `id`;",
    )
    .bind(first_id)
    .bind(first_id)
    .bind(first_id)
    .fetch_all(pool)
    .await?;
    let tokens = sqlx::query_as(
        "SELECT `submission_token`, `id` - ? FROM `jobs` WHERE `submission_token` IS NOT NULL \
         ORDER BY `id`;",
    )
    .bind(first_id)
    .fetch_all(pool)
    .await?;
    Ok((jobs, tokens))
}
