//! Which resource group checks of a `MariaDB` connector read the database, counted by a proxy
//! between the connector and the database.

use std::num::NonZeroU64;

use anyhow::bail;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_storage::db::DbError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::JobIdRangeReservation;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::ResourceGroupManagement;
use spider_storage::db::RootJobInsertion;
use spider_storage::db::StartedRootCreation;
use spider_storage::db::SubmissionLookup;

use crate::db_proxy::DbProxy;
use crate::mariadb_infra::IsolatedTestDb;
use crate::mariadb_infra::TEST_LOCK_WAIT_TIMEOUT;
use crate::mariadb_infra::create_raw_pool;
use crate::task_graph_builder::build_flat_task_graph;
use crate::task_graph_builder::create_validated_submission;

/// The start of the text query that reads one resource group.
const RESOURCE_GROUP_READ_PREFIX: &str = "SELECT `id` FROM `resource_groups` WHERE `id` = ";

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_resource_groups_that_a_connector_loads_or_creates_are_checked_without_a_round_trip()
-> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let other = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
    let loaded_ids = [
        other.add(credentials("loaded-0", b"password")).await?,
        other.add(credentials("loaded-1", b"password")).await?,
    ];
    let verified_credentials = credentials("verified", b"password");
    let verified_id = other.add(verified_credentials.clone()).await?;
    let (proxy, storage) = connect_through_proxy(&isolated_test_db).await?;

    let added_id = storage.add(credentials("added", b"password")).await?;
    let inserted_id = storage
        .add_or_verify(credentials("inserted", b"password"))
        .await?;
    assert_eq!(
        storage.add_or_verify(verified_credentials).await?,
        verified_id
    );
    let num_round_trips = proxy.num_round_trips();
    for resource_group_id in loaded_ids
        .into_iter()
        .chain([added_id, inserted_id, verified_id])
    {
        storage
            .ensure_resource_group_exists(resource_group_id)
            .await?;
    }
    assert_eq!(
        proxy.num_round_trips(),
        num_round_trips,
        "a loaded, added, inserted or verified resource group should be checked without a round \
         trip"
    );

    drop(proxy);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn an_unknown_resource_group_is_read_on_every_check_until_it_is_found() -> anyhow::Result<()>
{
    let isolated_test_db = IsolatedTestDb::create().await;
    let (proxy, storage) = connect_through_proxy(&isolated_test_db).await?;
    let other = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
    let later_id =
        ResourceGroupId::from(other.add(credentials("first", b"password")).await?.get() + 1);

    for _ in 0..2 {
        let num_reads = num_resource_group_reads(&proxy);
        let result = storage.ensure_resource_group_exists(later_id).await;
        assert!(
            matches!(result, Err(DbError::ResourceGroupNotFound(id)) if id == later_id),
            "an absent resource group should not be found, got {result:?}"
        );
        assert_eq!(
            num_resource_group_reads(&proxy),
            num_reads + 1,
            "an absent resource group should be read once on each check"
        );
    }
    assert_eq!(
        other.add(credentials("later", b"password")).await?,
        later_id
    );
    let num_reads = num_resource_group_reads(&proxy);
    storage.ensure_resource_group_exists(later_id).await?;
    assert_eq!(
        num_resource_group_reads(&proxy),
        num_reads + 1,
        "a resource group that another connector created should be read once"
    );
    let num_round_trips = proxy.num_round_trips();
    storage.ensure_resource_group_exists(later_id).await?;
    assert_eq!(
        proxy.num_round_trips(),
        num_round_trips,
        "a resource group that the connector found should be checked without a round trip"
    );

    drop(proxy);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_failed_resource_group_creation_or_verification_leaves_the_resource_group_unknown()
-> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let (proxy, storage) = connect_through_proxy(&isolated_test_db).await?;
    let other = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;
    let duplicate_id = other.add(credentials("duplicate", b"password")).await?;
    let protected_id = other.add(credentials("protected", b"password")).await?;

    let duplicate = storage.add(credentials("duplicate", b"password")).await;
    assert!(
        matches!(duplicate, Err(DbError::ResourceGroupAlreadyExists(_))),
        "a duplicate resource group should be rejected, got {duplicate:?}"
    );
    let wrong_password = storage
        .add_or_verify(credentials("protected", b"wrong"))
        .await;
    assert!(
        matches!(wrong_password, Err(DbError::InvalidPassword(id)) if id == protected_id),
        "a wrong password should be rejected, got {wrong_password:?}"
    );
    for resource_group_id in [duplicate_id, protected_id] {
        let num_reads = num_resource_group_reads(&proxy);
        storage
            .ensure_resource_group_exists(resource_group_id)
            .await?;
        assert_eq!(
            num_resource_group_reads(&proxy),
            num_reads + 1,
            "a resource group that a failed call met should still be read"
        );
    }

    drop(proxy);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_root_creation_in_a_known_resource_group_whose_row_is_gone_is_corruption()
-> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let raw_pool = create_raw_pool(&config).await;
    let storage = MariaDbStorageConnector::connect(&config).await?;
    let resource_group_id = storage.add(credentials("deleted", b"password")).await?;
    sqlx::query("DELETE FROM `resource_groups` WHERE `id` = ?;")
        .bind(resource_group_id)
        .execute(&raw_pool)
        .await?;
    storage
        .ensure_resource_group_exists(resource_group_id)
        .await?;

    for (first_attempt, deferred, expected_message) in [
        (
            false,
            false,
            "inserting the submitted job's row broke a key",
        ),
        (true, false, "inserting the submitted job's row broke a key"),
        (true, true, "the resource group of submitted job"),
    ] {
        let what = format!("first attempt {first_attempt}, deferred {deferred}");
        let (graph, task_graph_input) = build_flat_task_graph(1, 1, false, false);
        let insertion = RootJobInsertion {
            job_id: storage
                .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
                .await?
                .first(),
            resource_group_id,
            compressed_job_submission: create_validated_submission(graph, task_graph_input)
                .into_parts()
                .2,
            submission_token: SubmissionToken::generate(),
            first_attempt,
        };
        let pending = if deferred {
            storage.defer_root_creation(insertion)
        } else {
            match storage.open_root_creation(insertion).await? {
                SubmissionLookup::Unsubmitted(pending) => pending,
                SubmissionLookup::Submitted { job_id, .. } => {
                    bail!("{what}: a new token should find no job, found {job_id}")
                }
            }
        };
        let result = match storage.start_root_creation(pending).await {
            Ok(StartedRootCreation::Open(open)) => storage.finish_root_creation(open).await,
            Ok(StartedRootCreation::Committed) => Ok(()),
            Err(e) => Err(e),
        };
        assert!(
            matches!(
                &result,
                Err(DbError::CorruptedDbState(message)) if message.starts_with(expected_message)
            ),
            "{what}: a root job inserted into a deleted resource group should break an invariant, \
             got {result:?}"
        );
    }
    let num_job_rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
        .fetch_one(&raw_pool)
        .await?;
    assert_eq!(num_job_rows, 0);

    raw_pool.close().await;
    isolated_test_db.drop_database().await;
    Ok(())
}

/// # Returns
///
/// The number of text queries that read one resource group, which `proxy` has seen on every
/// connection.
fn num_resource_group_reads(proxy: &DbProxy) -> usize {
    proxy
        .connections()
        .iter()
        .flat_map(|connection| &connection.commands)
        .filter(|command| {
            command
                .query
                .as_deref()
                .is_some_and(|query| query.starts_with(RESOURCE_GROUP_READ_PREFIX))
        })
        .count()
}

/// Connects a connector to `isolated_test_db` through a new proxy.
///
/// # Returns
///
/// A tuple on success, containing:
///
/// * The proxy.
/// * The connector.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`MariaDbStorageConnector::connect`]'s errors.
async fn connect_through_proxy(
    isolated_test_db: &IsolatedTestDb,
) -> anyhow::Result<(DbProxy, MariaDbStorageConnector)> {
    let config = isolated_test_db.config();
    let proxy = DbProxy::start(&config).await;
    let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
    Ok((proxy, storage))
}

/// # Returns
///
/// The credentials of the resource group `external_id`, with `password`.
fn credentials(external_id: &str, password: &[u8]) -> ExternalResourceGroupCredentials {
    ExternalResourceGroupCredentials::new(external_id.to_owned(), password.to_vec())
}
