//! Job ID allocation on `MariaDB`: the fenced range reservation, its round trips and its overflow
//! check, the counter's startup raise over the IDs of an older binary, and reservations and
//! allocations while the counter's row is locked.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_storage::db::ChildJobInsertion;
use spider_storage::db::DbError;
use spider_storage::db::ExternalJobOrchestration;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::JobIdRangeReservation;
use spider_storage::db::JobIdReservationError;
use spider_storage::db::JobStateUpdate;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::TreeTransition;
use spider_storage::state::JobIdAllocatorConfig;
use spider_storage::state::StorageServerError;
use sqlx::MySqlPool;
use sqlx::Row;

use super::db_proxy::CommandKind;
use super::db_proxy::ConnectionRecord;
use super::db_proxy::DbProxy;
use super::mariadb_infra::IsolatedTestDb;
use super::mariadb_infra::TEST_LOCK_WAIT_TIMEOUT;
use super::mariadb_infra::create_raw_pool;
use super::mariadb_infra::create_test_resource_group;
use super::mariadb_infra::has_mysql_error_number;
use super::mariadb_infra::register_job;
use super::mariadb_infra::test_fence_id;
use super::runtime_infra::HOOK_TIMEOUT;
use super::runtime_infra::JobShape;
use super::runtime_infra::ROUND_OPEN_PREFIX;
use super::runtime_infra::TestEnv;
use super::task_graph_builder::submission_with_input;

/// The start of the batch that reads and advances the job ID counter.
const COUNTER_ADVANCE_PREFIX: &str = "SELECT `next_id` FROM `job_id_allocator`";

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn reserved_ranges_are_consecutive_across_sessions_and_a_fenced_session_reserves_none()
-> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let first_config = isolated_test_db.config();
    let first = MariaDbStorageConnector::connect(&first_config).await?;
    let other_fence = MariaDbStorageConnector::connect(&isolated_test_db.config()).await?;

    let mut previous_end: Option<JobId> = None;
    for (storage, num_ids) in [
        (&first, 10),
        (&other_fence, 1),
        (&first, 4096),
        (&other_fence, 7),
    ] {
        let range = storage
            .reserve_job_id_range(
                NonZeroU64::new(num_ids).expect("non-zero"),
                TEST_LOCK_WAIT_TIMEOUT,
            )
            .await?;
        if let Some(previous_end) = previous_end {
            assert_eq!(
                range.first(),
                previous_end,
                "each range should start where the previous one, of any fence ID, ended"
            );
        }
        assert_eq!(range.len(), num_ids);
        previous_end = Some(range.end());
    }

    let newer = MariaDbStorageConnector::connect(&first_config).await?;
    let result = first
        .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
        .await;
    assert!(
        matches!(result, Err(DbError::Fenced { .. })),
        "a reservation of a fenced session gave {result:?}"
    );
    assert_eq!(
        newer
            .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
            .await?
            .first(),
        previous_end.expect("a range should have been reserved"),
        "a fenced reservation should reserve nothing"
    );

    drop((first, other_fence, newer));
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_job_id_counter_starts_above_every_id_that_auto_increment_handed_out()
-> anyhow::Result<()> {
    const NUM_LEGACY_JOBS: usize = 10;
    const NUM_KEPT_LEGACY_JOBS: usize = 5;

    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let pool = create_raw_pool(&config).await;
    let legacy = MariaDbStorageConnector::connect(&config).await?;
    let resource_group_id = create_test_resource_group(&legacy).await;
    drop(legacy);
    sqlx::raw_sql("DROP TABLE `job_id_allocator`;")
        .execute(&pool)
        .await?;
    let submission = submission_with_input(b"legacy");
    let mut legacy_job_ids = Vec::with_capacity(NUM_LEGACY_JOBS);
    for _ in 0..NUM_LEGACY_JOBS {
        let result = sqlx::query(
            "INSERT INTO `jobs` (`resource_group_id`, `compressed_serialized_task_graph`, \
             `compressed_serialized_job_inputs`) VALUES (?, ?, ?);",
        )
        .bind(resource_group_id)
        .bind(submission.compressed().compressed_serialized_task_graph())
        .bind(submission.compressed().compressed_serialized_job_inputs())
        .execute(&pool)
        .await?;
        legacy_job_ids.push(result.last_insert_id());
    }
    sqlx::query("DELETE FROM `jobs` WHERE `id` > ?;")
        .bind(legacy_job_ids[NUM_KEPT_LEGACY_JOBS - 1])
        .execute(&pool)
        .await?;

    let storage = MariaDbStorageConnector::connect(&config).await?;
    let first_id = storage
        .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
        .await?
        .first();
    assert!(
        legacy_job_ids
            .iter()
            .all(|legacy_id| first_id.get() > *legacy_id),
        "the first ID {first_id:?} should be above every ID that AUTO_INCREMENT handed out, \
         {legacy_job_ids:?}, including the deleted ones"
    );
    let mut explicit_ids = Vec::new();
    for _ in 0..3 {
        explicit_ids
            .push(register_job(&storage, resource_group_id, submission.compressed()).await?);
    }
    let auto_increment: u64 = sqlx::query("SHOW TABLE STATUS LIKE 'jobs';")
        .fetch_one(&pool)
        .await?
        .try_get("Auto_increment")?;
    assert!(
        explicit_ids.iter().all(|id| auto_increment > id.get()),
        "the AUTO_INCREMENT counter {auto_increment} should be above every explicit ID, \
         {explicit_ids:?}"
    );

    pool.close().await;
    drop(storage);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_id_handed_out_twice_is_corruption_and_writes_nothing() -> anyhow::Result<()> {
    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let storage = MariaDbStorageConnector::connect(&config).await?;
    let pool = create_raw_pool(&config).await;
    let resource_group_id = create_test_resource_group(&storage).await;
    let submission = submission_with_input(b"twice");
    let parent_id = register_job(&storage, resource_group_id, submission.compressed()).await?;
    let taken_id = register_job(&storage, resource_group_id, submission.compressed()).await?;
    storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![JobStateUpdate::new(
                    parent_id,
                    JobState::Ready,
                    JobState::Running,
                )],
                child_insertions: Vec::new(),
            },
            &[],
        )
        .await?;

    let result = storage
        .register(taken_id, resource_group_id, submission.compressed())
        .await;
    assert!(
        matches!(result, Err(DbError::CorruptedDbState(_))),
        "a registration under a taken ID gave {result:?}"
    );
    let (_, _, compressed_job_submission) = submission.into_parts();
    let result = storage
        .apply_tree_transition(
            TreeTransition {
                updates: vec![JobStateUpdate::new(
                    parent_id,
                    JobState::Running,
                    JobState::BlockingOnChildren,
                )],
                child_insertions: vec![ChildJobInsertion {
                    parent_id,
                    root_id: parent_id,
                    depth: 1,
                    resource_group_id,
                    is_continuation: false,
                    state: JobState::Running,
                    compressed_job_submission: Arc::new(compressed_job_submission),
                }],
            },
            &[taken_id],
        )
        .await;
    assert!(
        matches!(result, Err(DbError::CorruptedDbState(_))),
        "a child insertion under a taken ID gave {result:?}"
    );

    assert_eq!(storage.get_state(parent_id).await?, JobState::Running);
    assert_eq!(storage.get_state(taken_id).await?, JobState::Ready);
    let num_jobs: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM `jobs`;")
        .fetch_one(&pool)
        .await?;
    assert_eq!(num_jobs, 2);
    pool.close().await;
    drop(storage);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_locked_job_id_counter_fails_only_the_allocations_that_need_a_new_range()
-> anyhow::Result<()> {
    const RANGE_SIZE: u64 = 1024;
    const RESERVATION_TIMEOUT: Duration = Duration::from_millis(500);

    let env = TestEnv::start_with_job_id_allocator(JobIdAllocatorConfig::new(
        RANGE_SIZE,
        RANGE_SIZE,
        RESERVATION_TIMEOUT,
    )?)
    .await;
    let mut counter_lock = env.pool.begin().await?;
    sqlx::query("SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0 FOR UPDATE;")
        .execute(&mut *counter_lock)
        .await?;

    let filler_id = env.start_root(&JobShape::ONE_TASK).await;
    let num_filler_children = usize::try_from(RANGE_SIZE)? - 2;
    let filler_children = env
        .register_children(
            filler_id,
            b"filler",
            &vec![JobShape::ONE_TASK; num_filler_children],
        )
        .await;
    assert_eq!(filler_children.len(), num_filler_children);
    let parent_id = env.start_root(&JobShape::ONE_TASK).await;

    let submission = JobShape::ONE_TASK.child().job;
    let result = env
        .service
        .register_job(
            env.resource_group_id,
            submission.compressed_serialized_task_graph,
            submission.compressed_serialized_job_inputs,
        )
        .await;
    assert!(
        matches!(
            &result,
            Err(StorageServerError::Db(DbError::JobIdReservationFailed(
                JobIdReservationError::TimedOut(timeout)
            ))) if *timeout == RESERVATION_TIMEOUT
        ),
        "a registration that needs a new range while the counter is locked gave {result:?}"
    );
    assert!(
        result.as_ref().is_err_and(|error| !error.is_fatal()),
        "a registration's failed allocation should not be fatal"
    );
    assert!(!env.is_fatal());

    let task_instance_id = env.create_instance(parent_id, TaskId::Index(0)).await;
    let result = env
        .task_success(
            parent_id,
            0,
            task_instance_id,
            b"parent",
            vec![JobShape::ONE_TASK.child()],
        )
        .await;
    assert!(
        result.is_err(),
        "a registering report whose round cannot allocate its children's IDs gave {result:?}"
    );
    assert!(
        env.is_fatal(),
        "a round whose ID allocation fails should be fatal"
    );
    assert_eq!(env.row_state(parent_id).await, JobState::Running);
    assert_eq!(env.children_of(parent_id).await, Vec::<JobId>::new());

    counter_lock.rollback().await?;
    let env = env.restart().await;
    let (graph, inputs) = JobShape::ONE_TASK.build();
    let new_job_id = env.register_job(&graph, &inputs).await;
    assert!(
        filler_children
            .iter()
            .chain([&filler_id, &parent_id])
            .all(|job_id| new_job_id.get() > job_id.get()),
        "a job created after the restart should have a larger ID than every earlier job"
    );
    env.finish().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_reservation_stops_waiting_for_a_locked_job_id_counter_after_its_lock_wait_timeout()
-> anyhow::Result<()> {
    const MYSQL_ER_LOCK_WAIT_TIMEOUT: u16 = 1205;
    const LOCK_WAIT_TIMEOUT: Duration = Duration::from_secs(1);

    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let storage = MariaDbStorageConnector::connect(&config).await?;
    let pool = create_raw_pool(&config).await;
    let mut counter_lock = pool.begin().await?;
    sqlx::query("SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0 FOR UPDATE;")
        .execute(&mut *counter_lock)
        .await?;

    let result = tokio::time::timeout(
        LOCK_WAIT_TIMEOUT * 10,
        storage.reserve_job_id_range(NonZeroU64::MIN, LOCK_WAIT_TIMEOUT),
    )
    .await?;
    assert!(
        matches!(
            &result,
            Err(DbError::Sql(error)) if has_mysql_error_number(error, MYSQL_ER_LOCK_WAIT_TIMEOUT)
        ),
        "a reservation while the counter is locked gave {result:?}"
    );

    counter_lock.rollback().await?;
    storage
        .reserve_job_id_range(NonZeroU64::MIN, LOCK_WAIT_TIMEOUT)
        .await?;
    pool.close().await;
    drop(storage);
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_reservation_opens_with_its_fence_read_and_commits_with_its_counter_advance()
-> anyhow::Result<()> {
    const NUM_IDS: NonZeroU64 = NonZeroU64::new(4096).expect("4096 is not zero");

    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let proxy = DbProxy::start(&config).await;
    let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
    let expected_queries = [
        format!(
            "{ROUND_OPEN_PREFIX} WHERE `id` = {} LOCK IN SHARE MODE",
            test_fence_id(&config)
        ),
        format!(
            "{COUNTER_ADVANCE_PREFIX} WHERE `id` = 0 FOR UPDATE WAIT 5; UPDATE `job_id_allocator` \
             SET `next_id` = `next_id` + 4096 WHERE `id` = 0 AND `next_id` <= {}; COMMIT",
            u64::MAX - NUM_IDS.get()
        ),
    ];

    let mut previous_end: Option<JobId> = None;
    for _ in 0..2 {
        let range = storage
            .reserve_job_id_range(NUM_IDS, TEST_LOCK_WAIT_TIMEOUT)
            .await?;
        if let Some(previous_end) = previous_end {
            assert_eq!(range.first(), previous_end);
        }
        previous_end = Some(range.end());

        let connection = wait_for_reservation_end(&proxy).await;
        assert_eq!(
            reservation_queries(&connection),
            expected_queries,
            "a reservation should take two round trips, both text queries, on a cold connection \
             as on a warm one"
        );
        assert!(
            !connection.is_closed(),
            "a committed reservation should return its connection to the pool"
        );
    }

    drop((storage, proxy));
    isolated_test_db.drop_database().await;
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn an_advance_beyond_the_largest_job_id_is_corruption_that_writes_nothing_and_is_fatal()
-> anyhow::Result<()> {
    const OVERFLOWING_COUNTER: u64 = u64::MAX - 1;
    const RANGE_SIZE: u64 = 1024;

    let isolated_test_db = IsolatedTestDb::create().await;
    let config = isolated_test_db.config();
    let pool = create_raw_pool(&config).await;
    let proxy = DbProxy::start(&config).await;
    let storage = MariaDbStorageConnector::connect(&proxy.config(&config)).await?;
    set_job_id_counter(&pool, OVERFLOWING_COUNTER).await?;

    let result = storage
        .reserve_job_id_range(
            NonZeroU64::new(2).expect("2 is not zero"),
            TEST_LOCK_WAIT_TIMEOUT,
        )
        .await;
    assert!(
        matches!(
            &result,
            Err(DbError::CorruptedDbState(message))
                if message == &format!(
                    "the 2 job IDs from `{OVERFLOWING_COUNTER}` end beyond the largest job ID"
                )
        ),
        "a reservation beyond the largest job ID gave {result:?}"
    );
    assert_eq!(read_job_id_counter(&pool).await?, OVERFLOWING_COUNTER);
    let connection = wait_for_reservation_end(&proxy).await;
    assert_eq!(reservation_queries(&connection).len(), 2);
    assert!(
        connection.is_closed(),
        "a reservation that found a corrupted counter should close its connection although its \
         `COMMIT` succeeded"
    );

    let range = storage
        .reserve_job_id_range(NonZeroU64::MIN, TEST_LOCK_WAIT_TIMEOUT)
        .await?;
    assert_eq!(
        (range.first().get(), range.end().get()),
        (OVERFLOWING_COUNTER, u64::MAX)
    );
    assert_eq!(read_job_id_counter(&pool).await?, u64::MAX);
    pool.close().await;
    drop((storage, proxy));
    isolated_test_db.drop_database().await;

    let env = TestEnv::start_with_job_id_allocator(JobIdAllocatorConfig::new(
        RANGE_SIZE,
        1,
        TEST_LOCK_WAIT_TIMEOUT,
    )?)
    .await;
    let parent_id = env.start_root(&JobShape::ONE_TASK).await;
    set_job_id_counter(&env.pool, OVERFLOWING_COUNTER).await?;
    let task_instance_id = env.create_instance(parent_id, TaskId::Index(0)).await;
    let result = env
        .task_success(
            parent_id,
            0,
            task_instance_id,
            b"parent",
            vec![JobShape::ONE_TASK.child(); usize::try_from(RANGE_SIZE)?],
        )
        .await;
    assert!(
        result.is_err(),
        "a round whose ID allocation needs a range beyond the largest job ID gave {result:?}"
    );
    assert!(
        env.is_fatal(),
        "a reservation beyond the largest job ID should shut the service down"
    );
    assert_eq!(read_job_id_counter(&env.pool).await?, OVERFLOWING_COUNTER);
    assert_eq!(env.row_state(parent_id).await, JobState::Running);
    assert_eq!(env.children_of(parent_id).await, Vec::<JobId>::new());
    env.finish().await;
    Ok(())
}

/// Waits until the latest reservation through `proxy` has ended on its connection: until the pool
/// has taken the connection back or the connection is closed.
///
/// # Returns
///
/// The record of the reservation's connection.
///
/// # Panics
///
/// Panics if no reservation reached the proxy, or if the reservation doesn't end within
/// [`HOOK_TIMEOUT`].
async fn wait_for_reservation_end(proxy: &DbProxy) -> ConnectionRecord {
    tokio::time::timeout(HOOK_TIMEOUT, async {
        loop {
            let connection = latest_reservation_connection(proxy);
            let advance = connection
                .commands
                .iter()
                .rposition(|command| {
                    command
                        .query
                        .as_deref()
                        .is_some_and(|query| query.starts_with(COUNTER_ADVANCE_PREFIX))
                })
                .expect("the reservation's connection should hold its counter advance");
            let is_released = connection.commands[advance..]
                .iter()
                .any(|command| command.kind == CommandKind::Ping);
            if is_released || connection.is_closed() {
                return connection;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the reservation should end on its connection within the timeout")
}

/// # Returns
///
/// The record of the connection on which the latest reservation through `proxy` advanced the job ID
/// counter.
///
/// # Panics
///
/// Panics if no reservation reached the proxy.
fn latest_reservation_connection(proxy: &DbProxy) -> ConnectionRecord {
    proxy
        .connections()
        .into_iter()
        .filter_map(|connection| {
            let sequence = connection
                .commands
                .iter()
                .filter(|command| {
                    command
                        .query
                        .as_deref()
                        .is_some_and(|query| query.starts_with(COUNTER_ADVANCE_PREFIX))
                })
                .map(|command| command.sequence)
                .max()?;
            Some((sequence, connection))
        })
        .max_by_key(|(sequence, _)| *sequence)
        .map(|(_, connection)| connection)
        .expect("a reservation should have reached the proxy")
}

/// # Returns
///
/// The commands of the latest reservation on `connection`, from its open to its counter advance, as
/// their SQL texts, or `"<kind>"` for a command that isn't a text query. A prepared statement shows
/// as its preparation and its execution.
///
/// # Panics
///
/// Panics if `connection` holds no reservation.
fn reservation_queries(connection: &ConnectionRecord) -> Vec<String> {
    let advance = connection
        .commands
        .iter()
        .rposition(|command| {
            command
                .query
                .as_deref()
                .is_some_and(|query| query.starts_with(COUNTER_ADVANCE_PREFIX))
        })
        .expect("the connection should hold a counter advance");
    let open = connection.commands[..advance]
        .iter()
        .rposition(|command| {
            command
                .query
                .as_deref()
                .is_some_and(|query| query.starts_with(ROUND_OPEN_PREFIX))
        })
        .expect("the connection should hold the reservation's open");
    connection.commands[open..=advance]
        .iter()
        .filter(|command| command.is_round_trip())
        .map(|command| {
            command
                .query
                .clone()
                .unwrap_or_else(|| format!("<{:?}>", command.kind))
        })
        .collect()
}

/// Sets the job ID counter to `next_id`.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::Query::execute`]'s errors.
async fn set_job_id_counter(pool: &MySqlPool, next_id: u64) -> anyhow::Result<()> {
    sqlx::query("UPDATE `job_id_allocator` SET `next_id` = ? WHERE `id` = 0;")
        .bind(next_id)
        .execute(pool)
        .await?;
    Ok(())
}

/// # Returns
///
/// The job ID counter on success.
///
/// # Errors
///
/// ## Forwarded from calls
///
/// * [`sqlx::query::QueryScalar::fetch_one`]'s errors.
async fn read_job_id_counter(pool: &MySqlPool) -> anyhow::Result<u64> {
    Ok(
        sqlx::query_scalar("SELECT `next_id` FROM `job_id_allocator` WHERE `id` = 0;")
            .fetch_one(pool)
            .await?,
    )
}
