//! How many database round trips a child-set round, a tree end and a job submission take before
//! they publish and in all, in each payload transport, also when a round's job ID allocation waits
//! for a reservation, and how long a child-set round takes to publish and to reply, on `MariaDB`,
//! counted and delayed by a proxy between the runtime and the database.

use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::id::TaskId;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use spider_storage::PayloadTransport;
use spider_storage::db::DbError;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::db::ResourceGroupManagement;
use spider_storage::job_submission::CompressedJobSubmission;
use spider_storage::state::JobCreationConfig;
use spider_storage::state::JobIdAllocatorConfig;
use spider_storage::state::StorageServerError;
use spider_storage::state::SubmittedJob;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use tokio::time::Instant;

use crate::db_proxy::Command;
use crate::db_proxy::CommandKind;
use crate::db_proxy::DbProxy;
use crate::mariadb_infra::test_fence_id;
use crate::runtime_infra::HOOK_TIMEOUT;
use crate::runtime_infra::JobShape;
use crate::runtime_infra::Lane;
use crate::runtime_infra::ROUND_OPEN_PREFIX;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::TestRuntimeConfig;
use crate::runtime_infra::join;
use crate::runtime_infra::reached;
use crate::runtime_infra::value;
use crate::task_graph_builder::build_flat_task_graph;
use crate::task_graph_builder::compress_job_inputs;
use crate::task_graph_builder::compress_task_graph;
use crate::task_graph_builder::incompressible;

/// The interval of the task instance pool's GC: long enough that, after the first GC at the
/// runtime's start, none runs during a test.
const QUIET_GC_INTERVAL_SEC: u64 = 3600;

/// The most child job rows that one child job insertion carries.
const MAX_CHILDREN_PER_INSERTION: usize = 500;

/// The number of connections that a test opens in its runtime's pool before it measures a round, so
/// that the round and any background user of the pool each find an idle connection.
const NUM_WARM_CONNECTIONS: usize = 4;

/// The delay that the proxy adds to each packet of either direction in a latency measurement, long
/// enough that a round's in-process work before its publication, about 4 ms with 607 children,
/// stays far below one round trip under a parallel test run.
const ONE_WAY_DELAY: Duration = Duration::from_millis(250);

/// The delay that the proxy adds to each response while a test counts a submission's round trips,
/// far longer than a submission's in-process work before its publication.
const COUNTED_RESPONSE_DELAY: Duration = Duration::from_millis(50);

/// The shortest round trip in a latency measurement.
const ROUND_TRIP: Duration = ONE_WAY_DELAY.saturating_mul(2);

/// The most bytes of SQL text of one text batch of the runtime's storage, whose database's
/// `max_allowed_packet` doesn't lower it.
const BATCH_BUDGET: usize = 64 * 1024;

/// The start of the SQL text of a child job insertion, up to its first row.
const CHILD_INSERTION_PREFIX: &str =
    "INSERT INTO `jobs` (`id`, `resource_group_id`, `parent_id`, `root_id`, `depth`, `state`, \
     `compressed_serialized_task_graph`, `compressed_serialized_job_inputs`) VALUES ";

/// What a `COMMIT` that rides on a text batch adds to the batch's SQL text.
const RIDING_COMMIT: &str = "; COMMIT";

/// The start of the SQL text of a submitted root job's insertion.
const ROOT_JOB_INSERTION_PREFIX: &str = "INSERT INTO `jobs` (`id`, `resource_group_id`, `state`, ";

/// The payload transports that a test runs in, each in a runtime of its own.
const PAYLOAD_TRANSPORTS: [PayloadTransport; 2] =
    [PayloadTransport::Binary, PayloadTransport::Text];

/// The bytes of incompressible input of a submitted one-task job whose creation fits one text
/// batch.
const WITHIN_BUDGET_INPUT_SIZE: u64 = 5_000;

/// The bytes of incompressible input of a submitted one-task job whose insertion's text exceeds one
/// text batch, but not the close budget of its creation in text transport.
const OVER_BATCH_BUDGET_INPUT_SIZE: u64 = 40_000;

/// The bytes of incompressible input of a submitted one-task job whose insertion's text exceeds the
/// close budget of its creation in text transport: the statement payload limit, 4 MiB under the
/// test database's `max_allowed_packet` of 16 MiB.
const OVER_CLOSE_BUDGET_INPUT_SIZE: u64 = 2_200_000;

/// The start of the SQL text of a job state update.
const UPDATE_PREFIX: &str = "UPDATE `jobs` FORCE INDEX (PRIMARY) SET `state` = ";

/// The start of the batch of a job ID reservation that reads and advances the job ID counter.
const COUNTER_ADVANCE_PREFIX: &str = "SELECT `next_id` FROM `job_id_allocator`";

/// The round trips of one submission and its result.
struct SubmissionRoundTrips {
    /// The round trips answered before the submission published its job, or `None` if it published
    /// nothing before its reply.
    before_publication: Option<usize>,

    /// Every round trip that the submission took.
    total: usize,

    result: Result<SubmittedJob, StorageServerError>,
}

impl SubmissionRoundTrips {
    /// Checks the round trips of a successful submission, described by `what`.
    ///
    /// # Returns
    ///
    /// The submitted job on success.
    ///
    /// # Errors
    ///
    /// ## Forwarded from values
    ///
    /// * The submission's error.
    ///
    /// # Panics
    ///
    /// Panics if the round trips aren't `expected_before_publication` and `expected_total`.
    fn expect_round_trips(
        self,
        expected_before_publication: Option<usize>,
        expected_total: usize,
        what: &str,
    ) -> anyhow::Result<SubmittedJob> {
        // yscope-linter: allow(errors-doc-opaque): the submission's error, which `# Errors` lists
        let submitted = self
            .result
            .with_context(|| format!("{what}: the submission should succeed"))?;
        assert_eq!(
            (self.before_publication, self.total),
            (expected_before_publication, expected_total),
            "{what}: the round trips before the publication and in all"
        );
        Ok(submitted)
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_set_round_publishes_before_any_round_trip_is_answered() -> anyhow::Result<()> {
    for (payload_transport, num_children) in PAYLOAD_TRANSPORTS
        .into_iter()
        .flat_map(|transport| [(transport, 1), (transport, 607)])
    {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let receive_pause = env.pause(HookPoint::CommitterBeforeReceive, HookFilter::job(root_id));
        warm_up_pool(&env, proxy).await;
        let publication_pause = env.pause(
            HookPoint::CommitterRoundAfterEarlyPublication,
            HookFilter::job(root_id),
        );
        let write_hook = env.observe(
            HookPoint::CommitterRoundBeforeDbWrite,
            HookFilter::job(root_id),
        );

        let registration = tokio::spawn(env.task_success(
            root_id,
            0,
            task_instance_id,
            &value(0x10, 0),
            vec![JobShape::ONE_TASK.child(); num_children],
        ));
        reached(&receive_pause, 1).await;
        wait_until_quiet(proxy).await;
        let start = proxy.next_command_sequence();
        proxy.hold_responses();
        receive_pause.release();
        reached(&publication_pause, 1).await;
        let child_ids: Vec<JobId> = env
            .cached_children(root_id)
            .await
            .into_iter()
            .map(|(child_id, _)| child_id)
            .collect();
        assert_eq!(child_ids.len(), num_children);
        env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks_of(&child_ids))
            .await;
        wait_until_sent(proxy, start).await;
        let open = proxy.commands_since_query(ROUND_OPEN_PREFIX);
        assert!(
            matches!(open.as_slice(), [command] if !command.is_answered()),
            "{payload_transport}, with {num_children} children, the round should publish with its \
             open sent and unanswered, and nothing else sent, got {open:?}"
        );
        assert_eq!(
            open.first().and_then(|command| command.query.as_deref()),
            Some(
                format!(
                    "{ROUND_OPEN_PREFIX} WHERE `id` = {} LOCK IN SHARE MODE",
                    test_fence_id(&env.config.db)
                )
                .as_str()
            ),
            "the round's open should carry its `BEGIN` and its fence read only"
        );
        assert_eq!(
            write_hook.hits(),
            0,
            "the round should not get to its write before its open is answered"
        );

        proxy.release_responses();
        wait_until_answered(proxy, start).await;
        assert_eq!(
            proxy.commands_since_query(ROUND_OPEN_PREFIX).len(),
            1,
            "the round should send nothing after its open while its publication is paused"
        );
        assert_eq!(write_hook.hits(), 0);
        publication_pause.release();

        assert_eq!(join(registration).await?, JobState::BlockingOnChildren);
        assert_eq!(env.children_of(root_id).await, child_ids);
        assert_eq!(write_hook.hits(), 1);
        assert_child_set_round_trips(
            &env,
            root_id,
            &proxy.commands_since_query(ROUND_OPEN_PREFIX),
            payload_transport,
            &format!("{payload_transport}, with {num_children} children"),
        )
        .await;
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_set_round_publishes_without_waiting_for_a_round_trip_and_replies_after_its_own()
-> anyhow::Result<()> {
    for (payload_transport, num_children) in PAYLOAD_TRANSPORTS
        .into_iter()
        .flat_map(|transport| [(transport, 1), (transport, 607)])
    {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let publication_hook = env.observe(
            HookPoint::CommitterRoundAfterEarlyPublication,
            HookFilter::job(root_id),
        );
        warm_up_pool(&env, proxy).await;
        wait_until_quiet(proxy).await;
        let report = env.task_success(
            root_id,
            0,
            task_instance_id,
            &value(0x10, 0),
            vec![JobShape::ONE_TASK.child(); num_children],
        );
        proxy.set_delays(ONE_WAY_DELAY, ONE_WAY_DELAY);

        let reported_at = Instant::now();
        let registration = tokio::spawn(report);
        reached(&publication_hook, 1).await;
        let publication_latency = reported_at.elapsed();
        assert_eq!(join(registration).await?, JobState::BlockingOnChildren);
        let reply_latency = reported_at.elapsed();
        proxy.set_delays(Duration::ZERO, Duration::ZERO);

        let what = format!("{payload_transport}, with {num_children} children");
        assert!(
            publication_latency < ROUND_TRIP,
            "{what}, the round should publish within a round trip of the report, took \
             {publication_latency:?}"
        );
        let round_commands = proxy.commands_since_query(ROUND_OPEN_PREFIX);
        assert_child_set_round_trips(&env, root_id, &round_commands, payload_transport, &what)
            .await;
        let round_trip_time = round_trips_until_commit(&round_commands)
            .map(|command| {
                command
                    .answered_at
                    .map(|answered_at| answered_at.duration_since(command.sent_at))
                    .context("each of the round's round trips should be answered")
            })
            .sum::<anyhow::Result<Duration>>()?;
        assert!(
            round_trip_time <= reply_latency && reply_latency < round_trip_time + ROUND_TRIP,
            "{what}, the round should reply after its round trips, which took {round_trip_time:?} \
             with its statements' preparations, and within one more round trip, took \
             {reply_latency:?}"
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_set_round_that_needs_a_reservation_publishes_after_its_two_round_trips()
-> anyhow::Result<()> {
    const RANGE_SIZE: u64 = 1024;
    const NUM_CHILDREN: usize = 2;

    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = TestEnv::start_with_config(TestRuntimeConfig {
            job_id_allocator: JobIdAllocatorConfig::new(RANGE_SIZE, 1, HOOK_TIMEOUT)?,
            ..quiet_config(true, payload_transport)
        })
        .await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let filler_id = env.start_root(&JobShape::ONE_TASK).await;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let num_filler_children = usize::try_from(RANGE_SIZE)? - 3;
        let filler_children = env
            .register_children(
                filler_id,
                b"filler",
                &vec![JobShape::ONE_TASK; num_filler_children],
            )
            .await;
        assert_eq!(filler_children.len(), num_filler_children);
        let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let receive_pause = env.pause(HookPoint::CommitterBeforeReceive, HookFilter::job(root_id));
        warm_up_pool(&env, proxy).await;
        let publication_pause = env.pause(
            HookPoint::CommitterRoundAfterEarlyPublication,
            HookFilter::job(root_id),
        );

        let registration = tokio::spawn(env.task_success(
            root_id,
            0,
            task_instance_id,
            &value(0x10, 0),
            vec![JobShape::ONE_TASK.child(); NUM_CHILDREN],
        ));
        reached(&receive_pause, 1).await;
        wait_until_quiet(proxy).await;
        let start = proxy.next_command_sequence();
        proxy.hold_responses();
        receive_pause.release();
        wait_for_round_trip_since(proxy, start).await;
        tokio::time::sleep(COUNTED_RESPONSE_DELAY).await;
        assert_eq!(
            callers_round_trips(proxy, start, false),
            [fence_only_open(&env)],
            "while its reservation's open is unanswered, the round should send nothing else"
        );
        assert_eq!(
            publication_pause.hits(),
            0,
            "the round should not publish before its reservation"
        );

        proxy.set_delays(Duration::ZERO, COUNTED_RESPONSE_DELAY);
        proxy.release_responses();
        reached(&publication_pause, 1).await;
        let answered_before_publication = callers_round_trips(proxy, start, true);
        publication_pause.release();
        assert_eq!(join(registration).await?, JobState::BlockingOnChildren);
        proxy.set_delays(Duration::ZERO, Duration::ZERO);
        wait_until_quiet(proxy).await;

        assert!(
            matches!(
                answered_before_publication.as_slice(),
                [open, advance] if *open == fence_only_open(&env)
                    && advance.starts_with(COUNTER_ADVANCE_PREFIX)
            ),
            "the round should publish after its reservation's two round trips, its open and its \
             counter advance, got {answered_before_publication:?}"
        );
        let all_round_trips = callers_round_trips(proxy, start, false);
        assert_eq!(
            all_round_trips.len(),
            2 + expected_round_trips(
                &child_insertion_lengths(&env, root_id).await,
                payload_transport
            ),
            "the round should take its reservation's two round trips and its own, got \
             {all_round_trips:?}"
        );
        let child_ids = env.children_of(root_id).await;
        assert_eq!(child_ids.len(), NUM_CHILDREN);
        assert!(
            child_ids.iter().all(|child_id| filler_children
                .iter()
                .chain([&filler_id, &root_id])
                .all(|job_id| child_id.get() > job_id.get())),
            "the round's children {child_ids:?} should come after every earlier job"
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_set_round_without_early_publication_takes_the_same_round_trips()
-> anyhow::Result<()> {
    for (payload_transport, num_children) in PAYLOAD_TRANSPORTS
        .into_iter()
        .flat_map(|transport| [(transport, 1), (transport, 607)])
    {
        let env = start(false, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let publication_hook = env.observe(
            HookPoint::CommitterRoundAfterEarlyPublication,
            HookFilter::job(root_id),
        );

        let child_ids = env
            .register_children(
                root_id,
                &value(0x10, 0),
                &vec![JobShape::ONE_TASK; num_children],
            )
            .await;
        assert_eq!(child_ids.len(), num_children);
        assert_eq!(publication_hook.hits(), 0);
        assert_child_set_round_trips(
            &env,
            root_id,
            &proxy.commands_since_query(ROUND_OPEN_PREFIX),
            payload_transport,
            &format!("{payload_transport}, with {num_children} children"),
        )
        .await;
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_tree_end_batches_its_childs_outputs_with_its_roots_update_only_in_text_transport()
-> anyhow::Result<()> {
    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let child_ids = env
            .register_children(root_id, &value(0x10, 0), &[JobShape::ONE_TASK])
            .await;
        let [child_id] = child_ids.as_slice() else {
            anyhow::bail!("the root should have one child, got {child_ids:?}");
        };
        warm_up_pool(&env, proxy).await;
        wait_until_quiet(proxy).await;
        let start = proxy.next_command_sequence();

        assert_eq!(
            env.run_task(*child_id, 0, &value(0x20, 0)).await,
            JobState::Succeeded
        );
        env.assert_job_state(root_id, JobState::Succeeded).await;

        let commands = proxy.commands_since_query(ROUND_OPEN_PREFIX);
        assert!(
            commands.first().is_some_and(|open| open.sequence >= start),
            "{payload_transport}: the tree end should open a transaction"
        );
        let round_trips: Vec<String> = round_trips_until_commit(&commands)
            .filter(|command| command.kind != CommandKind::StmtPrepare)
            .map(describe_command)
            .collect();
        let num_prepared = commands
            .iter()
            .filter(|command| command.kind == CommandKind::StmtPrepare)
            .count();
        match payload_transport {
            PayloadTransport::Binary => {
                assert!(
                    matches!(
                        round_trips.as_slice(),
                        [open, execute, write, commit] if open.starts_with(ROUND_OPEN_PREFIX)
                            && execute == "<StmtExecute>"
                            && write.starts_with(UPDATE_PREFIX)
                            && write.matches(UPDATE_PREFIX).count() == 1
                            && !write.contains("`serialized_job_outputs`")
                            && commit == "COMMIT"
                    ),
                    "the tree end should take its open, the child's prepared update with outputs, \
                     a text batch of the root's update, and its `COMMIT`, got {round_trips:?}"
                );
                assert!(
                    num_prepared <= 1,
                    "the tree end should prepare at most the child's update"
                );
            }
            PayloadTransport::Text => {
                assert!(
                    matches!(
                        round_trips.as_slice(),
                        [open, write, commit] if open.starts_with(ROUND_OPEN_PREFIX)
                            && write.starts_with(UPDATE_PREFIX)
                            && write.matches(UPDATE_PREFIX).count() == 2
                            && write.contains(", `serialized_job_outputs` = CASE `id` WHEN ")
                            && commit == "COMMIT"
                    ),
                    "the tree end should take its open, one text batch of the child's update with \
                     outputs and the root's update, and its `COMMIT`, got {round_trips:?}"
                );
                assert_eq!(num_prepared, 0, "the tree end should prepare nothing");
            }
        }
        assert!(env.has_outputs(*child_id).await);
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_first_attempt_publishes_its_job_before_any_round_trip_is_answered() -> anyhow::Result<()>
{
    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        warm_up_pool(&env, proxy).await;
        let publication_pause = env.pause(
            HookPoint::CommitterCreateRootAfterEarlyPublication,
            HookFilter::default(),
        );
        let before_insert = env.observe(
            HookPoint::CommitterCreateRootBeforeInsert,
            HookFilter::default(),
        );
        let after_insert = env.observe(
            HookPoint::CommitterCreateRootAfterInsert,
            HookFilter::default(),
        );
        wait_until_quiet(proxy).await;
        let start = proxy.next_command_sequence();
        proxy.hold_responses();
        let num_answered_round_trips = proxy.num_answered_round_trips();

        let submission = tokio::spawn(env.submit_attempt(
            env.resource_group_id,
            SubmissionToken::generate(),
            true,
        ));
        reached(&publication_pause, 1).await;
        let job_id = publication_pause
            .last_context()
            .and_then(|context| context.job_ids.first().copied())
            .context("the publication should be about the submitted job")?;
        env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(job_id))
            .await;
        assert_eq!(
            proxy.num_answered_round_trips(),
            num_answered_round_trips,
            "the first attempt should publish its job before any round trip is answered"
        );
        tokio::time::timeout(HOOK_TIMEOUT, async {
            while creation_commands(proxy, start).is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .context("the first attempt's insert should reach the proxy")?;
        let sent = creation_commands(proxy, start);
        assert!(
            matches!(
                sent.as_slice(),
                [command] if !command.is_answered()
                    && matches!(command.kind, CommandKind::StmtPrepare | CommandKind::StmtExecute)
            ),
            "the first attempt should publish with its insert, or the insert's prepare, sent and \
             unanswered, and nothing else sent, got {sent:?}"
        );

        proxy.release_responses();
        tokio::time::timeout(HOOK_TIMEOUT, async {
            while !creation_commands(proxy, start)
                .iter()
                .any(|command| command.kind == CommandKind::StmtExecute && command.is_answered())
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .context("the first attempt's insert should be answered while its publication is paused")?;
        assert_eq!(before_insert.hits(), 0);
        assert_eq!(after_insert.hits(), 0);
        publication_pause.release();

        let created = join(submission).await?;
        assert_eq!(created.job_id, job_id);
        assert_eq!(before_insert.hits(), 0);
        assert_eq!(after_insert.hits(), 1);
        assert_eq!(
            callers_round_trips(proxy, start, false),
            ["<StmtExecute>"],
            "{payload_transport}: a first attempt's creation should be its one prepared insert"
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn each_kind_of_submission_takes_its_round_trips_before_its_publication_and_in_all()
-> anyhow::Result<()> {
    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        warm_up_pool(&env, proxy).await;
        let resource_group_id = env.resource_group_id;
        let token = SubmissionToken::generate();
        let num_close_round_trips = creation_close_round_trips(payload_transport);
        let what = |what: &str| format!("{payload_transport}: {what}");

        let created = measure_submission(&env, resource_group_id, token, true)
            .await
            .expect_round_trips(
                Some(0),
                1,
                &what("a first attempt in a known resource group"),
            )?;
        measure_submission(&env, resource_group_id, token, false)
            .await
            .expect_round_trips(None, 1, &what("a repeat of a token whose job is cached"))?;
        measure_submission(&env, resource_group_id, SubmissionToken::generate(), false)
            .await
            .expect_round_trips(
                Some(1),
                1 + num_close_round_trips,
                &what("a repeat of a new token"),
            )?;
        let repeat = proxy.commands_since_query(ROUND_OPEN_PREFIX);
        assert_creation_close(&repeat, payload_transport, &what("a repeat of a new token"));
        let repeat_open = repeat
            .first()
            .and_then(|command| command.query.clone())
            .context("the repeat should have opened its creation")?;
        assert!(
            repeat_open.starts_with(&format!(
                "{}; SELECT `id`, `resource_group_id` FROM `jobs` WHERE `submission_token` = X'",
                fence_only_open(&env)
            )) && repeat_open.ends_with("' ORDER BY `id` LIMIT 2"),
            "a repeat's open should look its token up in the jobs, got {repeat_open}"
        );

        let other = MariaDbStorageConnector::connect(&env.isolated_test_db.config()).await?;
        let other_resource_group_id = other
            .add(ExternalResourceGroupCredentials::new(
                format!("round-trip-test-{}", rand::random::<u64>()),
                b"test-password".to_vec(),
            ))
            .await?;
        for (expected_before_publication, description) in [
            (
                1,
                "a first attempt in a resource group that another connector created",
            ),
            (0, "a first attempt in a resource group found before"),
        ] {
            measure_submission(
                &env,
                other_resource_group_id,
                SubmissionToken::generate(),
                true,
            )
            .await
            .expect_round_trips(
                Some(expected_before_publication),
                expected_before_publication + 1,
                &what(description),
            )?;
        }
        assert_submissions_in_an_absent_resource_group_fail_after_one_round_trip(
            &env,
            payload_transport,
        )
        .await;

        env.drain_lane(Lane::Task, &JobShape::ONE_TASK.ready_tasks(created.job_id))
            .await;
        assert_eq!(
            env.run_task(created.job_id, 0, &value(0x10, 0)).await,
            JobState::Succeeded
        );
        let env = env.restart().await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        warm_up_pool(&env, proxy).await;
        measure_submission(&env, resource_group_id, token, false)
            .await
            .expect_round_trips(
                None,
                2,
                &what("a repeat of a token whose job is no longer cached"),
            )?;
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_submission_without_early_publication_takes_the_same_round_trips_in_all()
-> anyhow::Result<()> {
    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = start(false, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        warm_up_pool(&env, proxy).await;

        for first_attempt in [true, false] {
            measure_submission(
                &env,
                env.resource_group_id,
                SubmissionToken::generate(),
                first_attempt,
            )
            .await
            .expect_round_trips(
                None,
                1 + creation_close_round_trips(payload_transport),
                &format!("{payload_transport}: first attempt {first_attempt}"),
            )?;
        }
        env.finish().await;
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_first_attempt_is_one_prepared_insert_at_every_size_and_a_repeat_closes_by_its_budget()
-> anyhow::Result<()> {
    for payload_transport in PAYLOAD_TRANSPORTS {
        let env = start(true, payload_transport).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        warm_up_pool(&env, proxy).await;

        for input_size in [
            WITHIN_BUDGET_INPUT_SIZE,
            OVER_BATCH_BUDGET_INPUT_SIZE,
            OVER_CLOSE_BUDGET_INPUT_SIZE,
        ] {
            for first_attempt in [true, false] {
                let what = format!(
                    "{payload_transport}: a submission with {input_size} bytes of incompressible \
                     input, first attempt {first_attempt}"
                );
                let start = proxy.next_command_sequence();
                let is_batched = payload_transport == PayloadTransport::Text
                    && input_size != OVER_CLOSE_BUDGET_INPUT_SIZE;
                let (expected_before_publication, expected_total) =
                    match (first_attempt, is_batched) {
                        (true, _) => (0, 1),
                        (false, true) => (1, 2),
                        (false, false) => (1, 3),
                    };
                measure_submission_of(
                    &env,
                    env.submit_compressed_attempt(
                        env.resource_group_id,
                        one_task_job_with_input(&incompressible(input_size)),
                        SubmissionToken::generate(),
                        first_attempt,
                    ),
                )
                .await
                .expect_round_trips(
                    Some(expected_before_publication),
                    expected_total,
                    &what,
                )?;
                let commands = creation_commands(proxy, start);
                assert!(
                    commands
                        .iter()
                        .filter(|command| command.kind == CommandKind::StmtPrepare)
                        .count()
                        <= 1,
                    "{what} should prepare at most its job's insert"
                );
                if first_attempt {
                    assert_eq!(
                        callers_round_trips(proxy, start, false),
                        ["<StmtExecute>"],
                        "{what}"
                    );
                } else if is_batched {
                    assert_close_batch(&proxy.commands_since_query(ROUND_OPEN_PREFIX), &what);
                } else {
                    assert_prepared_creation_close(
                        &proxy.commands_since_query(ROUND_OPEN_PREFIX),
                        &what,
                    );
                }
            }
        }
        env.finish().await;
    }
    Ok(())
}

/// Asserts that submissions to `env` in an absent resource group, first attempts and repeats, fail
/// with [`DbError::ResourceGroupNotFound`] after one round trip, and publish nothing.
///
/// # Panics
///
/// Panics if the assertion fails.
async fn assert_submissions_in_an_absent_resource_group_fail_after_one_round_trip(
    env: &TestEnv,
    payload_transport: PayloadTransport,
) {
    for first_attempt in [true, false, true] {
        let absent = measure_submission(
            env,
            ResourceGroupId::from(u64::MAX),
            SubmissionToken::generate(),
            first_attempt,
        )
        .await;
        assert_eq!(
            (absent.before_publication, absent.total),
            (None, 1),
            "{payload_transport}: a submission in an absent resource group, first attempt \
             {first_attempt}"
        );
        assert!(
            matches!(
                absent.result,
                Err(StorageServerError::Db(DbError::ResourceGroupNotFound(_)))
            ),
            "a submission in an absent resource group gave {:?}",
            absent.result
        );
    }
}

/// Submits a job of [`JobShape::ONE_TASK`] to `env` in `resource_group_id` with `token`, as a first
/// attempt if `first_attempt`, and counts the submission's round trips on a quiet proxy. The proxy
/// delays every response by [`COUNTED_RESPONSE_DELAY`], so that a round trip that the submission
/// sends while it publishes its job is answered only after the publication.
///
/// # Returns
///
/// The submission's round trips and its result.
///
/// # Panics
///
/// Panics if `env` has no proxy, or if the submission panics or isn't answered in time.
async fn measure_submission(
    env: &TestEnv,
    resource_group_id: ResourceGroupId,
    token: SubmissionToken,
    first_attempt: bool,
) -> SubmissionRoundTrips {
    measure_submission_of(
        env,
        env.submit_attempt(resource_group_id, token, first_attempt),
    )
    .await
}

/// Runs `submission`, a submission to `env`, and counts its round trips on a quiet proxy. The proxy
/// delays every response by [`COUNTED_RESPONSE_DELAY`], so that a round trip that the submission
/// sends while it publishes its job is answered only after the publication.
///
/// # Returns
///
/// The submission's round trips and its result.
///
/// # Panics
///
/// Panics if `env` has no proxy, or if the submission panics or isn't answered in time.
async fn measure_submission_of(
    env: &TestEnv,
    submission: impl Future<Output = Result<SubmittedJob, StorageServerError>> + Send + 'static,
) -> SubmissionRoundTrips {
    let proxy = env.db_proxy.as_ref().expect("the env should have a proxy");
    wait_until_quiet(proxy).await;
    let start = proxy.next_command_sequence();
    let publication_pause = env.pause(
        HookPoint::CommitterCreateRootAfterEarlyPublication,
        HookFilter::default(),
    );
    proxy.set_delays(Duration::ZERO, COUNTED_RESPONSE_DELAY);

    let submission = tokio::spawn(submission);
    let before_publication = tokio::select! {
        biased;
        () = reached(&publication_pause, 1) => Some(num_callers_round_trips(proxy, start, true)),
        () = wait_until_finished(&submission) => None,
    };
    drop(publication_pause);
    let result = join(submission).await;
    proxy.set_delays(Duration::ZERO, Duration::ZERO);
    wait_until_quiet(proxy).await;
    SubmissionRoundTrips {
        before_publication,
        total: num_callers_round_trips(proxy, start, false),
        result,
    }
}

/// Waits until `handle`'s task has finished.
///
/// # Type Parameters
///
/// * `OutputType` - The output type of `handle`'s task.
async fn wait_until_finished<OutputType>(handle: &tokio::task::JoinHandle<OutputType>) {
    while !handle.is_finished() {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// # Returns
///
/// The round trips that a caller of the database took from the command of sequence `start` on, on
/// every connection of `proxy`, only the answered ones if `answered_only`: every round trip but the
/// preparation of a statement that its connection had not prepared yet, the setup of a new
/// connection and the rollback in the background of a transaction that found a submitted token.
fn num_callers_round_trips(proxy: &DbProxy, start: u64, answered_only: bool) -> usize {
    proxy
        .connections()
        .iter()
        .flat_map(|connection| &connection.commands)
        .filter(|command| is_callers_round_trip(command, start, answered_only))
        .count()
}

/// # Returns
///
/// Whether `command` is a round trip that [`num_callers_round_trips`] counts.
fn is_callers_round_trip(command: &Command, start: u64, answered_only: bool) -> bool {
    command.sequence >= start
        && command.is_round_trip()
        && command.kind != CommandKind::StmtPrepare
        && (!answered_only || command.is_answered())
        && !command.query.as_deref().is_some_and(|query| {
            query == "ROLLBACK" || query.starts_with("SET SESSION wait_timeout")
        })
}

/// # Returns
///
/// The round trips that [`num_callers_round_trips`] counts, as the SQL texts of their queries, or
/// `"<kind>"` for a command that isn't a text query, in the order the proxy read them.
fn callers_round_trips(proxy: &DbProxy, start: u64, answered_only: bool) -> Vec<String> {
    let mut commands: Vec<Command> = proxy
        .connections()
        .iter()
        .flat_map(|connection| connection.commands.clone())
        .filter(|command| is_callers_round_trip(command, start, answered_only))
        .collect();
    commands.sort_by_key(|command| command.sequence);
    commands.iter().map(describe_command).collect()
}

/// Asserts that `commands`, the commands of the creation transaction of `what` from its open on,
/// close the transaction as `payload_transport` closes a creation within the close budget: with
/// [`assert_close_batch`] in text transport, and with [`assert_prepared_creation_close`] in binary
/// transport.
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_creation_close(commands: &[Command], payload_transport: PayloadTransport, what: &str) {
    match payload_transport {
        PayloadTransport::Binary => assert_prepared_creation_close(commands, what),
        PayloadTransport::Text => assert_close_batch(commands, what),
    }
}

/// Asserts that `commands`, the commands of the creation transaction of `what` from its open on,
/// are its open, its job's prepared insert and its `COMMIT` alone, with at most the job's insert
/// prepared.
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_prepared_creation_close(commands: &[Command], what: &str) {
    let round_trips: Vec<String> = commands
        .iter()
        .filter(|command| command.is_round_trip() && command.kind != CommandKind::StmtPrepare)
        .map(describe_command)
        .collect();
    assert!(
        matches!(
            round_trips.as_slice(),
            [open, execute, commit] if open.starts_with(ROUND_OPEN_PREFIX)
                && execute == "<StmtExecute>"
                && commit == "COMMIT"
        ),
        "{what} should take its open, its job's prepared insert and its `COMMIT`, got \
         {round_trips:?}"
    );
    assert!(
        commands
            .iter()
            .filter(|command| command.kind == CommandKind::StmtPrepare)
            .count()
            <= 1,
        "{what} should prepare at most its job's insert"
    );
}

/// # Returns
///
/// The round trips after its open that a creation within the close budget takes on a warm
/// connection in `payload_transport`: its close batch in text transport, and its job's prepared
/// insert and its `COMMIT` in binary transport.
const fn creation_close_round_trips(payload_transport: PayloadTransport) -> usize {
    match payload_transport {
        PayloadTransport::Binary => 2,
        PayloadTransport::Text => 1,
    }
}

/// # Returns
///
/// The commands that [`num_callers_round_trips`] counts, and the statements' prepares, from the
/// command of sequence `start` on, on every connection of `proxy`, in the order the proxy read
/// them.
fn creation_commands(proxy: &DbProxy, start: u64) -> Vec<Command> {
    let mut commands: Vec<Command> = proxy
        .connections()
        .iter()
        .flat_map(|connection| connection.commands.clone())
        .filter(|command| {
            is_callers_round_trip(command, start, false)
                || (command.sequence >= start && command.kind == CommandKind::StmtPrepare)
        })
        .collect();
    commands.sort_by_key(|command| command.sequence);
    commands
}

/// # Returns
///
/// `command` as the SQL text of its query, or `"<kind>"` if it isn't a text query.
fn describe_command(command: &Command) -> String {
    command
        .query
        .clone()
        .unwrap_or_else(|| format!("<{:?}>", command.kind))
}

/// Asserts that `commands`, the commands of the creation transaction of `what` from its open on,
/// are its open and one text batch of its job's insert and its `COMMIT`, without a prepared
/// statement.
///
/// # Panics
///
/// Panics if the assertion fails.
fn assert_close_batch(commands: &[Command], what: &str) {
    let queries: Vec<&str> = commands
        .iter()
        .filter(|command| command.is_round_trip())
        .map(|command| command.query.as_deref().unwrap_or("<not a text query>"))
        .collect();
    assert!(
        matches!(
            queries.as_slice(),
            [open, close] if open.starts_with(ROUND_OPEN_PREFIX)
                && close.starts_with(ROOT_JOB_INSERTION_PREFIX)
                && close.matches("; ").count() == 1
                && close.ends_with(RIDING_COMMIT)
        ),
        "{what} should take its open and one text batch of its insert and its `COMMIT`, got \
         {queries:?}"
    );
    assert!(
        commands.iter().all(|command| !matches!(
            command.kind,
            CommandKind::StmtPrepare | CommandKind::StmtExecute
        )),
        "{what} should prepare nothing"
    );
}

/// # Returns
///
/// The query that opens a creation transaction of `env` without a token lookup: its `BEGIN` and its
/// fence read.
fn fence_only_open(env: &TestEnv) -> String {
    format!(
        "{ROUND_OPEN_PREFIX} WHERE `id` = {} LOCK IN SHARE MODE",
        test_fence_id(&env.config.db)
    )
}

/// Starts a [`TestEnv`] with [`quiet_config`].
///
/// # Returns
///
/// The started environment.
async fn start(early_publication: bool, payload_transport: PayloadTransport) -> TestEnv {
    TestEnv::start_with_config(quiet_config(early_publication, payload_transport)).await
}

/// # Returns
///
/// The configuration of a [`TestEnv`] whose runtime reaches the database through a proxy, sends
/// payloads by `payload_transport` and publishes new jobs early if `early_publication`. The
/// runtime's pool doesn't check released connections for leaked transactions, and its task instance
/// pool runs no GC after the first one at its start.
fn quiet_config(early_publication: bool, payload_transport: PayloadTransport) -> TestRuntimeConfig {
    TestRuntimeConfig {
        task_instance_pool: TaskInstancePoolConfig {
            gc_interval_sec: QUIET_GC_INTERVAL_SEC,
            ..TaskInstancePoolConfig::default()
        },
        job_creation: JobCreationConfig { early_publication },
        payload_transport: Some(payload_transport),
        disables_leaked_transaction_check: true,
        routes_db_through_proxy: true,
        ..TestRuntimeConfig::default()
    }
}

/// Opens at least [`NUM_WARM_CONNECTIONS`] connections in `env`'s pool, through `proxy`, by reading
/// from the database that many times at once.
///
/// # Panics
///
/// Panics if a read fails, or if the pool still has fewer connections.
async fn warm_up_pool(env: &TestEnv, proxy: &DbProxy) {
    let mut reads = tokio::task::JoinSet::new();
    for _ in 0..NUM_WARM_CONNECTIONS {
        let service = env.service.clone();
        reads.spawn(async move { service.get_schedulers().await });
    }
    while let Some(read) = reads.join_next().await {
        read.expect("a warm-up read should not panic")
            .expect("a warm-up read should succeed");
    }
    let num_open_connections = proxy
        .connections()
        .iter()
        .filter(|connection| !connection.is_closed())
        .count();
    assert!(
        num_open_connections >= NUM_WARM_CONNECTIONS,
        "the pool should hold at least {NUM_WARM_CONNECTIONS} connections, got \
         {num_open_connections}"
    );
}

/// Waits until no client waits for an answer on any connection of `proxy`, so that every connection
/// that the pool released is idle again.
///
/// # Panics
///
/// Panics if that doesn't happen within [`HOOK_TIMEOUT`].
async fn wait_until_quiet(proxy: &DbProxy) {
    tokio::time::timeout(HOOK_TIMEOUT, async {
        while proxy.has_unanswered_command() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "the proxy's connections should be quiet within the timeout: {:#?}",
            proxy.connections()
        )
    });
}

/// Checks the round trips of a child-set round of `parent_id` in `payload_transport`, described by
/// `what`, whose transaction sent `commands`, on a warm connection, as [`expected_round_trips`]
/// counts them from the lengths of its child job insertions:
///
/// * In binary transport: its open, its parent's update with outputs and each child job insertion
///   as prepared statements, and its `COMMIT` alone.
/// * In text transport: its open, one text batch of its parent's update, and its child job
///   insertions with its `COMMIT`. Every update and insertion is one text query of its own kind,
///   and a round whose insertions fit one text batch with the `COMMIT` sends no prepared statement.
///
/// # Panics
///
/// Panics if the checks fail.
async fn assert_child_set_round_trips(
    env: &TestEnv,
    parent_id: JobId,
    commands: &[Command],
    payload_transport: PayloadTransport,
    what: &str,
) {
    let insertion_lengths = child_insertion_lengths(env, parent_id).await;
    println!("{what}: the child job insertions take {insertion_lengths:?} bytes of SQL text");
    assert_eq!(
        num_warm_round_trips(commands),
        expected_round_trips(&insertion_lengths, payload_transport),
        "{what}"
    );
    if payload_transport == PayloadTransport::Binary {
        let round_trips: Vec<String> = round_trips_until_commit(commands)
            .filter(|command| command.kind != CommandKind::StmtPrepare)
            .map(describe_command)
            .collect();
        let (open, writes) = round_trips
            .split_first()
            .expect("the round should send its open");
        assert!(
            open.starts_with(ROUND_OPEN_PREFIX)
                && writes.split_last().is_some_and(|(commit, executions)| {
                    commit == "COMMIT"
                        && executions
                            .iter()
                            .all(|execution| execution == "<StmtExecute>")
                }),
            "{what}: the round should send its open, its prepared statements and its `COMMIT` \
             alone, got {round_trips:?}"
        );
        return;
    }
    let queries: Vec<&str> = round_trips_until_commit(commands)
        .filter_map(|command| command.query.as_deref())
        .collect();
    assert!(
        queries
            .get(1)
            .is_some_and(|query| query.starts_with(UPDATE_PREFIX)),
        "{what}: the parent's update should be the first write, got {queries:?}"
    );
    let is_mixed =
        |query: &&str| query.contains("UPDATE `jobs`") && query.contains("INSERT INTO `jobs`");
    assert!(
        !queries.iter().any(is_mixed),
        "{what}: no text query should hold both an update and an insertion"
    );
    let last_len = *insertion_lengths
        .last()
        .expect("the round should insert a child");
    if last_len + RIDING_COMMIT.len() > BATCH_BUDGET {
        return;
    }
    let last_query = queries.last().expect("the round should send a query");
    assert!(
        last_query.starts_with(CHILD_INSERTION_PREFIX) && last_query.ends_with(RIDING_COMMIT),
        "{what}: the `COMMIT` should ride on the last insertion"
    );
    assert_eq!(last_query.len(), last_len + RIDING_COMMIT.len(), "{what}");
    if insertion_lengths.len() == 1 {
        assert!(
            commands.iter().all(|command| !matches!(
                command.kind,
                CommandKind::StmtPrepare | CommandKind::StmtExecute
            )),
            "{what}: a round whose write fits its text batches should prepare nothing"
        );
    }
}

/// # Returns
///
/// The round trips that a child-set round whose child job insertions take `insertion_lengths` bytes
/// of SQL text takes on a warm connection in `payload_transport`: its open, its parent's update,
/// one per child job insertion but the last, and, in binary transport, the last insertion and the
/// `COMMIT` apart, or, in text transport, the last insertion with the `COMMIT` riding on it if both
/// fit one text batch, or else the two apart.
///
/// # Panics
///
/// Panics if `insertion_lengths` is empty, or, in text transport, an insertion but the last fits
/// one text batch.
fn expected_round_trips(insertion_lengths: &[usize], payload_transport: PayloadTransport) -> usize {
    if payload_transport == PayloadTransport::Binary {
        assert!(
            !insertion_lengths.is_empty(),
            "the round should insert a child"
        );
        return 1 + 1 + insertion_lengths.len() + 1;
    }
    let (last_len, other_lengths) = insertion_lengths
        .split_last()
        .expect("the round should insert a child");
    assert!(
        other_lengths.iter().all(|len| *len > BATCH_BUDGET),
        "every insertion but the last should exceed one text batch, got {insertion_lengths:?}"
    );
    let last_round_trips = if last_len + RIDING_COMMIT.len() <= BATCH_BUDGET {
        1
    } else {
        2
    };
    1 + 1 + other_lengths.len() + last_round_trips
}

/// # Returns
///
/// The bytes of SQL text of each child job insertion of `parent_id`'s child-set round, as a text
/// batch renders it, computed from the children's rows: the children by ascending ID, in chunks of
/// [`MAX_CHILDREN_PER_INSERTION`].
///
/// # Panics
///
/// Panics if the rows can't be read.
async fn child_insertion_lengths(env: &TestEnv, parent_id: JobId) -> Vec<usize> {
    let rows: Vec<(u64, u64, u64, u64, u16, u64, u64)> = sqlx::query_as(
        "SELECT `id`, `resource_group_id`, `parent_id`, `root_id`, `depth`, \
         CAST(LENGTH(`compressed_serialized_task_graph`) AS UNSIGNED), \
         CAST(LENGTH(`compressed_serialized_job_inputs`) AS UNSIGNED) FROM `jobs` WHERE \
         `parent_id` = ? ORDER BY `id`;",
    )
    .bind(parent_id)
    .fetch_all(&env.pool)
    .await
    .expect("the child rows should be read");
    let digits = |value: u64| value.to_string().len();
    let hex = |num_bytes: u64| 3 + 2 * usize::try_from(num_bytes).expect("a size should fit");
    rows.chunks(MAX_CHILDREN_PER_INSERTION)
        .map(|chunk| {
            let rows_len: usize = chunk
                .iter()
                .map(
                    |(id, resource_group_id, parent_id, root_id, depth, graph, inputs)| {
                        "(, , , , , 'Running', , )".len()
                            + digits(*id)
                            + digits(*resource_group_id)
                            + digits(*parent_id)
                            + digits(*root_id)
                            + digits(u64::from(*depth))
                            + hex(*graph)
                            + hex(*inputs)
                    },
                )
                .sum();
            CHILD_INSERTION_PREFIX.len() + rows_len + ", ".len() * (chunk.len() - 1)
        })
        .collect()
}

/// # Returns
///
/// The round trips of `commands` that a warm connection takes too: every round trip but the
/// preparation of a statement that the connection had not prepared yet.
///
/// # Panics
///
/// Panics if `commands` doesn't end the transaction with a `COMMIT`.
fn num_warm_round_trips(commands: &[Command]) -> usize {
    round_trips_until_commit(commands)
        .filter(|command| command.kind != CommandKind::StmtPrepare)
        .count()
}

/// # Returns
///
/// The round trips of `commands` up to the one that commits the transaction, alone or at the end of
/// a batch, which is the last of them.
///
/// # Panics
///
/// Panics if `commands` doesn't end the transaction with a `COMMIT`.
fn round_trips_until_commit(commands: &[Command]) -> impl Iterator<Item = &Command> {
    let commit = commands
        .iter()
        .position(|command| {
            command
                .query
                .as_deref()
                .is_some_and(|query| query == "COMMIT" || query.ends_with("; COMMIT"))
        })
        .expect("the transaction should end with a `COMMIT`");
    commands[..=commit]
        .iter()
        .filter(|command| command.is_round_trip())
}

/// Waits until a caller of the database has sent a round trip through `proxy` from the command of
/// sequence `start` on.
///
/// # Panics
///
/// Panics if that doesn't happen within [`HOOK_TIMEOUT`].
async fn wait_for_round_trip_since(proxy: &DbProxy, start: u64) {
    tokio::time::timeout(HOOK_TIMEOUT, async {
        while callers_round_trips(proxy, start, false).is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("a round trip should reach the proxy within the timeout");
}

/// Waits until the proxy has seen the open of a round from the command of sequence `start` on.
///
/// # Panics
///
/// Panics if the open doesn't arrive within [`HOOK_TIMEOUT`].
async fn wait_until_sent(proxy: &DbProxy, start: u64) {
    wait_for_open(proxy, start, |_| true).await;
}

/// Waits until the server's answer to the open of the last round, sent from the command of sequence
/// `start` on, has reached the runtime.
///
/// # Panics
///
/// Panics if the answer doesn't arrive within [`HOOK_TIMEOUT`].
async fn wait_until_answered(proxy: &DbProxy, start: u64) {
    wait_for_open(proxy, start, Command::is_answered).await;
}

/// Waits until the proxy has seen the open of a round from the command of sequence `start` on, and
/// `predicate` accepts the last one.
///
/// # Panics
///
/// Panics if that doesn't happen within [`HOOK_TIMEOUT`].
async fn wait_for_open(proxy: &DbProxy, start: u64, predicate: fn(&Command) -> bool) {
    tokio::time::timeout(HOOK_TIMEOUT, async {
        while !proxy
            .commands_since_query(ROUND_OPEN_PREFIX)
            .first()
            .is_some_and(|open| open.sequence >= start && predicate(open))
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "the round's open should reach the proxy's state within the timeout, the proxy's \
             connections: {:#?}",
            proxy.connections()
        )
    });
}

/// # Returns
///
/// A job of one task whose only input is `input`.
///
/// # Panics
///
/// Panics if the job fails to build or compress.
fn one_task_job_with_input(input: &[u8]) -> CompressedJobSubmission {
    let (graph, _) = build_flat_task_graph(1, 0, false, false);
    let mut inputs = TaskGraphInputBuilder::new();
    inputs
        .append_task_input(input)
        .expect("task input appending should succeed");
    CompressedJobSubmission {
        compressed_serialized_task_graph: compress_task_graph(&graph)
            .expect("task graph compression should succeed"),
        compressed_serialized_job_inputs: compress_job_inputs(&inputs.build())
            .expect("input compression should succeed"),
    }
}
