//! How many database round trips a child-set round takes before it publishes its children and in
//! all, on `MariaDB`, counted by a proxy between the runtime and the database.

use std::time::Duration;

use anyhow::Context;
use spider_core::job::JobState;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_storage::state::JobCreationConfig;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;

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

/// The most child job rows that one child job insertion carries.
const MAX_CHILDREN_PER_INSERTION: usize = 500;

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_child_set_round_publishes_before_any_round_trip_is_answered() -> anyhow::Result<()> {
    for num_children in [1, 607] {
        let env = start(true).await;
        let proxy = env
            .db_proxy
            .as_ref()
            .context("the env should have a proxy")?;
        let root_id = env.start_root(&JobShape::ONE_TASK).await;
        let task_instance_id = env.create_instance(root_id, TaskId::Index(0)).await;
        let receive_pause = env.pause(HookPoint::CommitterBeforeReceive, HookFilter::job(root_id));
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
        wait_until_sent(proxy).await;
        let open = proxy.commands_since_query(ROUND_OPEN_PREFIX);
        assert!(
            matches!(open.as_slice(), [command] if !command.is_answered),
            "with {num_children} children, the round should publish with its open sent and \
             unanswered, and nothing else sent, got {open:?}"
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
        wait_until_answered(proxy).await;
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
        assert_eq!(
            num_warm_round_trips(&proxy.commands_since_query(ROUND_OPEN_PREFIX)),
            expected_round_trips(num_children),
            "with {num_children} children"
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
    for num_children in [1, 607] {
        let env = start(false).await;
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
        assert_eq!(
            num_warm_round_trips(&proxy.commands_since_query(ROUND_OPEN_PREFIX)),
            expected_round_trips(num_children),
            "with {num_children} children"
        );
        env.audit().await;
        env.finish().await;
    }
    Ok(())
}

/// Starts a [`TestEnv`] whose runtime reaches the database through a proxy and publishes new jobs
/// early if `early_publication`.
///
/// # Returns
///
/// The started environment.
async fn start(early_publication: bool) -> TestEnv {
    TestEnv::start_with_config(TestRuntimeConfig {
        job_creation: JobCreationConfig { early_publication },
        routes_db_through_proxy: true,
        ..TestRuntimeConfig::default()
    })
    .await
}

/// # Returns
///
/// The round trips that a child-set round of `num_children` one-task children takes on a warm
/// connection: its open, its parent's update with outputs, its child job insertions and its commit.
const fn expected_round_trips(num_children: usize) -> usize {
    1 + 1 + num_children.div_ceil(MAX_CHILDREN_PER_INSERTION) + 1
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
    let commit = commands
        .iter()
        .position(|command| command.query.as_deref() == Some("COMMIT"))
        .expect("the transaction should end with a `COMMIT`");
    commands[..=commit]
        .iter()
        .filter(|command| command.is_round_trip() && command.kind != CommandKind::StmtPrepare)
        .count()
}

/// Waits until the proxy has seen the open of a round.
///
/// # Panics
///
/// Panics if the open doesn't arrive within [`HOOK_TIMEOUT`].
async fn wait_until_sent(proxy: &DbProxy) {
    wait_for_open(proxy, |_| true).await;
}

/// Waits until the server's answer to the open of the last round has reached the runtime.
///
/// # Panics
///
/// Panics if the answer doesn't arrive within [`HOOK_TIMEOUT`].
async fn wait_until_answered(proxy: &DbProxy) {
    wait_for_open(proxy, |open| open.is_answered).await;
}

/// Waits until the proxy has seen the open of a round, and `predicate` accepts the last one.
///
/// # Panics
///
/// Panics if that doesn't happen within [`HOOK_TIMEOUT`].
async fn wait_for_open(proxy: &DbProxy, predicate: fn(&Command) -> bool) {
    tokio::time::timeout(HOOK_TIMEOUT, async {
        while !proxy
            .commands_since_query(ROUND_OPEN_PREFIX)
            .first()
            .is_some_and(predicate)
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the round's open should reach the proxy's state within the timeout");
}
