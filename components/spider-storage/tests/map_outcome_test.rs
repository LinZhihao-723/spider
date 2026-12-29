//! What aggregators of maps leave behind instead of all pairs, on `MariaDB`: with and without
//! stored pairs, and with crashes, cancels and failures at the steps that compute and store it.

use std::num::NonZeroU64;
use std::time::Duration;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_storage::db::DbError;
use spider_storage::db::InternalJobOrchestration;
use spider_storage::db::MariaDbStorageConnector;
use spider_storage::state::StorageServerError;
use spider_storage::test_hooks::HookAction;
use spider_storage::test_hooks::HookCount;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;

use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Pairs;
use crate::map_aggregator_test::Report;
use crate::map_aggregator_test::SUM;
use crate::map_aggregator_test::all_keys;
use crate::map_aggregator_test::pairs;
use crate::map_aggregator_test::range;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::reached;

const KEY_COUNT: AggregatorDescriptor = AggregatorDescriptor::map_sum(MapResult::KeyCount);

const TIMEOUT: Duration = Duration::from_secs(60);

fn top(n: u64, by: PairOrder) -> AggregatorDescriptor {
    AggregatorDescriptor::map_sum(MapResult::Top {
        n: NonZeroU64::new(n).expect("n shouldn't be 0"),
        by,
    })
}

fn largest(n: u64) -> AggregatorDescriptor {
    top(n, PairOrder::ValueDescending)
}

fn first(n: u64) -> AggregatorDescriptor {
    top(n, PairOrder::KeyAscending)
}

/// # Returns
///
/// The first `n` of `pairs` in `order`.
fn expected_top(pairs: &Pairs, n: usize, order: PairOrder) -> Vec<(Vec<u8>, i64)> {
    let mut pairs: Vec<_> = pairs.iter().map(|(key, value)| (key.clone(), *value)).collect();
    if order == PairOrder::ValueDescending {
        pairs.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    }
    pairs.truncate(n);
    pairs
}

/// `num_children` jobs of one task, which only add to aggregators of their ancestors.
fn children(num_ancestor_aggregators: u32, num_children: usize) -> Report {
    let child = MapJob {
        num_ancestor_aggregators,
        ..MapJob::new(1, &[])
    };
    Report {
        children: vec![child.child(); num_children],
        ..Report::default()
    }
}

impl TestEnv {
    async fn num_keys(&self, job_id: JobId, aggregator: u32) -> u64 {
        let query = AggregatorMapQuery {
            limit: Some(0),
            with_num_keys: true,
            ..all_keys()
        };
        let page = self
            .read_page(job_id, aggregator, &query)
            .await
            .expect("the number of keys should be readable");
        assert_eq!(page.pairs, []);
        page.num_keys.expect("the number of keys should be set")
    }

    async fn top_pairs(
        &self,
        job_id: JobId,
        aggregator: u32,
        n: u64,
        order: PairOrder,
    ) -> Vec<(Vec<u8>, i64)> {
        let query = AggregatorMapQuery {
            order,
            limit: Some(n),
            ..all_keys()
        };
        self.read_page(job_id, aggregator, &query)
            .await
            .expect("the pairs should be readable")
            .pairs
    }

    async fn wait_for(&self, job_id: JobId, expected: JobState) {
        let start = Instant::now();
        while self.row_state(job_id).await != expected {
            assert!(start.elapsed() < TIMEOUT, "the job should become {expected:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.wait_for_job_state(job_id, expected).await;
    }

    /// # Returns
    ///
    /// The number of transactions with which the running service has stored pairs.
    async fn num_writes(&self) -> i64 {
        self.count(
            "SELECT CAST(SUM(`seq`) AS SIGNED) FROM `unique_count_batches` WHERE `session_id` = \
             (SELECT MAX(`session_id`) FROM `unique_count_batches`);",
        )
        .await
    }

    async fn num_outcomes(&self, job_id: JobId) -> i64 {
        self.count(&format!(
            "SELECT COUNT(*) FROM `aggregators` WHERE `job_id` = {job_id} AND (`int_value` IS NOT \
             NULL OR `state` IS NOT NULL);"
        ))
        .await
    }
}

#[tokio::test]
#[ignore = "requires MariaDB"]
async fn maps_that_fit_leave_only_their_outcome_and_no_pair_is_ever_written() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let aggregators = [KEY_COUNT, SUM, largest(3), first(2), KEY_COUNT, largest(5)];
    let mut job_ids = Vec::new();
    for _ in 0..2 {
        let job_id = env.start_map_job(&MapJob::new(2, &aggregators)).await;
        for task_index in 0..2 {
            let map: &[(&[u8], i64)] = &[(b"b", 2), (b"", -9), (b"a", 2), (b"c", 5), (b"\xff", 2)];
            let map = &map[task_index..];
            env.run_map_task(job_id, task_index, &Report::of(&[(0, map), (2, map), (3, map)]))
                .await;
        }
        env.wait_for(job_id, JobState::Succeeded).await;
        job_ids.push(job_id);
    }
    assert_eq!(env.num_writes().await, 0);
    let check = async |env: &TestEnv, job_id: JobId| {
        assert_eq!(env.num_keys(job_id, 0).await, 5);
        assert_eq!(env.num_keys(job_id, 4).await, 0);
        assert_eq!(
            env.top_pairs(job_id, 2, 3, PairOrder::ValueDescending).await,
            [(b"c".to_vec(), 10), (b"a".to_vec(), 4), (b"\xff".to_vec(), 4)]
        );
        assert_eq!(
            env.top_pairs(job_id, 2, 1, PairOrder::ValueDescending).await,
            [(b"c".to_vec(), 10)]
        );
        assert_eq!(
            env.top_pairs(job_id, 3, 2, PairOrder::KeyAscending).await,
            [(Vec::new(), -18), (b"a".to_vec(), 4)]
        );
        assert_eq!(env.top_pairs(job_id, 5, 5, PairOrder::ValueDescending).await, []);
    };
    for job_id in &job_ids {
        check(&env, *job_id).await;
    }
    sqlx::query("UPDATE `jobs` SET `ended_at` = NOW() - INTERVAL 1 HOUR WHERE `id` = ?;")
        .bind(job_ids[0])
        .execute(&env.pool)
        .await?;

    let stopped = env.stop().await;
    let connector = MariaDbStorageConnector::connect(&stopped.config.db).await?;
    assert_eq!(connector.delete_expired_terminated_jobs(60).await?, [job_ids[0]]);
    let env = stopped.start(TestHooks::default()).await;
    check(&env, job_ids[1]).await;
    assert_eq!(env.num_outcomes(job_ids[0]).await, 0);
    env.finish().await;
    Ok(())
}

/// The same maps in much and in little memory, compared with sums that the test adds up.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn evicted_maps_leave_the_same_outcome_as_those_that_fit() -> anyhow::Result<()> {
    const NUM_TASKS: usize = 9;

    let mut random = StdRng::seed_from_u64(3);
    let mut truth = Pairs::new();
    let mut reports = Vec::new();
    for task_index in 0..NUM_TASKS as u64 {
        let map: Pairs = (0..23_000)
            .map(|_| {
                let key: u64 = random.random_range(0..40_000) + 20_000 * task_index;
                (key.to_be_bytes().to_vec(), random.random_range(-9..10))
            })
            .collect();
        for (key, value) in &map {
            *truth.entry(key.clone()).or_default() += value;
        }
        let map: Vec<_> = map.iter().map(|(key, value)| (&key[..], *value)).collect();
        let small = &map[..7];
        reports.push([0, 1, 2].map(|aggregator| {
            if aggregator == 0 {
                Report::of(&[(0, &map), (3, small)])
            } else {
                Report::of(&[(aggregator, &map)])
            }
        }));
    }
    let results = [
        KEY_COUNT,
        largest(1024),
        first(1024),
        // This one fits in both cases.
        KEY_COUNT,
    ];
    for memory_limit_mib in [512, 8] {
        let env = TestEnv::start_with_map_memory(memory_limit_mib).await;
        let from_rows = env.hooks.arm(
            HookPoint::CommitterBeforeMapOutcome,
            HookFilter::default(),
            HookAction::Observe,
            HookCount::Always,
        );
        let start = Instant::now();
        let job_id = env.start_map_job(&MapJob::new(3 * NUM_TASKS, &results)).await;
        for (task_index, report) in reports.iter().flatten().enumerate() {
            env.run_map_task(job_id, task_index, report).await;
        }
        env.wait_for(job_id, JobState::Succeeded).await;
        println!("{memory_limit_mib} MiB: {:?}", start.elapsed());
        println!("{} outcomes from rows", from_rows.hits());
        assert_eq!(from_rows.hits() == 0, memory_limit_mib == 512);
        assert_eq!(env.num_writes().await == 0, memory_limit_mib == 512);
        assert_eq!(env.num_keys(job_id, 0).await, truth.len() as u64);
        for (aggregator, order) in [
            (1, PairOrder::ValueDescending),
            (2, PairOrder::KeyAscending),
        ] {
            assert!(
                env.top_pairs(job_id, aggregator, 1024, order).await
                    == expected_top(&truth, 1024, order)
            );
        }
        env.wait_until_no_rows("the outcomes are stored").await;
        assert_eq!(
            env.count("SELECT COUNT(*) FROM `aggregators` WHERE `is_final`;").await,
            4
        );
        env.finish().await;
    }
    Ok(())
}

/// The service crashes at each step, before and after the outcome is stored. A job whose children
/// add to its maps has stored pairs.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_crash_at_any_step_changes_no_outcome() -> anyhow::Result<()> {
    for (point, has_child, is_stored) in [
        (HookPoint::MapAggregator("end:computed"), false, false),
        (HookPoint::TaskSuccessBeforeOutputsCommit, false, false),
        (HookPoint::CommitterRoundAfterDbWrite, false, true),
        (HookPoint::CommitterBeforeMapOutcome, true, false),
        (HookPoint::CommitterRoundAfterDbWrite, true, true),
    ] {
        let what = format!("{point:?}, child: {has_child}");
        let mut env = TestEnv::start().await;
        let root = env
            .start_map_job(&MapJob::new(1, &[KEY_COUNT, MAP, largest(4)]))
            .await;
        let report = Report::of(&[
            (0, &[(b"a", 1), (b"b", 1)]),
            (1, &[(b"x", 1)]),
            (2, &[(b"a", 1), (b"b", 3)]),
        ]);
        let mut last_id = root;
        let mut last_report = report.clone();
        if has_child {
            env.run_map_task(root, 0, &Report {
                maps: report.maps.clone(),
                ..children(3, 1)
            })
            .await;
            env.wait_for(root, JobState::BlockingOnChildren).await;
            last_id = env.children_of(root).await[0];
            last_report = Report::of(&[(0, &[(b"c", 1)]), (2, &[(b"a", 5), (b"c", 3)])]);
            assert_eq!(env.num_rows().await, 5, "{what}");
        }
        let hook = env
            .hooks
            .arm(point, HookFilter::default(), HookAction::Panic, HookCount::Once);
        env.run_map_task(last_id, 0, &last_report).await;
        let shutdown_handle = env.runtime.get_shutdown_handle();
        tokio::time::timeout(TIMEOUT, shutdown_handle.cancelled()).await?;
        assert!(shutdown_handle.is_fatal(), "{what}");
        drop(hook);
        assert_eq!(env.num_outcomes(root).await, if is_stored { 2 } else { 0 }, "{what}");
        env = env.restart().await;
        if !is_stored {
            env.run_map_task(last_id, 0, &last_report).await;
        }
        env.wait_for(root, JobState::Succeeded).await;
        let start = Instant::now();
        while env.num_rows().await != 1 {
            assert!(start.elapsed() < TIMEOUT, "{what}: rows are left");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        env.restart_and_check(root, has_child, &what).await;
    }
    Ok(())
}

impl TestEnv {
    async fn restart_and_check(self, root: JobId, has_child: bool, what: &str) {
        let env = self.restart().await;
        let (num_keys, expected): (_, &[(&[u8], i64)]) = if has_child {
            (3, &[(b"a", 6), (b"b", 3), (b"c", 3)])
        } else {
            (2, &[(b"b", 3), (b"a", 1)])
        };
        let expected: Vec<_> = expected.iter().map(|(key, value)| (key.to_vec(), *value)).collect();
        assert_eq!(env.num_keys(root, 0).await, num_keys, "{what}");
        let order = PairOrder::ValueDescending;
        assert_eq!(env.top_pairs(root, 2, 4, order).await, expected, "{what}");
        assert_eq!(env.final_pairs(root, 1, 1).await, pairs(&[(b"x", 1)]), "{what}");
        env.finish().await;
    }
}

/// The cancel of a tree whose outcome is computed from stored pairs doesn't wait for it.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_cancelled_or_failed_job_leaves_no_outcome() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    for point in [
        HookPoint::MapAggregator("end:computed"),
        HookPoint::TaskSuccessBeforeOutputsCommit,
    ] {
        let job_id = env.start_map_job(&MapJob::new(1, &[KEY_COUNT, largest(2)])).await;
        let pause = env.pause(point, HookFilter::default());
        env.run_map_task(job_id, 0, &Report::of_range(1, 0, 10)).await;
        reached(&pause, 1).await;
        assert_eq!(env.cancel(job_id).await?, JobState::Cancelled);
        pause.release();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(env.row_state(job_id).await, JobState::Cancelled, "{point:?}");
        assert_eq!(env.num_outcomes(job_id).await, 0, "{point:?}");
    }

    for is_cancelled in [true, false] {
        let root = env.start_map_job(&MapJob::new(1, &[KEY_COUNT])).await;
        let parent = MapJob {
            num_ancestor_aggregators: 1,
            ..MapJob::new(1, &[KEY_COUNT, largest(2)])
        };
        let sibling = children(1, 1).children[0].clone();
        env.run_map_task(root, 0, &Report {
            children: vec![parent.child(), sibling],
            ..Report::of_range(0, 0, 10)
        })
        .await;
        env.wait_for(root, JobState::BlockingOnChildren).await;
        let [parent, sibling] = env.children_of(root).await[..] else {
            panic!("the root should have two children");
        };
        env.run_map_task(parent, 0, &Report {
            maps: Report::of_range(2, 0, 10).maps,
            ..children(3, 1)
        })
        .await;
        env.wait_for(parent, JobState::BlockingOnChildren).await;
        let grandchild = env.children_of(parent).await[0];
        let pause = env.pause(HookPoint::CommitterBeforeMapOutcome, HookFilter::job(parent));
        env.run_map_task(grandchild, 0, &Report::of_range(1, 0, 10)).await;
        reached(&pause, 1).await;
        // The pause goes on until the tree has ended.
        let expected = if is_cancelled {
            env.cancel(root).await?;
            JobState::Cancelled
        } else {
            let instance_id = env.create_instance(sibling, TaskId::Index(0)).await;
            env.task_failure(sibling, TaskId::Index(0), instance_id, "failure")
                .await?;
            JobState::Failed
        };
        assert_eq!(env.row_state(root).await, expected);
        pause.release();
        env.wait_until_no_rows("a tree without an outcome").await;
        for job_id in [root, parent] {
            assert!(env.row_state(job_id).await.is_terminal());
            assert_eq!(env.num_outcomes(job_id).await, 0);
        }
    }
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

/// The outcome is stored before the commit task runs, and stays until the job has succeeded.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn a_job_with_a_commit_task_stores_its_outcome_once() -> anyhow::Result<()> {
    for num_children in [0, 2] {
        let mut env = TestEnv::start().await;
        let root = env
            .start_map_job(&MapJob {
                with_commit: true,
                ..MapJob::new(1, &[KEY_COUNT, first(12)])
            })
            .await;
        let maps = |first_key| {
            let map: Vec<_> = range(first_key, 10).into_iter().collect();
            let map: Vec<_> = map.iter().map(|(key, value)| (&key[..], *value)).collect();
            Report::of(&[(0, &map), (1, &map)]).maps
        };
        env.run_map_task(root, 0, &Report {
            maps: maps(0),
            ..children(2, num_children)
        })
        .await;
        for (index, child_id) in (1..).zip(env.wait_for_children(root, num_children).await) {
            env.run_map_task(child_id, 0, &Report {
                maps: maps(5 * index),
                ..Report::default()
            })
            .await;
        }
        env.wait_for(root, JobState::CommitReady).await;
        assert_eq!(env.num_outcomes(root).await, 2);
        env.wait_until_no_rows("the outcome is stored").await;
        env = env.restart().await;
        let instance_id = env.create_instance(root, TaskId::Commit).await;
        env.commit_success(root, instance_id).await?;
        let mut expected = range(0, 10 + 5 * num_children as u64);
        if num_children > 0 {
            for key in 5..15_u64 {
                expected.insert(key.to_be_bytes().to_vec(), 2);
            }
        }
        assert_eq!(env.num_keys(root, 0).await, expected.len() as u64);
        let order = PairOrder::KeyAscending;
        assert_eq!(
            env.top_pairs(root, 1, 12, order).await,
            expected_top(&expected, 12, order)
        );
        env.finish().await;
    }
    Ok(())
}

impl TestEnv {
    async fn wait_for_children(&self, root: JobId, num_children: usize) -> Vec<JobId> {
        if num_children > 0 {
            self.wait_for(root, JobState::BlockingOnChildren).await;
        }
        self.children_of(root).await
    }
}

/// Sums of several jobs that don't fit in 64 bits are only an error for those who read them.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn too_large_sums_of_several_jobs_do_not_disturb_the_job() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let root = env
        .start_map_job(&MapJob::new(1, &[KEY_COUNT, largest(2), first(1)]))
        .await;
    let map: &[(&[u8], i64)] = &[(b"b", i64::MAX), (b"a", 0)];
    let report = Report::of(&[(0, map), (1, map), (2, map)]);
    env.run_map_task(root, 0, &Report {
        maps: report.maps.clone(),
        ..children(3, 1)
    })
    .await;
    let child_id = env.wait_for_children(root, 1).await[0];
    env.run_map_task(child_id, 0, &report).await;
    env.wait_for(root, JobState::Succeeded).await;
    assert_eq!(env.num_keys(root, 0).await, 2);
    let order = PairOrder::KeyAscending;
    assert_eq!(env.top_pairs(root, 2, 1, order).await, [(b"a".to_vec(), 0)]);
    let query = AggregatorMapQuery {
        order: PairOrder::ValueDescending,
        limit: Some(1),
        ..all_keys()
    };
    assert!(matches!(
        env.read_page(root, 1, &query).await,
        Err(StorageServerError::Db(DbError::AggregatorMapOverflow { .. }))
    ));
    env.finish().await;
    Ok(())
}

/// 1,024 keys of 1,000 bytes, with one more for the key order.
#[tokio::test]
#[ignore = "requires MariaDB"]
async fn the_largest_outcomes_can_be_stored_and_read() -> anyhow::Result<()> {
    let keys: Vec<Vec<u8>> = (0..2000_u32)
        .map(|index| {
            let mut key = vec![0xff; 996];
            key.extend(index.to_be_bytes());
            key
        })
        .collect();
    let mut map = AggregatorMapFrame::default();
    for (value, key) in (0..).zip(&keys) {
        map.pairs.push((key.clone(), value % 7));
    }
    let maps = map.encode_for(2);
    let expected: Pairs = map.pairs.into_iter().collect();
    let env = TestEnv::start().await;
    for num_children in [0, 1] {
        let root = env
            .start_map_job(&MapJob::new(1, &[first(1024), largest(1024)]))
            .await;
        env.run_map_task(root, 0, &Report {
            maps: maps.clone(),
            ..children(2, num_children)
        })
        .await;
        for child_id in env.wait_for_children(root, num_children).await {
            env.run_map_task(child_id, 0, &Report::default()).await;
        }
        env.wait_for(root, JobState::Succeeded).await;
        for (aggregator, order) in [
            (0, PairOrder::KeyAscending),
            (1, PairOrder::ValueDescending),
        ] {
            assert!(
                env.top_pairs(root, aggregator, 1024, order).await
                    == expected_top(&expected, 1024, order)
            );
        }
    }
    env.finish().await;
    Ok(())
}

/// The pairs of a map, for keys that are as long as shortened ones.
#[derive(Default)]
struct AggregatorMapFrame {
    pairs: Vec<(Vec<u8>, i64)>,
}

impl AggregatorMapFrame {
    /// # Returns
    ///
    /// A report's maps, which give the same pairs to the first `num_aggregators` aggregators.
    fn encode_for(&self, num_aggregators: u16) -> Vec<u8> {
        let mut builder = spider_core::task::aggregator_map::FrameBuilder::default();
        for index in 0..num_aggregators {
            builder.map(index, self.pairs.iter().map(|(key, value)| (&key[..], *value)));
        }
        builder.finish()
    }
}

/// One job brings 1.6 million different keys of 40 bytes in 66 reports of up to 3.9 MB. In the
/// default memory, nothing of it is evicted. `MEASURED_MEMORY_MIB` sets another limit, and measures
/// a job that keeps all pairs too.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn millions_of_keys_stay_in_memory() -> anyhow::Result<()> {
    const NUM_TASKS: u64 = 66;
    const NUM_KEYS: u64 = 1_632_795;
    const NUM_KEYS_PER_TASK: u64 = 77_000;

    let key = |index: u64| {
        let mut key = vec![b'k'; 32];
        key.extend((index.wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_be_bytes());
        key
    };
    let reports: Vec<Vec<u8>> = (0..NUM_TASKS)
        .map(|task| {
            let first_key = task * (NUM_KEYS - NUM_KEYS_PER_TASK) / (NUM_TASKS - 1);
            AggregatorMapFrame {
                pairs: (first_key..first_key + NUM_KEYS_PER_TASK)
                    .map(|index| (key(index), 1))
                    .collect(),
            }
            .encode_for(1)
        })
        .collect();
    println!("the largest report has {} bytes", reports[0].len());
    let memory_limit_mib = std::env::var("MEASURED_MEMORY_MIB")
        .ok()
        .map(|limit| limit.parse())
        .transpose()?;
    for descriptor in [KEY_COUNT, largest(10), first(1024)]
        .into_iter()
        .chain(memory_limit_mib.map(|_| MAP))
    {
        let env = TestEnv::start_with_map_memory(memory_limit_mib.unwrap_or(512)).await;
        let job_id = env
            .start_map_job(&MapJob::new(usize::try_from(NUM_TASKS)?, &[descriptor]))
            .await;
        let hooks = [
            HookPoint::MapAggregator("end:begin"),
            HookPoint::MapAggregator("end:drained"),
            HookPoint::TaskSuccessBeforeOutputsCommit,
            HookPoint::CommitterBeforeMapOutcome,
            HookPoint::CommitterRoundAfterDbWrite,
        ]
        .map(|point| {
            let hook = env.hooks.arm(
                point,
                HookFilter::default(),
                HookAction::Observe,
                HookCount::Always,
            );
            (point, hook)
        });
        let start = Instant::now();
        let mut handles = Vec::new();
        for (task_index, maps) in reports.iter().enumerate() {
            let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
            let report = Report {
                maps: maps.clone(),
                ..Report::default()
            };
            handles.push(tokio::spawn(
                env.report_maps_until_answered(job_id, task_index, instance_id, report),
            ));
        }
        for handle in handles {
            handle.await??;
        }
        let last_report = Instant::now();
        let mut steps = tokio::task::JoinSet::new();
        for hook in hooks {
            steps.spawn(async move {
                let is_hit = hook.1.reached(1, Duration::from_secs(300)).await.is_ok();
                is_hit.then(|| (Instant::now(), hook.0))
            });
        }
        while !env.row_state(job_id).await.is_terminal() {
            assert!(last_report.elapsed() < Duration::from_secs(300));
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        println!(
            "{:?}: {:?} for all reports, {:?} from the last one to the end of the job",
            descriptor.operation,
            last_report - start,
            last_report.elapsed()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        while let Some(step) = steps.try_join_next() {
            if let Some((at, point)) = step? {
                println!("    {point:?} after {:?}", at - last_report);
            }
        }
        drop(steps);
        if descriptor == MAP {
            assert_eq!(env.num_rows().await, i64::try_from(NUM_KEYS)?);
        } else if memory_limit_mib.is_none_or(|limit| limit >= 512) {
            assert_eq!(env.num_writes().await, 0);
        }
        if descriptor == KEY_COUNT {
            assert_eq!(env.num_keys(job_id, 0).await, NUM_KEYS);
        } else if descriptor == largest(10) {
            let pairs = env.top_pairs(job_id, 0, 10, PairOrder::ValueDescending).await;
            assert_eq!(pairs.len(), 10);
            assert!(pairs.iter().all(|pair| pair.1 == 4));
        }
        env.finish().await;
    }
    Ok(())
}
