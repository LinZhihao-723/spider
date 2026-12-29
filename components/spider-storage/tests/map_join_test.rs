//! What aggregators of maps leave behind, compared with twins that keep all pairs, with sums that
//! the tests add up on their own, and under limits of memory and connections.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::time::Duration;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use spider_core::job::JobState;
use spider_core::task::AggregatorDescriptor;
use spider_core::task::AggregatorId;
use spider_core::task::AggregatorMapPage;
use spider_core::task::AggregatorMapQuery;
use spider_core::task::MapResult;
use spider_core::task::PairOrder;
use spider_core::task::aggregator_map::FrameBuilder;
use spider_core::types::id::JobId;
use spider_core::types::id::TaskId;
use spider_storage::db::DbError;
use spider_storage::state::MapAggregatorConfig;
use spider_storage::state::StorageServerError;
use spider_storage::task_instance_pool::TaskInstancePoolConfig;
use spider_storage::test_hooks::HookFilter;
use spider_storage::test_hooks::HookPoint;
use spider_storage::test_hooks::TestHooks;
use tokio::task::JoinSet;

use crate::map_aggregator_test::MAP;
use crate::map_aggregator_test::MapJob;
use crate::map_aggregator_test::Report;
use crate::map_aggregator_test::all_keys;
use crate::runtime_infra::TestEnv;
use crate::runtime_infra::reached;

const TIMEOUT: Duration = Duration::from_secs(60);

type Sums = BTreeMap<Vec<u8>, i128>;

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

fn top(n: u64, by: PairOrder) -> MapResult {
    MapResult::Top {
        n: NonZeroU64::new(n).expect("n shouldn't be 0"),
        by,
    }
}

const RESULTS: usize = 6;

/// The first map keeps all pairs.
fn results(random: &mut StdRng) -> [MapResult; RESULTS] {
    [
        MapResult::AllPairs,
        MapResult::KeyCount,
        top(random.random_range(1..6), PairOrder::ValueDescending),
        top(random.random_range(1..6), PairOrder::KeyAscending),
        top([40, 1024][random.random_range(0..2)], PairOrder::ValueDescending),
        top([40, 1024][random.random_range(0..2)], PairOrder::KeyAscending),
    ]
}

/// The same pairs for each of the maps.
fn frame(pairs: &BTreeMap<Vec<u8>, i64>) -> Vec<u8> {
    let mut builder = FrameBuilder::default();
    for index in 0..RESULTS as u16 {
        builder.map(index, pairs.iter().map(|(key, value)| (&key[..], *value)));
    }
    builder.finish()
}

/// The page for `query` from all pairs, or [`None`] if one of its sums doesn't fit in 64 bits.
fn model(sums: &Sums, query: &AggregatorMapQuery) -> Option<AggregatorMapPage> {
    let mut all: Vec<_> = sums
        .iter()
        .filter(|(key, _)| query.after_key.as_ref().is_none_or(|after| *key > after))
        .collect();
    if query.order == PairOrder::ValueDescending {
        all.sort_by(|left, right| right.1.cmp(left.1).then(left.0.cmp(right.0)));
    }
    let limit = query.limit.map_or(usize::MAX, |limit| limit as usize);
    let has_more = all.len() > limit;
    all.truncate(limit);
    let pairs: Option<Vec<_>> = all
        .into_iter()
        .map(|(key, sum)| Some((key.clone(), i64::try_from(*sum).ok()?)))
        .collect();
    let pairs = pairs?;
    Some(AggregatorMapPage {
        next_after_key: pairs
            .last()
            .filter(|_| has_more && query.order == PairOrder::KeyAscending)
            .map(|pair| pair.0.clone()),
        pairs,
        num_keys: query.with_num_keys.then_some(sums.len() as u64),
    })
}

/// Whether `result` answers `query`, whatever the map has.
fn is_answerable(result: MapResult, query: &AggregatorMapQuery) -> bool {
    match result {
        MapResult::AllPairs => true,
        MapResult::KeyCount => query.limit == Some(0),
        MapResult::Top { n, by } => {
            query.order == by
                && !query.with_num_keys
                && query.after_key.is_none()
                && query.limit.is_some_and(|limit| limit <= n.get())
        }
    }
}

fn random_query(random: &mut StdRng, sums: &Sums) -> AggregatorMapQuery {
    let limit = match random.random_range(0..6) {
        0 => 0,
        1 => random.random_range(0..7),
        2 => random.random_range(38..42),
        3 => random.random_range(1022..1025),
        4 => sums.len() as u64 % 1025,
        _ => random.random_range(0..1025),
    };
    let order =
        [PairOrder::KeyAscending, PairOrder::ValueDescending][random.random_range(0..2)];
    let is_by_key = order == PairOrder::KeyAscending;
    AggregatorMapQuery {
        order,
        limit: (!is_by_key || random.random_bool(0.9)).then_some(limit),
        after_key: (is_by_key && random.random_bool(0.1)).then(|| {
            let index = random.random_range(0..=sums.len());
            sums.keys().nth(index).cloned().unwrap_or_default()
        }),
        with_num_keys: random.random_bool(0.2),
    }
}

impl TestEnv {
    async fn wait_for_end_of(&self, job_id: JobId) -> JobState {
        let start = Instant::now();
        loop {
            let state = self.row_state(job_id).await;
            if state.is_terminal() {
                return state;
            }
            assert!(start.elapsed() < TIMEOUT, "job {job_id} hangs as {state:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Runs a job whose maps get the same pairs, and so do its children's.
    async fn run_twins(
        &self,
        random: &mut StdRng,
        results: &[MapResult],
        num_keys: u64,
        num_pairs: usize,
        num_children: usize,
        largest: i64,
    ) -> (JobId, Sums) {
        let mut sums = Sums::new();
        let is_equal = random.random_bool(0.3);
        let mut maps = || {
            let mut pairs = BTreeMap::new();
            for _ in 0..num_pairs {
                let index: u64 = random.random_range(0..num_keys);
                let mut key = index.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_be_bytes()
                    [..3 + index as usize % 6]
                    .to_vec();
                key.resize(key.len() + index as usize % 3, 0);
                let value = match random.random_range(0..8) {
                    _ if num_pairs == 1 => largest,
                    _ if is_equal => 5,
                    0 => largest,
                    1 => -largest,
                    2 => 0,
                    _ => random.random_range(-3..4),
                };
                pairs.insert(key, value);
            }
            for (key, value) in &pairs {
                *sums.entry(key.clone()).or_default() += i128::from(*value);
            }
            frame(&pairs)
        };
        let aggregators: Vec<_> =
            results.iter().map(|result| AggregatorDescriptor::map_sum(*result)).collect();
        let child = MapJob {
            num_ancestor_aggregators: RESULTS as u32,
            ..MapJob::new(1, &[])
        };
        let job_id = self.start_map_job(&MapJob::new(3, &aggregators)).await;
        for task_index in 0..3 {
            let report = Report {
                maps: maps(),
                children: vec![child.child(); if task_index == 1 { num_children } else { 0 }],
                ..Report::default()
            };
            let instance_id = self.create_instance(job_id, TaskId::Index(task_index)).await;
            self.report_maps_until_answered(job_id, task_index, instance_id, report)
                .await
                .expect("the report should count");
        }
        if num_children > 0 {
            wait_for(self, job_id, JobState::BlockingOnChildren).await;
        }
        for child_id in self.children_of(job_id).await {
            let instance_id = self.create_instance(child_id, TaskId::Index(0)).await;
            let report = Report {
                maps: maps(),
                ..Report::default()
            };
            self.report_maps_until_answered(child_id, 0, instance_id, report)
                .await
                .expect("the report should count");
        }
        (job_id, sums)
    }
}

/// Every answer of a map without pairs is that of its twin with all pairs, and that of the model.
/// What is refused depends only on the query.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn random_queries_get_the_answers_of_all_pairs() -> anyhow::Result<()> {
    let seed = number("SEED", 0);
    let mut random = StdRng::seed_from_u64(seed ^ 0x7e57);
    let env = TestEnv::start_with_map_memory(8).await;
    let (mut num_answers, mut num_refused, mut num_overflows) = (0, 0, 0);
    for round in 0..number("SEEDS", 40) {
        let results = results(&mut random);
        let num_keys = [1, 6, 41, 1_100, 60_000][round as usize % 5];
        let num_pairs = if num_keys > 10_000 { 3_900 } else { random.random_range(0..900) };
        let num_children = random.random_range(0..3);
        let largest = if random.random_bool(0.5) { 1 << 50 } else { i64::MAX / 4096 };
        // Then the sum of one job fits in 64 bits, but not that of a tree.
        let num_pairs = if round % 7 == 0 { 1 } else { num_pairs };
        let largest = if num_pairs == 1 { i64::MAX / 3 } else { largest };
        let (job_id, sums) = env
            .run_twins(&mut random, &results, num_keys, num_pairs, num_children, largest)
            .await;
        assert_eq!(env.wait_for_end_of(job_id).await, JobState::Succeeded);
        let rows = format!("FROM `unique_counts` WHERE `job_id` = {job_id} AND `idx`");
        let start = Instant::now();
        while env.count(&format!("SELECT COUNT(*) {rows} > 0;")).await != 0 {
            assert!(start.elapsed() < TIMEOUT, "round {round}: rows are left");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let num_keys: i64 = env.count(&format!("SELECT COUNT(DISTINCT `k`) {rows} = 0;")).await;
        assert_eq!(num_keys, i64::try_from(sums.len())?);
        for _ in 0..60 {
            let query = random_query(&mut random, &sums);
            let expected = model(&sums, &query);
            for (aggregator, result) in (0..).zip(results) {
                let what = format!("seed {seed}, round {round}, {result:?}, {query:?}");
                match (env.read_page(job_id, aggregator, &query).await, &expected) {
                    (Err(StorageServerError::Db(DbError::AggregatorMapUnanswerable { .. })), _) => {
                        assert!(!is_answerable(result, &query), "{what}: refused");
                        num_refused += 1;
                    }
                    (Err(StorageServerError::Db(DbError::AggregatorMapOverflow { .. })), None) => {
                        assert!(is_answerable(result, &query), "{what}: an overflow");
                        num_overflows += 1;
                    }
                    // The number of keys is right, although a sum isn't.
                    (Ok(page), None) if result == MapResult::KeyCount => {
                        assert_eq!(page.pairs, [], "{what}");
                    }
                    (Ok(page), Some(expected)) => {
                        assert!(is_answerable(result, &query), "{what}: answered");
                        assert!(page == *expected, "{what}: {page:?}");
                        num_answers += 1;
                    }
                    (other, _) => panic!("{what}: {other:?}"),
                }
            }
        }
    }
    println!("{num_answers} answers, {num_refused} refused, {num_overflows} overflows");
    assert!(num_answers > 0 && num_refused > 0 && num_overflows > 0);
    assert!(!env.is_fatal());
    env.finish().await;
    Ok(())
}

fn resident_kib() -> i64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("Linux should have it");
    let line = status.lines().find(|line| line.starts_with("VmRSS:")).expect("the line");
    line.split_whitespace().nth(1).and_then(|value| value.parse().ok()).expect("a number")
}

/// Jobs that end one after the other don't fill the memory with what they left behind.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn ended_jobs_keep_no_large_outcomes_in_memory() -> anyhow::Result<()> {
    const NUM_JOBS: usize = 200;

    let mut growth = Vec::new();
    let largest = top(1024, PairOrder::KeyAscending);
    for (result, retention_sec) in [(MapResult::KeyCount, 300), (largest, 1), (largest, 300)] {
        let mut stopped = TestEnv::start_with_map_memory(8).await.stop().await;
        stopped.config.job_cache_gc.terminated_job_retention_sec = retention_sec;
        stopped.config.job_cache_gc.gc_interval_sec = 1;
        let env = stopped.start(TestHooks::default()).await;
        let run_jobs = async |num_jobs: usize| {
            for _ in 0..num_jobs {
                let job = MapJob::new(3, &[AggregatorDescriptor::map_sum(result)]);
                let job_id = env.start_map_job(&job).await;
                for task_index in 0..3_usize {
                    let mut builder = FrameBuilder::default();
                    let keys: Vec<Vec<u8>> = (0..400)
                        .map(|index| {
                            let mut key = vec![b'k'; 990];
                            key.extend(format!("{:06}", task_index * 1000 + index).bytes());
                            key
                        })
                        .collect();
                    builder.map(0, keys.iter().map(|key| (&key[..], 1)));
                    let report = Report {
                        maps: builder.finish(),
                        ..Report::default()
                    };
                    let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
                    env.report_maps_until_answered(job_id, task_index, instance_id, report)
                        .await
                        .expect("the report should count");
                }
                assert_eq!(env.wait_for_end_of(job_id).await, JobState::Succeeded);
            }
        };
        run_jobs(20).await;
        let before = resident_kib();
        run_jobs(NUM_JOBS).await;
        assert_eq!(env.num_rows().await, 0, "all outcomes should come from memory");
        tokio::time::sleep(Duration::from_secs(4)).await;
        growth.push((resident_kib() - before) / 1024);
        println!(
            "{result:?}, jobs cached for {retention_sec} s: {} MiB more after {NUM_JOBS} jobs",
            growth.last().unwrap()
        );
        env.finish().await;
    }
    assert!(growth[2] - growth[0] < 32, "MiB: {growth:?}");
    Ok(())
}

/// Outcomes from rows, slow reads, clients that vanish, cancels and heartbeats, with fewer
/// connections than the limits divide.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires MariaDB"]
async fn few_connections_are_enough_for_everything_at_once() -> anyhow::Result<()> {
    for max_connections in [1, 2, 3, 4, 5] {
        let mut stopped = TestEnv::start_with(
            TaskInstancePoolConfig {
                execution_manager_stale_cutoff_sec: 24 * 60 * 60,
                ..TaskInstancePoolConfig::default()
            },
            MapAggregatorConfig { memory_limit_mib: 8 },
        )
        .await
        .stop()
        .await;
        stopped.config.db.max_connections = max_connections;
        let env = stopped.start(TestHooks::default()).await;
        let mut random = StdRng::seed_from_u64(number("SEED", 0) ^ u64::from(max_connections));
        let results = results(&mut random);
        let (final_id, _) = env.run_twins(&mut random, &results, 60_000, 3_900, 1, 1).await;
        assert_eq!(env.wait_for_end_of(final_id).await, JobState::Succeeded);
        let mut readers = JoinSet::new();
        for reader in 0..12_u64 {
            let service = env.service.clone();
            let execution_manager_id = env.execution_manager_id;
            readers.spawn(async move {
                let query = AggregatorMapQuery {
                    order: PairOrder::ValueDescending,
                    limit: Some(5),
                    ..all_keys()
                };
                for round in 0.. {
                    let pause = Duration::from_micros(300 * (reader * 7 + round) % 9_000);
                    if reader % 3 == 0 {
                        let update =
                            service.update_execution_manager_heartbeat(execution_manager_id);
                        let _ = tokio::time::timeout(pause / 6, update).await;
                    } else {
                        let read =
                            service.get_job_aggregator_map(final_id, AggregatorId::new(0), &query);
                        let _ = tokio::time::timeout(pause, read).await;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            });
        }
        let start = Instant::now();
        for round in 0..12 {
            let num_children = round % 3;
            let (job_id, sums) =
                env.run_twins(&mut random, &results, 9_000, 1_500, num_children, 9).await;
            if round % 4 == 3 {
                let _ = env.cancel(job_id).await;
            }
            if env.wait_for_end_of(job_id).await == JobState::Succeeded {
                let query = AggregatorMapQuery {
                    limit: Some(0),
                    with_num_keys: true,
                    ..all_keys()
                };
                let page = env.read_page(job_id, 1, &query).await?;
                assert_eq!(page.num_keys, Some(sums.len() as u64));
            } else {
                assert_eq!(round % 4, 3);
            }
        }
        println!("{max_connections} connections: {:?}", start.elapsed());
        assert!(!env.is_fatal());
        readers.shutdown().await;
        env.finish().await;
    }
    Ok(())
}

/// A cancel, and a failure elsewhere in the tree, interrupt a query that would take long. The
/// connection isn't used again, and other trees go on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn the_end_of_a_tree_interrupts_the_query_for_an_outcome() -> anyhow::Result<()> {
    let env = TestEnv::start().await;
    let inherited = MapJob {
        num_ancestor_aggregators: 1,
        ..MapJob::new(1, &[])
    };
    for is_cancelled in [true, false, true, false] {
        let key_count = AggregatorDescriptor::map_sum(MapResult::KeyCount);
        let root = env.start_map_job(&MapJob::new(1, &[MAP])).await;
        let parent = MapJob {
            num_ancestor_aggregators: 1,
            ..MapJob::new(1, &[key_count])
        };
        env.run_map_task(root, 0, &Report {
            children: vec![parent.child(), inherited.child()],
            ..Report::default()
        })
        .await;
        wait_for(&env, root, JobState::BlockingOnChildren).await;
        let [parent, sibling] = env.children_of(root).await[..] else {
            panic!("the root should have two children");
        };
        let grandchild = MapJob {
            num_ancestor_aggregators: 2,
            ..MapJob::new(1, &[])
        };
        env.run_map_task(parent, 0, &Report {
            children: vec![grandchild.child()],
            ..Report::of_range(1, 0, 10)
        })
        .await;
        wait_for(&env, parent, JobState::BlockingOnChildren).await;
        let grandchild = env.children_of(parent).await[0];
        let pause = env.pause(HookPoint::CommitterBeforeMapOutcome, HookFilter::job(parent));
        env.run_map_task(grandchild, 0, &Report::of_range(1, 5, 10)).await;
        reached(&pause, 1).await;
        let mut lock = env.pool.acquire().await?;
        sqlx::raw_sql("LOCK TABLES `unique_counts` WRITE;").execute(&mut *lock).await?;
        pause.release();
        let start = Instant::now();
        while env.count(WAITING).await == 0 {
            assert!(start.elapsed() < TIMEOUT, "the query should wait for the lock");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let other = env.start_map_job(&MapJob::new(1, &[key_count])).await;
        env.run_map_task(other, 0, &Report::of_range(0, 0, 10)).await;
        assert_eq!(env.wait_for_end_of(other).await, JobState::Succeeded);
        let start = Instant::now();
        let expected = if is_cancelled {
            env.cancel(root).await?;
            JobState::Cancelled
        } else {
            let instance_id = env.create_instance(sibling, TaskId::Index(0)).await;
            env.task_failure(sibling, TaskId::Index(0), instance_id, "failure").await?;
            JobState::Failed
        };
        assert_eq!(env.wait_for_end_of(root).await, expected);
        assert!(start.elapsed() < Duration::from_secs(3), "{:?}", start.elapsed());
        sqlx::raw_sql("UNLOCK TABLES;").execute(&mut *lock).await?;
        drop(lock);
        env.wait_until_no_rows("the tree has ended").await;
        assert!(!env.is_fatal());
    }
    env.finish().await;
    Ok(())
}

const WAITING: &str = "SELECT COUNT(*) FROM information_schema.processlist WHERE db = DATABASE() \
                       AND state LIKE 'Waiting for table metadata lock%' AND info LIKE '%GROUP BY%'";

async fn wait_for(env: &TestEnv, job_id: JobId, expected: JobState) {
    let start = Instant::now();
    while env.row_state(job_id).await != expected {
        let state = env.row_state(job_id).await;
        assert!(
            start.elapsed() < TIMEOUT && (state == expected || !state.is_terminal()),
            "job {job_id} is {state:?} instead of {expected:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    env.wait_for_job_state(job_id, expected).await;
}

/// Tasks bring sums to 2^31, and then new keys make the map grow. The job ends, at the latest after
/// a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn sums_just_above_31_bits_do_not_stop_the_service() -> anyhow::Result<()> {
    let mut env = TestEnv::start().await;
    let job = MapJob::new(4, &[AggregatorDescriptor::map_sum(MapResult::KeyCount)]);
    let job_id = env.start_map_job(&job).await;
    let mut num_stops = 0;
    for _ in 0..3 {
        for (task_index, (first_key, value)) in
            [(0, i64::from(i32::MAX)), (0, 1), (2_000, 1), (4_000, 1)].into_iter().enumerate()
        {
            let keys: Vec<_> = (first_key..first_key + 2_000_u64)
                .map(|index| index.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_be_bytes())
                .collect();
            let mut builder = FrameBuilder::default();
            builder.map(0, keys.iter().map(|key| (&key[..], value)));
            if env.is_fatal() {
                break;
            }
            let instance_id = env.create_instance(job_id, TaskId::Index(task_index)).await;
            let report = Report {
                maps: builder.finish(),
                ..Report::default()
            };
            let result = env.report_maps(job_id, task_index, instance_id, report).await;
            println!("task {task_index}: {result:?}");
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        if !env.is_fatal() {
            break;
        }
        num_stops += 1;
        env = env.restart().await;
    }
    println!("the service stopped {num_stops} times, and the job is {:?}", env.row_state(job_id).await);
    assert_eq!(num_stops, 0);
    assert_eq!(env.wait_for_end_of(job_id).await, JobState::Succeeded);
    env.finish().await;
    Ok(())
}
