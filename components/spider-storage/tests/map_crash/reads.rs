//! Clients that read a map while it goes.

use std::sync::Arc;
use std::time::Duration;

use spider_proto_rust::storage;
use spider_proto_rust::storage::JobOrchestrationServiceClient;
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::driver::Driver;
use crate::driver::Link;
use crate::plan::End;
use crate::plan::Plan;
use crate::plan::live;
use crate::plan::stop;
use crate::plan::watch_world;
use crate::service::Life;
use crate::service::Server;
use crate::world::JobSpec;
use crate::world::Pairs;
use crate::world::Shape;
use crate::world::World;
use crate::world::difference;

/// The first steps of the cleaner between two statements of a read. The answer must have all pairs,
/// whatever the server's default isolation level is.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires a MariaDB of its own"]
async fn a_map_that_is_deleted_during_a_read_is_read_completely() {
    let Some(port) = crate::db_port() else {
        return;
    };
    for level in ["READ-COMMITTED", "REPEATABLE-READ"] {
        let plan = Plan::new("read", port, 1, vec![JobSpec::of(1, 5, &[Shape::New(2000)])]).await;
        let pool = plan.setup.db.pool.clone();
        let set_level = async |level: &str| {
            sqlx::raw_sql(&format!("SET GLOBAL tx_isolation = '{level}'"))
                .execute(&pool)
                .await
                .unwrap();
        };
        set_level(level).await;
        let result = read_while_the_map_goes(&plan).await;
        set_level("REPEATABLE-READ").await;
        result.unwrap_or_else(|error| panic!("{level}: {error}"));
        plan.setup.db.drop().await;
        let _ = std::fs::remove_dir_all(plan.setup.dir);
    }
}

async fn read_while_the_map_goes(plan: &Plan) -> Result<(), String> {
    let pool = &plan.setup.db.pool;
    let world = Arc::new(World::new(plan.jobs.clone(), pool.clone(), false));
    let (links, receiver) = watch::channel(None);
    let driver = Driver {
        world: world.clone(),
        links: receiver,
        trouble: plan.trouble,
        is_lenient: false,
        submits_at_once: crate::is_early(),
        num_workers: plan.num_workers,
        seed: plan.seed,
    };
    let mut tasks = JoinSet::from_iter([driver.run(true)]);
    tasks.spawn(watch_world(world.clone()));
    let mut server = Server::spawn(&plan.setup, &Life::default(), 0);
    let End::Over = live(&mut server, &world, &links, &Life::default(), true).await else {
        return Err(format!("the job didn't end\n{}", server.errors()));
    };
    let job_id = *world.jobs[0].id.get().unwrap();
    let truth = &world.jobs[0].truth[0];

    let mut deleter = pool.acquire().await.unwrap();
    sqlx::raw_sql("LOCK TABLES unique_counts WRITE").execute(&mut *deleter).await.unwrap();
    let link = Link::new(server.port);
    let read = tokio::spawn(async move {
        let request = storage::JobAggregatorMapRequest {
            job_id,
            aggregator_id: 1,
            order: storage::AggregatorPairOrder::Key as i32,
            limit: None,
            after_key: None,
            with_num_keys: true,
        };
        JobOrchestrationServiceClient::new(link.channel).get_job_aggregator_map(request).await
    });
    let mut num_tries = 0;
    loop {
        let num_waiting: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM information_schema.processlist WHERE db = DATABASE() AND state \
             LIKE 'Waiting for table metadata lock%'",
        )
        .fetch_one(pool)
        .await
        .unwrap();
        if num_waiting > 0 {
            break;
        }
        num_tries += 1;
        if num_tries > 1000 {
            return Err("the read doesn't wait".to_owned());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    sqlx::raw_sql("UPDATE aggregators SET is_final = 0").execute(pool).await.unwrap();
    sqlx::raw_sql("DELETE FROM unique_counts ORDER BY k LIMIT 1000; UNLOCK TABLES")
        .execute(&mut *deleter)
        .await
        .unwrap();
    drop(deleter);
    let page = read.await.unwrap().map_err(|status| status.to_string())?.into_inner();
    tasks.shutdown().await;
    stop(server).await?;
    let pairs: Pairs = page.pairs.into_iter().map(|pair| (pair.key, pair.value)).collect();
    if page.num_keys != Some(truth.len() as u64) {
        return Err(format!("{:?} instead of {} keys", page.num_keys, truth.len()));
    }
    difference(truth, &pairs).map_or(Ok(()), Err)
}
