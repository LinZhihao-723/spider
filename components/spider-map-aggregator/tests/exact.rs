//! Needs MariaDB on port `MAP_AGGREGATOR_PORT` (33972), user root, password bench:
//! `cargo test -p spider-map-aggregator --release -- --ignored --test-threads=4`

use spider_map_aggregator::db;
use spider_map_aggregator::service::Service;
use spider_map_aggregator::testkit::{
    ALL, Rng, Trouble, check, check_free, database, mix, random_job, tight, work,
};

fn seeds(default: u64) -> std::ops::Range<u64> {
    let v = |n: &str, d| std::env::var(n).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let from = v("SEED", 0);
    from..from + v("SEEDS", default)
}

async fn once(name: &str, seed: u64, t: Trouble) -> Result<String, String> {
    let d = database(name);
    db::recreate(&d).await.unwrap();
    let s = Service::start(tight(d.clone(), &mut Rng(seed))).await.unwrap();
    let specs: Vec<_> = (0..12).map(|i| random_job(mix(seed * 1000 + i), 2)).collect();
    s.submit(&specs).await.unwrap();
    work(&s, 16, t, seed).await?;
    s.clean().await;
    let r = check(&d).await?;
    check_free(&s).await?;
    let m = s.metrics.snapshot();
    s.shut_down().await;
    Ok(format!("{r:?} {m:?}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn random_jobs_without_trouble() {
    for seed in seeds(5) {
        let r = once("calm", seed, Trouble::default()).await;
        println!("{seed}: {r:?}");
        r.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires MariaDB"]
async fn random_jobs_with_all_trouble() {
    for seed in seeds(15) {
        let r = once("trouble", seed, ALL).await;
        println!("{seed}: {r:?}");
        r.unwrap();
    }
}
