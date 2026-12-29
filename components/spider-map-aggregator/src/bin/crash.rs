//! One life of a storage service that runs random jobs and may kill itself at a step.
//!
//! `map-aggregator-crash <database> <seed> <roots> <executors> <step or any or none> <times>`

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

use spider_map_aggregator::service::Service;
use spider_map_aggregator::testkit::{self, Rng, database, mix, random_job, tight, work};
use sqlx::{Executor, Row};

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| a[i].parse::<u64>().unwrap();
    let (seed, roots, executors, times) = (n(1), n(2), n(3) as usize, n(5));
    let step: &'static str = a[4].clone().leak();
    let mut c = tight(database(&a[0]), &mut Rng(seed));
    let seen = AtomicU64::new(0);
    c.hook = Some(Arc::new(move |s| {
        if (s == step || step == "any") && seen.fetch_add(1, SeqCst) + 1 == times {
            unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
        }
        None
    }));
    let s = Service::start(c).await.unwrap();
    let have: i64 = s
        .db
        .fetch_one("SELECT COUNT(*) FROM jobs WHERE parent_id IS NULL")
        .await
        .unwrap()
        .get(0);
    if have == 0 {
        let specs: Vec<_> = (0..roots).map(|i| random_job(mix(seed + i), 2)).collect();
        s.submit(&specs).await.unwrap();
    }
    let life = mix(seed ^ u64::from(std::process::id()));
    if let Err(e) = work(&s, executors, testkit::ALL, life).await {
        eprintln!("{e}");
        std::process::exit(2);
    }
    s.clean().await;
    if let Err(e) = testkit::check_free(&s).await {
        eprintln!("{e}");
        std::process::exit(3);
    }
}
