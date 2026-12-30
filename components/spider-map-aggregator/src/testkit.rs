//! Random jobs whose tasks always give the same maps, executors that make every kind of trouble,
//! and the comparison of the database with a plain map.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use sqlx::{Executor, Row};

use crate::config::{Config, Database};
use crate::db::{self, DbError};
use crate::job::JobSpec;
use crate::map::{AggregatorMap, FrameBuilder, columns};
use crate::scheduler::Assignment;
use crate::service::{Answer, GrantAnswer, Service};

#[derive(Clone, Copy)]
pub struct Rng(pub u64);

#[must_use]
pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    pub fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `payload`: a seed, and in the lowest 2 bits how many more generations may follow.
#[must_use]
pub fn random_job(seed: u64, generations: u64) -> JobSpec {
    let mut r = Rng(seed);
    JobSpec {
        tasks: 1 + r.below(12) as u32,
        maps: r.below(3) as u16 + u16::from(generations == 2),
        payload: (mix(seed) & !3 & (u64::MAX >> 1)) | generations,
    }
}

#[must_use]
pub fn children(s: &JobSpec, task: u32) -> Vec<JobSpec> {
    let mut r = Rng(s.payload ^ 0xc41d);
    let more = s.payload & 3;
    if more == 0 {
        return Vec::new();
    }
    let n = r.below(4);
    (0..n)
        .map(|i| (i, random_job(mix(s.payload + i + 1), more - 1)))
        .filter(|(i, _)| *i as u32 % s.tasks == task)
        .map(|c| c.1)
        .collect()
}

/// The maps of a task by their visible index.
#[must_use]
pub fn maps(s: &JobSpec, task: u32, visible: usize) -> Vec<(u16, AggregatorMap)> {
    let mut out = Vec::new();
    for idx in 0..visible {
        let kind = mix(s.payload ^ (idx as u64) << 50) % 9;
        let mut r = Rng(mix(s.payload ^ u64::from(task) << 32 ^ idx as u64));
        let mut m = AggregatorMap::new();
        match kind {
            // The same few keys in all tasks
            0 | 1 => {
                for i in 0..35 {
                    m.add(format!("message number {i}").as_bytes(), 1 + r.below(100) as i64).unwrap();
                }
            }
            // Many keys that come back, and some new ones
            2 | 3 => {
                for i in 0..400 {
                    let k = if i % 20 == 0 { 1 << 20 | r.below(1 << 20) } else { r.below(1000) };
                    m.add(format!("user{k:x}").as_bytes(), 1).unwrap();
                }
            }
            // New keys only
            4 => {
                for _ in 0..r.below(2000) {
                    m.add(&r.next().to_be_bytes(), 1).unwrap();
                }
            }
            // Long keys, some of them shortened. They differ only at the end.
            5 => {
                for _ in 0..60 {
                    let mut k = vec![b'x'; 900 + r.below(500) as usize];
                    k.extend_from_slice(&r.below(200).to_le_bytes());
                    m.add(&k, 3).unwrap();
                }
            }
            // The empty key, keys with every byte, and numbers of both signs and zero
            6 => {
                m.add(b"", 7).unwrap();
                for _ in 0..200 {
                    let k: Vec<u8> = (0..r.below(4)).map(|_| r.next() as u8).collect();
                    m.add(&k, r.below(1 << 50) as i64 - (1 << 49)).unwrap();
                }
                m.add(b"zero", 0).unwrap();
            }
            7 => {
                for _ in 0..50 {
                    let (a, b) = (r.below(5).to_string(), r.below(9).to_string());
                    let a = (r.below(4) > 0).then_some(a.as_bytes());
                    m.add(&columns(&[a, Some(b.as_bytes())]), 1).unwrap();
                }
            }
            _ => continue,
        }
        out.push((idx as u16, m));
    }
    out
}

#[must_use]
pub fn frame(s: &JobSpec, task: u32, visible: usize) -> Vec<u8> {
    let mut f = FrameBuilder::default();
    for (i, m) in maps(s, task, visible) {
        f.map(i, m.iter());
    }
    f.finish()
}

/// A frame with one map of `n` keys of `len` bytes. Other values of `from` give other keys. Doesn't
/// allocate once `f` is large enough.
pub fn write_keys(f: &mut Vec<u8>, from: u64, n: u64, len: usize) {
    f.clear();
    f.extend_from_slice(&[1, 0, 0, 0]);
    f.extend_from_slice(&(n as u32).to_le_bytes());
    for i in from..from + n {
        f.extend_from_slice(&(len as u16).to_le_bytes());
        f.extend_from_slice(&1i64.to_le_bytes());
        let at = f.len();
        f.resize(at + len, b'x');
        write_key(&mut f[at..], i);
    }
}

/// The key of number `i`: in the last 16 bytes as digits, or as 8 bytes if there isn't more room.
pub fn write_key(k: &mut [u8], i: u64) {
    let x = mix(i + 1);
    let l = k.len();
    if l < 16 {
        k[l - 8..].copy_from_slice(&x.to_be_bytes());
    } else {
        for (j, b) in k[l - 16..].iter_mut().enumerate() {
            *b = b"0123456789abcdef"[(x >> (60 - 4 * j) & 15) as usize];
        }
    }
}

/// How often things go wrong, in percent.
#[derive(Clone, Copy, Default)]
pub struct Trouble {
    pub fails: u64,
    pub second: u64,
    pub repeated: u64,
    pub lost_grant: u64,
    pub dies: u64,
    pub cancels: u64,
    pub slow_us: u64,
}

pub const ALL: Trouble = Trouble {
    fails: 10,
    second: 10,
    repeated: 10,
    lost_grant: 20,
    dies: 5,
    cancels: 20,
    slow_us: 300,
};

/// Sends a report until it is answered for good, like an execution manager.
pub async fn deliver(
    s: &Arc<Service>,
    a: &Assignment,
    f: &[u8],
    kids: &[JobSpec],
    t: &Trouble,
    r: &mut Rng,
) -> Answer {
    if f.len() > s.config.inline_bytes {
        if r.chance(t.lost_grant) {
            let _ = s.grant(a, f.len()).await;
        }
        if r.chance(t.lost_grant) {
            let _ = tokio::time::timeout(Duration::from_micros(200), s.grant(a, f.len())).await;
            s.drop_grant(a);
            let x = s.report(a, f, kids).await;
            assert!(
                matches!(x, Answer::NoGrant | Answer::Stale | Answer::PutBack | Answer::Duplicate),
                "without a grant: {x:?}"
            );
            if x != Answer::NoGrant {
                return x;
            }
        }
        match s.grant(a, f.len()).await {
            GrantAnswer::Granted => {}
            GrantAnswer::PutBack => return Answer::PutBack,
            GrantAnswer::Gone => return Answer::Stale,
            GrantAnswer::TooLarge => return Answer::Refused("too large".into()),
        }
        if r.chance(t.dies) {
            s.remove_instance(a);
            return Answer::Stale;
        }
    }
    loop {
        match s.report(a, f, kids).await {
            Answer::Busy => tokio::time::sleep(Duration::from_millis(1)).await,
            x => return x,
        }
    }
}

async fn executor(s: Arc<Service>, t: Trouble, mut r: Rng) {
    loop {
        let a = s.scheduler.next().await;
        if t.slow_us > 0 {
            tokio::time::sleep(Duration::from_micros(r.below(t.slow_us))).await;
        }
        if r.chance(t.fails) {
            s.remove_instance(&a);
            continue;
        }
        let f = frame(&a.job.spec, a.task, a.job.maps.len());
        let kids = children(&a.job.spec, a.task);
        if r.chance(t.second) {
            if let Some(b) = s.second_instance(&a) {
                let (mut r1, mut r2) = (Rng(r.next()), Rng(r.next()));
                let (x, y) = tokio::join!(
                    deliver(&s, &a, &f, &kids, &t, &mut r1),
                    deliver(&s, &b, &f, &kids, &t, &mut r2)
                );
                let both = x == Answer::Accepted && y == Answer::Accepted;
                assert!(!both || s.config.broken.is_some(), "both count");
                continue;
            }
        }
        let x = deliver(&s, &a, &f, &kids, &t, &mut r).await;
        assert!(!matches!(x, Answer::Refused(_)), "{x:?}");
        if r.chance(t.repeated) && x == Answer::Accepted {
            let x = s.report(&a, &f, &kids).await;
            let ok = matches!(x, Answer::Duplicate | Answer::Stale);
            assert!(ok || s.config.broken.is_some(), "repeated: {x:?}");
        }
    }
}

fn canceller(s: &Arc<Service>, t: Trouble, mut r: Rng) {
    for root in s.roots() {
        if !r.chance(t.cancels) {
            continue;
        }
        let (s, mut r) = (s.clone(), Rng(r.next()));
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(r.below(30))).await;
            if r.chance(60) {
                // Wait until a child has succeeded.
                loop {
                    let Some(tree) = s.job(root).map(|j| j.tree.clone()) else { return };
                    let over = |j: &Arc<crate::job::Job>| j.state() == crate::job::State::Succeeded;
                    if tree.jobs.lock().iter().any(over) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
            let failed = r.chance(30).then_some(root);
            let _ = s.stop_tree(root, failed).await;
        });
    }
}

/// Runs all jobs of the service to their end. Fails if the service commits nothing for a minute, or
/// if this takes longer than ten minutes.
///
/// # Errors
///
/// A text if the service stops by itself or nothing moves any more.
pub async fn work(s: &Arc<Service>, executors: usize, t: Trouble, seed: u64) -> Result<(), String> {
    let mut set = tokio::task::JoinSet::new();
    for i in 0..executors as u64 {
        set.spawn(executor(s.clone(), t, Rng(mix(seed ^ i << 40))));
    }
    if t.cancels > 0 {
        canceller(s, t, Rng(mix(seed ^ 77)));
    }
    let r = tokio::select! {
        () = s.idle() => Ok(()),
        x = set.join_next() => Err(format!("an executor ended: {x:?}")),
        () = stuck(s) => Err(format!(
            "stuck with {} jobs, {:?}", s.open_jobs(), s.metrics
        )),
    };
    set.abort_all();
    while set.join_next().await.is_some() {}
    if let Some(f) = s.fatal() {
        return Err(f.clone());
    }
    r
}

/// Returns once the service has committed nothing for a minute, or after ten minutes.
async fn stuck(s: &Service) {
    let committed = || {
        let m = s.metrics.snapshot();
        m.front_tx + m.back_tx + m.job_tx + m.deleted_rows
    };
    let start = tokio::time::Instant::now();
    let (mut last, mut since) = (committed(), start);
    while since.elapsed() < Duration::from_secs(60) && start.elapsed() < Duration::from_secs(600) {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let now = committed();
        if now != last {
            (last, since) = (now, tokio::time::Instant::now());
        }
    }
}

/// Whether all memory, places and slots came back.
///
/// # Errors
///
/// What is missing.
pub async fn check_free(s: &Service) -> Result<(), String> {
    let c = &s.config;
    let mut now = String::new();
    for _ in 0..200 {
        let want = (0, c.channel_bytes / crate::config::PLACE, c.slots);
        let have = (s.pool.used(), s.channel.free_places(), s.scheduler.free_slots());
        let (small, large, _) = s.free_report_memory();
        let reports = (c.small_report_bytes / 64 * 64, c.large_report_bytes / 64 * 64);
        if want == have && reports == (small, large) {
            return Ok(());
        }
        now = format!("{have:?} instead of {want:?}, {small} and {large} of {reports:?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    Err(now)
}

pub type Rows = BTreeMap<(u64, u16, Vec<u8>, u64), i64>;

/// All rows of the table.
///
/// # Errors
///
/// Forwards the errors of the statement.
pub async fn rows(d: &Database, table: &str) -> Result<Rows, DbError> {
    let mut c = db::connect(d, d.port, false).await?;
    let sql = format!("SELECT job_id, idx, k, contributor_id, n FROM {table}");
    let r = c.fetch_all(sql.as_str()).await?;
    Ok(r.iter().map(|r| ((r.get(0), r.get(1), r.get(2), r.get(3)), r.get(4))).collect())
}

#[derive(Debug, Default)]
pub struct Summary {
    pub succeeded: usize,
    pub stopped: usize,
    pub jobs: usize,
    pub rows: usize,
}

/// Compares the database with what the random jobs must have produced.
///
/// # Errors
///
/// The first differences.
pub async fn check(d: &Database) -> Result<Summary, String> {
    let e = |e: DbError| e.to_string();
    let mut c = db::connect(d, d.port, false).await.map_err(e)?;
    let jobs = c
        .fetch_all("SELECT id, parent_id, COALESCE(root_id, id), state, tasks, maps, payload FROM jobs ORDER BY id")
        .await
        .map_err(|x| x.to_string())?;
    let mut states = BTreeMap::new();
    let mut visible: BTreeMap<u64, Vec<(u64, u16)>> = BTreeMap::new();
    let mut kids: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut want = Rows::new();
    let mut sum = Summary::default();
    let mut specs = Vec::new();
    for j in &jobs {
        let (id, parent): (u64, Option<u64>) = (j.get(0), j.get(1));
        let (root, state): (u64, String) = (j.get(2), j.get(3));
        let spec = JobSpec { tasks: j.get(4), maps: j.get(5), payload: j.get(6) };
        states.insert(id, state.clone());
        let mut v: Vec<(u64, u16)> = (0..spec.maps).map(|i| (id, i)).collect();
        if let Some(p) = parent {
            v.extend_from_slice(&visible[&p]);
            kids.entry(p).or_default().push(spec.payload);
        }
        visible.insert(id, v);
        let over = matches!(state.as_str(), "Succeeded" | "Failed" | "Cancelled");
        if !over {
            return Err(format!("job {id} is still {state}"));
        }
        if parent.is_none() {
            *(if state == "Succeeded" { &mut sum.succeeded } else { &mut sum.stopped }) += 1;
        }
        if states[&root] != "Succeeded" {
            continue;
        }
        if state != "Succeeded" {
            return Err(format!("job {id} is {state} in a tree that succeeded"));
        }
        sum.jobs += 1;
        specs.push((id, spec));
        for t in 0..spec.tasks {
            for (i, m) in maps(&spec, t, visible[&id].len()) {
                let (job, idx) = visible[&id][i as usize];
                for (k, n) in m.iter() {
                    *want.entry((job, idx, k.to_vec(), id)).or_insert(0) += n;
                }
            }
        }
    }
    for (id, s) in specs {
        let mut a: Vec<u64> =
            (0..s.tasks).flat_map(|t| children(&s, t)).map(|c| c.payload).collect();
        let mut b = kids.remove(&id).unwrap_or_default();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return Err(format!("job {id} has {} children, not {}", b.len(), a.len()));
        }
    }
    let have = rows(d, "unique_counts").await.map_err(e)?;
    sum.rows = have.len();
    compare(&want, &have)?;
    let seen = rows(d, "final_unique_counts").await.map_err(e)?;
    compare(&want, &seen).map_err(|e| format!("view: {e}"))?;
    Ok(sum)
}

/// # Errors
///
/// The first differences.
pub fn compare(want: &Rows, have: &Rows) -> Result<(), String> {
    if want == have {
        return Ok(());
    }
    let name = |k: &(u64, u16, Vec<u8>, u64)| {
        let key = String::from_utf8_lossy(&k.2[..k.2.len().min(20)]).into_owned();
        format!("map {}/{} key {key:?} of job {}", k.0, k.1, k.3)
    };
    let mut out = Vec::new();
    let mut n = 0;
    for (k, v) in want {
        if have.get(k) != Some(v) {
            n += 1;
            if out.len() < 4 {
                out.push(format!("{}: {v}, stored {:?}", name(k), have.get(k)));
            }
        }
    }
    let extra: Vec<_> = have.keys().filter(|k| !want.contains_key(*k)).collect();
    out.extend(extra.iter().take(4).map(|k| format!("{} is too much", name(k))));
    Err(format!("{n} rows wrong or missing, {} too many: {}", extra.len(), out.join("; ")))
}

/// A database for one test on the server of `MAP_AGGREGATOR_PORT`.
#[must_use]
pub fn database(name: &str) -> Database {
    let port = std::env::var("MAP_AGGREGATOR_PORT").ok().and_then(|p| p.parse().ok());
    Database {
        host: "127.0.0.1".into(),
        port: port.unwrap_or(33972),
        user: "root".into(),
        password: "bench".into(),
        name: format!("mapagg_{name}"),
        writer_port: None,
        tls: false,
    }
}

/// Little memory, so that every way is used: caches, the channel and reports are all too small.
#[must_use]
pub fn tight(d: Database, r: &mut Rng) -> Config {
    let mut c = Config::new(d, 8 << 20);
    c.cache_bytes = 32 << 10 << r.below(6);
    c.caches_at_once = [1, 4, 1024][r.below(3) as usize];
    c.channel_bytes = (64 << 10) * (1 + r.below(6) as usize);
    c.small_report_bytes = 128 << 10;
    c.large_report_bytes = 512 << 10 << r.below(2);
    c.inline_bytes = 4 << 10 << r.below(4);
    c.parts = [1, 8, 64, 256][r.below(4) as usize];
    c.tokio_locks = r.chance(50);
    c.writers = [1, 2, 4][r.below(3) as usize];
    c.slots = [None, Some(2), Some(4)][r.below(3) as usize];
    c.rows_per_transaction = [300, 10_000][r.below(2) as usize];
    c.rows_per_turn = 100;
    c.evicted_rows_per_transaction = [100, 1000][r.below(2) as usize];
    c.jobs_per_commit = [1, 3, 100][r.below(3) as usize];
    c.delete_range = [50, 10_000][r.below(2) as usize];
    c.connections = 8;
    c.evicted_rows_per_second = 1_000_000;
    c
}

/// The moment at which a service stops, wherever it is.
#[derive(Clone, Copy, Debug)]
pub enum Stop {
    AfterMillis(u64),

    /// As soon as the writers have committed so many transactions with rows.
    AfterTransactions(u64),
}

/// Runs a service in a runtime of its own. With `stop`, everything stops at that moment. Otherwise
/// all jobs run to their end, and the cleaner runs.
///
/// # Errors
///
/// The errors of [`work`] and [`check_free`].
pub async fn life(
    c: Config,
    jobs: Vec<JobSpec>,
    t: Trouble,
    seed: u64,
    stop: Option<Stop>,
) -> Result<(), String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap();
        let r = rt.block_on(async {
            let started = tokio::sync::OnceCell::new();
            let all = async {
                let s = Service::start(c).await.map_err(|e| e.to_string())?;
                let _ = started.set(s.clone());
                if !jobs.is_empty() {
                    s.submit(&jobs).await.map_err(|e| e.to_string())?;
                }
                work(&s, 16, t, seed).await?;
                s.clean().await;
                let r = check_free(&s).await;
                s.shut_down().await;
                r
            };
            let stopped = async {
                match stop {
                    None => std::future::pending().await,
                    Some(Stop::AfterMillis(ms)) => {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                    }
                    Some(Stop::AfterTransactions(n)) => {
                        let committed = |s: &Arc<Service>| {
                            let m = s.metrics.snapshot();
                            m.front_tx + m.back_tx
                        };
                        while started.get().is_none_or(|s| committed(s) < n) {
                            tokio::time::sleep(Duration::from_millis(1)).await;
                        }
                    }
                }
            };
            tokio::select! {
                r = all => r,
                () = stopped => Ok(()),
            }
        });
        rt.shutdown_background();
        let _ = tx.send(r);
    });
    rx.await.unwrap()
}
