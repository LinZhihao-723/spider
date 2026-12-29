//! `map-aggregator-bench <run> key=value ...`, see `usage`. Prints one line per measurement.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use spider_map_aggregator::alloc::{self, Counting};
use spider_map_aggregator::config::Config;
use spider_map_aggregator::job::{Job, JobSpec};
use spider_map_aggregator::map::{FrameBuilder, decode, pair};
use spider_map_aggregator::proxy::{Gate, gate};
use spider_map_aggregator::service::{Answer, GrantAnswer, Service};
use spider_map_aggregator::testkit::{Rng, check_free, database, write_key, write_keys};
use spider_map_aggregator::db;
use sqlx::mysql::MySqlPoolOptions;
use sqlx::{Executor, MySqlPool, Row};

#[global_allocator]
static A: Counting = Counting;

const USAGE: &str = "map-aggregator-bench apply|ends|direct|mix|slots key=value ...
common: writers=N writer=<KiB for each> lock=parking|tokio version=design|memory|onelock limit=<MiB> parts=N cache=<KiB> threads=N port=P db=NAME mem=0|1
        measure=0|1 (lock holds) maps=<directory with <field>/<archive>.tsv>
        load=few|hot1000|hot10000|skewed|sparse|len<bytes>|<field>  new=<percent of new keys, for hot>
apply:  jobs=N reports=N reporters=N rate=<reports/s, 0 is as fast as possible> prefill=<rows> probe=<tx/s>
        sparse=<reports/s with only new keys for the first job>
ends:   jobs=N reports=<per job> spread=<ms> probe=<tx/s>
direct: jobs=N reports=N connections=N secs=N
mix:    secs=N small=<reports/s> hot=<reports/s> sparse=N reporters=<for sparse jobs> pause=<s> probe=<tx/s> most=<s>
arrive: secs=N large=N hot=<reports/s of all large jobs> small=<reports/s> idle=0|1
        large hot jobs run alone first, then 1,000 small jobs come at once
slots:  secs=N executors=N slots=N|none sparse=N first=<s that the sparse jobs run alone>";

struct Args(HashMap<String, String>);
impl Args {
    fn get<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.0.get(k).map_or(d, String::as_str)
    }
    fn num(&self, k: &str, d: u64) -> u64 {
        self.0.get(k).map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("{k}={v}")))
    }
}

/// The maps that the reports of a job contain, one after the other.
struct Load {
    frames: Vec<Vec<u8>>,
    /// Where the keys are that every report replaces by new ones. Then there is one frame only.
    fresh: Vec<u32>,
    /// Only every so many reports.
    every: u64,
    len: usize,
    /// Distinct keys and sum of the first n frames, without the fresh ones.
    distinct: Vec<u64>,
    sums: Vec<i64>,
}

static FRESH: AtomicU64 = AtomicU64::new(1 << 41);

impl Load {
    fn new(frames: Vec<Vec<u8>>, new_percent: u64, len: usize) -> Self {
        let mut seen = std::collections::HashSet::new();
        let (mut distinct, mut sums, mut fresh) = (vec![0], vec![0], Vec::new());
        for f in &frames {
            let items = &decode(f, 1).unwrap()[0].items;
            let mut sum = 0;
            for (i, it) in items.iter().enumerate() {
                let (k, n) = pair(f, it.at);
                sum += n;
                if (i as u64 * new_percent) % 100 + new_percent >= 100 {
                    fresh.push(it.at + 10);
                } else {
                    seen.insert(k.to_vec());
                }
            }
            distinct.push(seen.len() as u64);
            sums.push(sums.last().unwrap() + sum);
        }
        Self { frames, fresh, every: 1, len, distinct, sums }
    }

    fn by_name(name: &str, a: &Args) -> Self {
        let fixed = |n: u64, len: usize, new: u64| {
            let mut f = Vec::new();
            write_keys(&mut f, 0, n, len);
            Self::new(vec![f], new, len)
        };
        if let Some(n) = name.strip_prefix("hot") {
            return fixed(n.parse().unwrap(), 20, a.num("new", 1));
        }
        if let Some(n) = name.strip_prefix("len") {
            return fixed(1000, n.parse().unwrap(), 0);
        }
        match name {
            "few" => {
                let new = a.num("new", 0);
                let mut l = fixed(35, 37, 0);
                if new > 0 {
                    // One new key in every so many reports.
                    l.fresh.push(8 + 34 * (10 + 37) + 10);
                    l.every = (117 / 35 / new).max(1);
                    l.distinct[1] -= 1;
                }
                l
            }
            "sparse" => fixed(a.num("keys", 10_000), 20, 100),
            "skewed" => {
                let mut c = 0.0;
                let v: Vec<f64> = (1..=1_000_000).map(|i| { c += 1.0 / f64::from(i); c }).collect();
                let mut r = Rng(1);
                let frames = (0..a.num("frames", 500))
                    .map(|_| {
                        let mut m: HashMap<u64, i64> = HashMap::new();
                        for _ in 0..5000 {
                            let t = r.unit() * v[v.len() - 1];
                            *m.entry(v.partition_point(|x| *x < t) as u64).or_insert(0) += 1;
                        }
                        let keys: Vec<_> = m
                            .into_iter()
                            .map(|(i, n)| {
                                let mut k = vec![b'x'; 20];
                                write_key(&mut k, i);
                                (k, n)
                            })
                            .collect();
                        let mut f = FrameBuilder::default();
                        f.map(0, keys.iter().map(|(k, n)| (k.as_slice(), *n)));
                        f.finish()
                    })
                    .collect();
                Self::new(frames, 0, 20)
            }
            field => {
                let dir = format!("{}/{field}", a.get("maps", "maps"));
                let mut files: Vec<_> = std::fs::read_dir(&dir)
                    .unwrap_or_else(|e| panic!("{dir}: {e}"))
                    .map(|f| f.unwrap().path())
                    .filter(|p| p.extension().is_some_and(|e| e == "tsv"))
                    .collect();
                files.sort();
                let frames = files.iter().map(|p| {
                    let b = std::fs::read(p).unwrap();
                    let pairs: Vec<(Vec<u8>, i64)> = b
                        .split(|c| *c == b'\n')
                        .filter(|l| !l.is_empty())
                        .map(|l| {
                            let t = l.iter().rposition(|c| *c == b'\t').unwrap();
                            let n = std::str::from_utf8(&l[t + 1..]).unwrap().trim().parse().unwrap();
                            let k = std::str::from_utf8(&l[..t]).ok().and_then(|s| s.parse::<i64>().ok());
                            let k = k.map_or(l[..t].to_vec(), |x| (x as u64 ^ 1 << 63).to_be_bytes().to_vec());
                            (spider_map_aggregator::map::shorten(&k), n)
                        })
                        .collect();
                    let mut f = FrameBuilder::default();
                    f.map(0, pairs.iter().map(|(k, n)| (k.as_slice(), *n)));
                    f.finish()
                });
                Self::new(frames.collect(), 0, 0)
            }
        }
    }

    fn pairs(&self, report: u64) -> usize {
        let f = &self.frames[report as usize % self.frames.len()];
        u32::from_le_bytes(f[4..8].try_into().unwrap()) as usize
    }

    /// The frame of a report. `buf` belongs to the reporter and to this load.
    fn frame<'a>(&'a self, report: u64, buf: &'a mut Vec<u8>) -> &'a [u8] {
        let f = &self.frames[report as usize % self.frames.len()];
        if self.fresh.is_empty() {
            return f;
        }
        if buf.is_empty() {
            buf.extend_from_slice(f);
        }
        if report % self.every != 0 {
            for at in &self.fresh {
                let at = *at as usize;
                buf[at..at + self.len].copy_from_slice(&f[at..at + self.len]);
            }
            return buf;
        }
        let first = FRESH.fetch_add(self.fresh.len() as u64, Relaxed);
        for (i, at) in self.fresh.iter().enumerate() {
            write_key(&mut buf[*at as usize..*at as usize + self.len], first + i as u64);
        }
        buf
    }

    /// Distinct keys and sum of a job with that many reports.
    fn expect(&self, reports: u64) -> (u64, i64) {
        let n = self.frames.len() as u64;
        let (rounds, rest) = (reports / n, (reports % n) as usize);
        let first = self.distinct[if rounds > 0 { n as usize } else { rest }];
        (
            first
                + reports.div_ceil(self.every) * self.fresh.len() as u64
                + if self.every > 1 && reports > 1 { self.fresh.len() as u64 } else { 0 },
            rounds as i64 * self.sums[n as usize] + self.sums[rest],
        )
    }
}

fn config(a: &Args) -> Config {
    let mut d = database(a.get("db", "bench"));
    d.port = a.num("port", u64::from(d.port)) as u16;
    let mut c = Config::new(d, (a.num("limit", 512) as usize) << 20);
    c.parts = a.num("parts", 64) as usize;
    match a.get("version", "design") {
        "design" => {}
        "memory" => c.cache_bytes = 8 << 30,
        "onelock" => c.parts = 1,
        v => panic!("version={v}"),
    }
    if let Some(k) = a.0.get("cache") {
        c.cache_bytes = k.parse::<usize>().unwrap() << 10;
    }
    c.evicted_rows_per_second = a.num("evicted", c.evicted_rows_per_second as u64) as usize;
    c.sparse_row_cost = a.num("cost", c.sparse_row_cost as u64) as usize;
    c.rows_per_transaction = a.num("tx", 10_000) as usize;
    c.jobs_per_commit = a.num("group", c.jobs_per_commit as u64) as usize;
    c.caches_at_once = a.num("caches", 1024) as usize;
    if let Some(w) = a.0.get("writers") {
        (c.cache_bytes, c.writers) = (c.cache_bytes + c.writer_bytes, w.parse().unwrap());
        c.writer_bytes = ((a.num("limit", 512) as usize) << 15).max(c.writers << 21);
        if let Some(b) = a.0.get("writer") {
            c.writer_bytes = c.writers * (b.parse::<usize>().unwrap() << 10);
        }
        c.cache_bytes -= c.writer_bytes;
    }
    c.tokio_locks = a.get("lock", "parking") == "tokio";
    c.measure_locks = a.num("measure", 0) == 1;
    c
}

fn us(v: &mut Vec<u32>) -> String {
    if v.is_empty() {
        return "none".into();
    }
    v.sort_unstable();
    let p = |x: f64| v[((v.len() - 1) as f64 * x) as usize];
    format!("{}/{}/{}", p(0.5), p(0.99), p(1.0))
}

fn cpu() -> Duration {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    t(u.ru_utime) + t(u.ru_stime)
}

fn rss() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    s.split(' ').nth(1).unwrap().parse::<u64>().unwrap() * 4096
}

/// The largest resident memory and the largest counted memory since the start.
struct Memory {
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<u64>,
    from: (u64, i64),
}
impl Memory {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        alloc::reset_peak();
        let from = (rss(), alloc::live());
        let thread = std::thread::spawn(move || {
            let mut most = 0;
            while !s.load(Relaxed) {
                most = most.max(rss());
                std::thread::sleep(Duration::from_millis(2));
            }
            most
        });
        Self { stop, thread, from }
    }
    fn end(self) -> String {
        self.stop.store(true, Relaxed);
        let m = |b: i64| b as f64 / f64::from(1 << 20);
        let r = self.thread.join().unwrap();
        format!(
            "empty_mib={:.1} rss_more_mib={:.1} counted_more_mib={:.1}",
            m(self.from.0 as i64),
            m(r as i64 - self.from.0 as i64),
            m(alloc::peak() - self.from.1)
        )
    }
}

/// What Spider's committers do meanwhile: small transactions at fixed times.
struct Probe {
    stop: Arc<AtomicBool>,
    tasks: Vec<tokio::task::JoinHandle<Vec<u32>>>,
}
impl Probe {
    async fn start(p: &MySqlPool, rate: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let mut tasks = Vec::new();
        if rate > 0 {
            p.execute(sqlx::raw_sql(
                "CREATE TABLE IF NOT EXISTS probe (id INT PRIMARY KEY, v INT NOT NULL, b BLOB NOT \
                 NULL); INSERT IGNORE INTO probe SELECT seq, 0, REPEAT('x', 2000) FROM seq_1_to_1000",
            ))
            .await
            .unwrap();
            let next = Arc::new(AtomicU64::new(0));
            let start = Instant::now();
            for _ in 0..8 {
                let (p, stop, next) = (p.clone(), stop.clone(), next.clone());
                tasks.push(tokio::spawn(async move {
                    let mut out = Vec::with_capacity(1 << 16);
                    while !stop.load(Relaxed) {
                        let i = next.fetch_add(1, Relaxed);
                        let due = start + Duration::from_micros(i * 1_000_000 / rate);
                        tokio::time::sleep_until(due.into()).await;
                        let t = Instant::now();
                        let mut x = p.begin().await.unwrap();
                        x.execute("SELECT session_id FROM storage_fence WHERE id = 0 LOCK IN SHARE MODE")
                            .await
                            .unwrap();
                        x.execute(format!("UPDATE probe SET v = v + 1 WHERE id = {}", i % 1000 + 1).as_str())
                            .await
                            .unwrap();
                        x.commit().await.unwrap();
                        out.push(t.elapsed().as_micros() as u32);
                    }
                    out
                }));
            }
        }
        Self { stop, tasks }
    }
    async fn end(self) -> String {
        self.stop.store(true, Relaxed);
        let mut v = Vec::new();
        for t in self.tasks {
            v.extend(t.await.unwrap());
        }
        us(&mut v)
    }
}

async fn send(s: &Arc<Service>, job: &Arc<Job>, task: u32, frame: &[u8]) {
    assert!(try_send(s, job, task, frame).await, "put back");
}

/// Like an execution manager: asks for a grant if needed, and repeats if storage is busy. `false` if
/// the task was put back.
async fn try_send(s: &Arc<Service>, job: &Arc<Job>, task: u32, frame: &[u8]) -> bool {
    let a = s.start_task(job, task).unwrap();
    if frame.len() > s.config.inline_bytes {
        let g = s.grant(&a, frame.len()).await;
        assert_eq!(g, GrantAnswer::Granted, "{} bytes", frame.len());
    }
    loop {
        match s.report(&a, frame, &[]).await {
            Answer::Accepted => return true,
            Answer::Busy => tokio::time::sleep(Duration::from_millis(1)).await,
            Answer::PutBack => return false,
            x => panic!("{x:?}"),
        }
    }
}

async fn check(s: &Service, want: &[(u64, u64, i64)]) -> String {
    let rows = s
        .db
        .fetch_all("SELECT job_id, COUNT(*), CAST(SUM(n) AS SIGNED) FROM final_unique_counts GROUP BY job_id ORDER BY job_id")
        .await
        .unwrap();
    let have: Vec<(u64, u64, i64)> =
        rows.iter().map(|r| (r.get(0), r.get::<i64, _>(1) as u64, r.get(2))).collect();
    let mut want = want.to_vec();
    want.sort_unstable();
    want.retain(|w| w.1 > 0);
    if have != want {
        let i = have.iter().zip(&want).position(|(a, b)| a != b);
        return format!("WRONG({} of {} jobs, {:?})", have.len(), want.len(), i.map(|i| (have[i], want[i])));
    }
    match check_free(s).await {
        Ok(()) => "OK".into(),
        Err(e) => format!("LEAK({e})"),
    }
}

/// Connections that the service doesn't use.
async fn connections(s: &Service) -> MySqlPool {
    let d = &s.config.database;
    MySqlPoolOptions::new().max_connections(8).connect_with(db::options(d, d.port)).await.unwrap()
}

async fn fresh(c: Config) -> Arc<Service> {
    db::recreate(&c.database).await.unwrap();
    Service::start(c).await.unwrap()
}

async fn prefill(s: &Service, rows: u64) {
    if rows == 0 {
        return;
    }
    // Rows of 900 maps of finished jobs, with keys that are spread over each map.
    let sql = format!(
        "INSERT INTO unique_counts SELECT 1000000000 + seq MOD 900, 0, CONCAT('user', SUBSTR(MD5(seq), \
         1, 16)), 1000000000 + seq MOD 900, 1 FROM seq_1_to_{rows}"
    );
    s.db.execute("INSERT INTO jobs SELECT 1000000000 + seq, NULL, NULL, 'Succeeded', 0, 1, 0 FROM seq_0_to_899")
        .await
        .unwrap();
    s.db.execute(sql.as_str()).await.unwrap();
}

async fn apply(a: &Args) {
    let load = Arc::new(Load::by_name(a.get("load", "few"), a));
    let (jobs, reports) = (a.num("jobs", 1), a.num("reports", 100_000));
    let (rate, reporters) = (a.num("rate", 0), a.num("reporters", a.num("threads", 16)));
    let mut c = config(a);
    c.slots = None;
    let s = fresh(c).await;
    prefill(&s, a.num("prefill", 0)).await;
    let per = |j: u64| reports / jobs + u64::from(j < reports % jobs);
    let (sparse_rate, extra) = (a.num("sparse", 0), 20_000);
    let more = |j: u64| if j == 0 && sparse_rate > 0 { extra } else { 0 };
    let specs: Vec<_> = (0..jobs)
        .map(|j| JobSpec { tasks: (per(j) + more(j)) as u32, maps: 1, payload: 0 })
        .collect();
    let ids = s.create(&specs).await.unwrap();
    let list: Arc<Vec<Arc<Job>>> = Arc::new(ids.iter().map(|i| s.job(*i).unwrap()).collect());
    let probe = Probe::start(&connections(&s).await, a.num("probe", 0)).await;
    let next = Arc::new(AtomicU64::new(0));
    let ready = Arc::new(tokio::sync::Barrier::new(reporters as usize + 1));
    let start = Arc::new(std::sync::OnceLock::new());
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..reporters {
        let (s, load, list, next) = (s.clone(), load.clone(), list.clone(), next.clone());
        let (ready, start) = (ready.clone(), start.clone());
        set.spawn(async move {
            let mut buf = Vec::new();
            if !load.fresh.is_empty() {
                buf.extend_from_slice(&load.frames[0]);
            }
            let mut lat = Vec::with_capacity((2 * reports / reporters) as usize + 16);
            let (mut late, mut pairs) = (Vec::with_capacity(lat.capacity()), 0usize);
            // Once when all have their buffers, once to begin.
            ready.wait().await;
            ready.wait().await;
            let start: Instant = *start.get_or_init(Instant::now);
            loop {
                let r = next.fetch_add(1, Relaxed);
                if r >= reports {
                    return (lat, late, pairs);
                }
                if rate > 0 {
                    let due = start + Duration::from_nanos(r * 1_000_000_000 / rate);
                    tokio::time::sleep_until(due.into()).await;
                    late.push(due.elapsed().as_micros() as u32);
                }
                let (j, task) = (r % jobs, r / jobs);
                let f = load.frame(task, &mut buf);
                let t = Instant::now();
                send(&s, &list[j as usize], task as u32, f).await;
                lat.push(t.elapsed().as_micros() as u32);
                pairs += load.pairs(task);
                if rate == 0 && r % 64 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        });
    }
    let stop = Arc::new(AtomicBool::new(false));
    let mut besides = tokio::task::JoinSet::new();
    let sparse = Arc::new(Load::by_name("sparse", a));
    let sent = Arc::new(AtomicU64::new(0));
    for w in 0..if sparse_rate > 0 { 16 } else { 0 } {
        let (s, sparse, job, stop) = (s.clone(), sparse.clone(), list[0].clone(), stop.clone());
        let (first, sent) = (per(0), sent.clone());
        besides.spawn(async move {
            let mut buf = sparse.frames[0].clone();
            let start = Instant::now();
            for i in (w..extra).step_by(16) {
                let due = start + Duration::from_nanos(i * 1_000_000_000 / sparse_rate);
                while !stop.load(Relaxed) && Instant::now() < due {
                    tokio::time::sleep_until(due.min(Instant::now() + Duration::from_millis(50)).into()).await;
                }
                if stop.load(Relaxed) {
                    send(&s, &job, (first + i) as u32, &[0; 2]).await;
                } else {
                    sent.fetch_add(1, Relaxed);
                    send(&s, &job, (first + i) as u32, sparse.frame(0, &mut buf)).await;
                }
            }
        });
    }
    ready.wait().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mem = (a.num("mem", 0) == 1).then(Memory::start);
    ready.wait().await;
    let c0 = cpu();
    let (mut lat, mut late, mut pairs) = (Vec::new(), Vec::new(), 0);
    while let Some(r) = set.join_next().await {
        let r = r.unwrap();
        lat.extend(r.0);
        late.extend(r.1);
        pairs += r.2;
    }
    let start = *start.get().unwrap();
    let took = start.elapsed().as_secs_f64();
    let used = cpu() - c0;
    stop.store(true, Relaxed);
    while let Some(r) = besides.join_next().await {
        r.unwrap();
    }
    s.idle().await;
    let all = start.elapsed().as_secs_f64();
    if let Some(f) = s.fatal() {
        println!("FAILED {f}");
    }
    let mem = mem.map_or(String::new(), Memory::end);
    let probe = probe.end().await;
    let m = s.metrics.snapshot();
    let want: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(j, id)| {
            let e = load.expect(per(j as u64));
            let n = if j == 0 { sent.load(Relaxed) * sparse.pairs(0) as u64 } else { 0 };
            (*id, e.0 + n, e.1 + n as i64)
        })
        .collect();
    if a.num("prefill", 0) > 0 {
        s.db.execute("DELETE FROM jobs WHERE id >= 1000000000").await.unwrap();
    }
    let keys: u64 = want.iter().map(|w| w.1).sum();
    let ok = check(&s, &want).await;
    println!(
        "secs={took:.3} sparse_reports={} end_secs={:.3} reports_per_s={:.0} mpairs_per_s={:.2} cpu_ns_per_pair={:.1} us={} late_us={} \
         hits={:.4} rows_per_key={:.3} back_rows={} front_rows={} tx={} repeats={} waits={} splits={} shrinks={} \
         cache_mib={:.1} bytes_per_key={:.1} longest_read_us={} longest_write_us={} probe_us={probe} {mem} check={ok}",
        sent.load(Relaxed),
        all - took,
        reports as f64 / took,
        pairs as f64 / took / 1e6,
        used.as_nanos() as f64 / pairs as f64,
        us(&mut lat),
        us(&mut late),
        m.hits as f64 / m.pairs.max(1) as f64,
        (m.back_rows + m.front_rows) as f64 / keys as f64,
        m.back_rows,
        m.front_rows,
        m.back_tx + m.front_tx,
        m.repeats,
        m.waits,
        m.splits,
        m.shrinks,
        s.pool.peak() as f64 / f64::from(1 << 20),
        s.pool.peak() as f64 / keys as f64,
        m.longest_read_ns / 1000,
        m.longest_write_ns / 1000,
    );
}

async fn ends(a: &Args) {
    let load = Arc::new(Load::by_name(a.get("load", "msg"), a));
    let (jobs, reports, spread) = (a.num("jobs", 1000), a.num("reports", 66), a.num("spread", 0));
    let mut c = config(a);
    c.slots = None;
    let s = fresh(c).await;
    prefill(&s, a.num("prefill", 0)).await;
    let specs = vec![JobSpec { tasks: reports as u32, maps: 1, payload: 0 }; jobs as usize];
    let ids = s.create(&specs).await.unwrap();
    let list: Vec<Arc<Job>> = ids.iter().map(|i| s.job(*i).unwrap()).collect();
    let mut set = tokio::task::JoinSet::new();
    for j in list.iter().cloned() {
        let (s, load) = (s.clone(), load.clone());
        set.spawn(async move {
            let mut buf = Vec::new();
            for t in 0..reports - 1 {
                let f = load.frame(t, &mut buf);
                send(&s, &j, t as u32, f).await;
                tokio::task::yield_now().await;
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.unwrap();
    }
    let before = s.metrics.snapshot();
    let probe = Probe::start(&connections(&s).await, a.num("probe", 400)).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let start = Instant::now();
    let mut last = tokio::task::JoinSet::new();
    for (i, j) in list.into_iter().enumerate() {
        let (s, load) = (s.clone(), load.clone());
        last.spawn(async move {
            let due = start + Duration::from_micros(i as u64 * spread * 1000 / jobs);
            tokio::time::sleep_until(due.into()).await;
            let mut buf = Vec::new();
            let t = Instant::now();
            send(&s, &j, reports as u32 - 1, load.frame(reports - 1, &mut buf)).await;
            while !j.state().is_over() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            t.elapsed().as_micros() as u32
        });
    }
    let mut lat = Vec::new();
    while let Some(r) = last.join_next().await {
        lat.push(r.unwrap());
    }
    let took = start.elapsed().as_secs_f64();
    let probe = probe.end().await;
    s.idle().await;
    let m = s.metrics.snapshot();
    let e = load.expect(reports);
    if a.num("prefill", 0) > 0 {
        s.db.execute("DELETE FROM jobs WHERE id >= 1000000000").await.unwrap();
    }
    let ok = check(&s, &ids.iter().map(|i| (*i, e.0, e.1)).collect::<Vec<_>>()).await;
    println!(
        "rows={} rows_before_the_end={} tx_before_the_end={} tx={} repeats={} all_ended_secs={took:.3} job_end_us={} \
         probe_us={probe} cache_mib={:.1} check={ok}",
        m.front_rows + m.back_rows,
        before.front_rows + before.back_rows,
        before.front_tx + before.back_tx,
        m.front_tx + m.back_tx,
        m.repeats,
        us(&mut lat),
        s.pool.peak() as f64 / f64::from(1 << 20),
    );
}

/// No cache: every report is a transaction of its own.
async fn direct(a: &Args) {
    let load = Arc::new(Load::by_name(a.get("load", "msg"), a));
    let (jobs, connections) = (a.num("jobs", 1000), a.num("connections", 64));
    let reports = a.num("reports", u64::MAX);
    let c = config(a);
    db::recreate(&c.database).await.unwrap();
    db::take_over(&c).await.unwrap();
    let p = MySqlPoolOptions::new()
        .max_connections(connections as u32)
        .min_connections(connections as u32)
        .connect_with(db::options(&c.database, c.database.port))
        .await
        .unwrap();
    let next = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let secs = Duration::from_secs(a.num("secs", 10));
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..connections {
        let (p, load, next) = (p.clone(), load.clone(), next.clone());
        set.spawn(async move {
            let (mut buf, mut lat, mut pairs, mut again) = (Vec::new(), Vec::new(), 0, 0u64);
            let mut sum = 0;
            loop {
                let r = next.fetch_add(1, Relaxed);
                if start.elapsed() > secs || r >= reports {
                    return (lat, pairs, again, sum);
                }
                let (job, task) = (r % jobs + 1, r / jobs);
                let t = Instant::now();
                let f = load.frame(task, &mut buf);
                let mut rows: Vec<(&[u8], i64)> =
                    decode(f, 1).unwrap()[0].items.iter().map(|i| pair(f, i.at)).collect();
                rows.sort_unstable();
                let mut sql = b"INSERT INTO unique_counts VALUES ".to_vec();
                for (i, (k, n)) in rows.iter().enumerate() {
                    let sep = if i == 0 { "" } else { "," };
                    sql.extend_from_slice(format!("{sep}({job},0,").as_bytes());
                    db::push_key(&mut sql, k);
                    sql.extend_from_slice(format!(",{job},{n})").as_bytes());
                }
                sql.extend_from_slice(b" ON DUPLICATE KEY UPDATE n = n + VALUES(n)");
                let sql = String::from_utf8(sql).unwrap();
                loop {
                    let mut x = p.begin().await.unwrap();
                    x.execute("SELECT session_id FROM storage_fence WHERE id = 0 LOCK IN SHARE MODE")
                        .await
                        .unwrap();
                    if x.execute(sqlx::raw_sql(&sql)).await.is_ok() && x.commit().await.is_ok() {
                        break;
                    }
                    again += 1;
                }
                pairs += rows.len();
                sum += rows.iter().map(|r| r.1).sum::<i64>();
                lat.push(t.elapsed().as_micros() as u32);
            }
        });
    }
    let (mut lat, mut pairs, mut again, mut sum) = (Vec::new(), 0, 0, 0);
    while let Some(r) = set.join_next().await {
        let r = r.unwrap();
        lat.extend(r.0);
        pairs += r.1;
        again += r.2;
        sum += r.3;
    }
    let took = start.elapsed().as_secs_f64();
    let have: Option<i64> =
        p.fetch_one("SELECT CAST(SUM(n) AS SIGNED) FROM unique_counts").await.unwrap().get(0);
    let ok = if have.unwrap_or(0) == sum { "OK" } else { "WRONG" };
    println!(
        "secs={took:.2} reports_per_s={:.0} mpairs_per_s={:.4} tx={} deadlocks={again} us={} check={ok}",
        lat.len() as f64 / took,
        pairs as f64 / took / 1e6,
        lat.len(),
        us(&mut lat)
    );
}

/// 1,000 small jobs and a hot one at fixed rates, beside sparse jobs that report as fast as they
/// can. The small jobs end one after the other during the run.
async fn mix(a: &Args) {
    let msg = Arc::new(Load::by_name(a.get("load", "msg"), a));
    let hot = Arc::new(Load::by_name("hot10000", a));
    let sparse = Arc::new(Load::by_name("sparse", a));
    let (secs, small_rate, hot_rate) = (a.num("secs", 10), a.num("small", 5000), a.num("hot", 100));
    let (n_sparse, reporters) = (a.num("sparse", 4), a.num("reporters", 64));
    let small_jobs = a.num("jobs", 1000);
    let mut c = config(a);
    let direct = c.database.clone();
    let pause = a.num("pause", 0);
    let mut g = None;
    if pause > 0 {
        let (port, x) = gate(c.database.port).await;
        c.database.port = port;
        g = Some(x);
    }
    let s = fresh(c).await;
    let per = small_rate * secs / small_jobs;
    let mut specs = vec![JobSpec { tasks: per as u32, maps: 1, payload: 0 }; small_jobs as usize];
    specs.push(JobSpec { tasks: (hot_rate * secs) as u32, maps: 1, payload: 2 });
    specs.extend(vec![JobSpec { tasks: 100_000, maps: 1, payload: 1 }; n_sparse as usize]);
    let ids = s.create(&specs).await.unwrap();
    let list: Vec<Arc<Job>> = ids.iter().map(|i| s.job(*i).unwrap()).collect();
    let plain = MySqlPoolOptions::new()
        .max_connections(8)
        .connect_with(db::options(&direct, direct.port))
        .await
        .unwrap();
    let probe = Probe::start(&plain, a.num("probe", 400)).await;
    let sparse_ids: Vec<u64> = ids[small_jobs as usize + 1..].to_vec();
    let mut background = tokio::task::JoinSet::new();
    if n_sparse > 0 {
        for _ in 0..reporters {
            let (s, sparse, hot) = (s.clone(), sparse.clone(), hot.clone());
            background.spawn(async move {
                let mut buf = sparse.frames[0].clone();
                loop {
                    let a = s.scheduler.next().await;
                    let mut other = Vec::new();
                    let f = match a.job.spec.payload {
                        1 => sparse.frame(0, &mut buf),
                        // A task that was put back.
                        2 => hot.frame(0, &mut other),
                        _ => panic!("a small job is slowed"),
                    };
                    if f.len() > s.config.inline_bytes && s.grant(&a, f.len()).await != GrantAnswer::Granted {
                        continue;
                    }
                    while s.report(&a, f, &[]).await == Answer::Busy {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                }
            });
        }
    }
    let ready = Arc::new(tokio::sync::Barrier::new(513));
    let next = Arc::new(AtomicU64::new(0));
    let total = per * small_jobs + hot_rate * secs;
    let every = total / (hot_rate * secs).max(1);
    let rate = total / secs;
    let begin = Arc::new(std::sync::OnceLock::new());
    let mut set = tokio::task::JoinSet::new();
    let shared = Arc::new(list.clone());
    for _ in 0..512 {
        let (s, msg, hot, list) = (s.clone(), msg.clone(), hot.clone(), shared.clone());
        let (ready, next, begin) = (ready.clone(), next.clone(), begin.clone());
        set.spawn(async move {
            let mut buf = hot.frames[0].clone();
            let (mut x, mut y) = (Vec::with_capacity(1 << 12), Vec::with_capacity(1 << 10));
            // Once when all have their buffers, once to begin.
            ready.wait().await;
            ready.wait().await;
            let start: Instant = *begin.get_or_init(Instant::now);
            loop {
                let r = next.fetch_add(1, Relaxed);
                if r >= total {
                    return (x, y);
                }
                let due = start + Duration::from_nanos(r * 1_000_000_000 / rate);
                tokio::time::sleep_until(due.into()).await;
                let h = r / every;
                if hot_rate > 0 && r % every == every - 1 && h < hot_rate * secs {
                    let f = hot.frame(0, &mut buf);
                    let t = Instant::now();
                    if try_send(&s, &list[small_jobs as usize], h as u32, f).await {
                        y.push(t.elapsed().as_micros() as u32);
                    }
                } else {
                    let i = r - h.min(hot_rate * secs);
                    // Ten waves of jobs that end one after the other.
                    let wave = small_jobs / 10 * per;
                    let (w, k) = (i / wave, i % wave);
                    let j = w * (small_jobs / 10) + k % (small_jobs / 10);
                    let task = k / (small_jobs / 10);
                    let t = Instant::now();
                    send(&s, &list[j as usize], task as u32, msg.frame(task, &mut Vec::new())).await;
                    x.push(t.elapsed().as_micros() as u32);
                }
            }
        });
    }
    ready.wait().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mem = (a.num("mem", 0) == 1).then(Memory::start);
    ready.wait().await;
    for j in &list[small_jobs as usize + 1..] {
        s.scheduler.push(j, 0..j.spec.tasks);
    }
    let t0 = Instant::now();
    if let Some(g) = g {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            g.send(Gate::Paused).unwrap();
            tokio::time::sleep(Duration::from_secs(pause)).await;
            g.send(Gate::Open).unwrap();
        });
    }
    let (mut x, mut y) = (Vec::new(), Vec::new());
    let most = Duration::from_secs(a.num("most", 100));
    while let Ok(Some(r)) = tokio::time::timeout_at((t0 + most).into(), set.join_next()).await {
        let r = r.unwrap();
        x.extend(r.0);
        y.extend(r.1);
    }
    let reported = t0.elapsed().as_secs_f64();
    while list[..=small_jobs as usize].iter().any(|j| !j.state().is_over()) {
        tokio::time::sleep(Duration::from_millis(1)).await;
        if t0.elapsed() > most {
            let left = |j: &&Arc<Job>| !j.state().is_over();
            let n = list[..small_jobs as usize].iter().filter(left).count();
            let open = list[small_jobs as usize].open.load(Relaxed);
            println!(
                "GAVE UP after {most:?}: {n} small jobs and {open} reports of the hot one left, \
                 small_us={} hot_us={} reported_secs={reported:.2} {:?}",
                us(&mut x), us(&mut y), s.metrics
            );
            return;
        }
    }
    let ended = t0.elapsed().as_secs_f64();
    let mem = mem.map_or(String::new(), Memory::end);
    let probe = probe.end().await;
    let m = s.metrics.snapshot();
    let early = |j: &Arc<Job>| j.core.wrote_early.load(Relaxed);
    let small_early = list[..small_jobs as usize].iter().filter(|j| early(j)).count();
    for id in &sparse_ids {
        s.stop_tree(*id, None).await.unwrap();
    }
    background.abort_all();
    while background.join_next().await.is_some() {}
    s.idle().await;
    s.clean().await;
    let mut want: Vec<_> = ids[..small_jobs as usize]
        .iter()
        .map(|i| (*i, msg.expect(per).0, msg.expect(per).1))
        .collect();
    let h = hot.expect(hot_rate * secs);
    want.push((ids[small_jobs as usize], h.0, h.1));
    let ok = check(&s, &want).await;
    println!(
        "small_us={} hot_us={} small_wrote_early={small_early} hot_wrote_early={} reported_secs={reported:.2} \
         ended_secs={ended:.2} evicted_rows={} sparse_reports={} put_back={} waits={} busy={} \
         longest_read_us={} longest_write_us={} cache_mib={:.1} probe_us={probe} {mem} check={ok}",
        us(&mut x),
        us(&mut y),
        early(&list[small_jobs as usize]),
        m.back_rows,
        m.reports.saturating_sub(total),
        m.put_back,
        m.waits,
        m.busy,
        m.longest_read_ns / 1000,
        m.longest_write_ns / 1000,
        s.pool.peak() as f64 / f64::from(1 << 20),
    );
}

/// Large hot jobs fill the cache. Then many small jobs come at once.
async fn arrive(a: &Args) {
    let msg = Arc::new(Load::by_name(a.get("load", "msg"), a));
    let hot = Arc::new(Load::by_name("hot10000", a));
    let (large, small) = (a.num("large", 20), a.num("jobs", 1000));
    let (secs, hot_rate, small_rate) = (a.num("secs", 4), a.num("hot", 200), a.num("small", 20_000));
    let mut c = config(a);
    c.slots = None;
    let s = fresh(c).await;
    let hot_reports = hot_rate * secs / large;
    // The large jobs may have nothing to report while the small ones come.
    let speed = if a.num("idle", 0) == 1 { 2 } else { 1 };
    let spec = JobSpec { tasks: hot_reports as u32 + 1, maps: 1, payload: 0 };
    let ids = s.create(&vec![spec; large as usize]).await.unwrap();
    let list: Vec<Arc<Job>> = ids.iter().map(|i| s.job(*i).unwrap()).collect();
    let probe = Probe::start(&connections(&s).await, a.num("probe", 400)).await;
    let start = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for (i, j) in list.iter().cloned().enumerate() {
        let (s, hot) = (s.clone(), hot.clone());
        set.spawn(async move {
            let (mut buf, mut lat) = (Vec::new(), Vec::new());
            for t in 0..hot_reports {
                let at = (t * large + i as u64) * 1_000_000 / hot_rate / speed;
                tokio::time::sleep_until((start + Duration::from_micros(at)).into()).await;
                let f = hot.frame(0, &mut buf);
                let x = Instant::now();
                send(&s, &j, t as u32, f).await;
                lat.push(x.elapsed().as_micros() as u32);
            }
            lat
        });
    }
    tokio::time::sleep_until((start + Duration::from_secs(secs) / 2).into()).await;
    let (before, used) = (s.metrics.snapshot(), s.pool.used());
    let per = small_rate * secs / 2 / small;
    let specs = vec![JobSpec { tasks: per as u32, maps: 1, payload: 0 }; small as usize];
    let small_ids = s.create(&specs).await.unwrap();
    let jobs: Vec<Arc<Job>> = small_ids.iter().map(|i| s.job(*i).unwrap()).collect();
    let begin = Instant::now() + Duration::from_millis(a.num("task", 30));
    let mut smalls = tokio::task::JoinSet::new();
    for (i, j) in jobs.iter().cloned().enumerate() {
        let (s, msg) = (s.clone(), msg.clone());
        smalls.spawn(async move {
            let mut lat = Vec::new();
            for t in 0..per {
                let at = (t * small + i as u64) * 1_000_000 / small_rate;
                tokio::time::sleep_until((begin + Duration::from_micros(at)).into()).await;
                let x = Instant::now();
                send(&s, &j, t as u32, msg.frame(t, &mut Vec::new())).await;
                lat.push(x.elapsed().as_micros() as u32);
            }
            lat
        });
    }
    let (mut x, mut y) = (Vec::new(), Vec::new());
    while let Some(r) = smalls.join_next().await {
        x.extend(r.unwrap());
    }
    while let Some(r) = set.join_next().await {
        y.extend(r.unwrap());
    }
    let early = jobs.iter().filter(|j| j.core.wrote_early.load(Relaxed)).count();
    let large_early = list.iter().filter(|j| j.core.wrote_early.load(Relaxed)).count();
    let reported = Instant::now();
    for j in &list {
        send(&s, j, hot_reports as u32, hot.frame(0, &mut Vec::new())).await;
    }
    s.idle().await;
    let probe = probe.end().await;
    let m = s.metrics.snapshot();
    let e = hot.expect(hot_reports + 1);
    let mut want: Vec<_> = ids.iter().map(|i| (*i, e.0, e.1)).collect();
    want.extend(small_ids.iter().map(|i| (*i, msg.expect(per).0, msg.expect(per).1)));
    let keys: u64 = want.iter().map(|w| w.1).sum();
    let ok = check(&s, &want).await;
    println!(
        "small_us={} hot_us={} small_wrote_early={early} large_wrote_early={large_early} filled_mib={:.1} \
         early_rows_before={} early_rows={} rows_per_key={:.3} end_secs={:.3} waits={} cache_mib={:.1} probe_us={probe} check={ok}",
        us(&mut x),
        us(&mut y),
        used as f64 / f64::from(1 << 20),
        before.back_rows,
        m.back_rows,
        (m.back_rows + m.front_rows) as f64 / keys as f64,
        reported.elapsed().as_secs_f64(),
        m.waits,
        s.pool.peak() as f64 / f64::from(1 << 20),
    );
}

/// Executors that also run the tasks, beside sparse jobs, with and without slots.
async fn slots(a: &Args) {
    let msg = Arc::new(Load::by_name(a.get("load", "msg"), a));
    let sparse = Arc::new(Load::by_name("sparse", a));
    let (secs, executors) = (a.num("secs", 20), a.num("executors", 1024));
    let (n_sparse, first) = (a.num("sparse", 4), a.num("first", 0));
    let mut c = config(a);
    c.slots = match a.get("slots", "32") {
        "none" => None,
        n => Some(n.parse().unwrap()),
    };
    let s = fresh(c).await;
    let n = a.num("jobs", 1000);
    let mut specs = vec![JobSpec { tasks: 100_000, maps: 1, payload: 0 }; n as usize];
    specs.extend(vec![JobSpec { tasks: 100_000, maps: 1, payload: 1 }; n_sparse as usize]);
    let ids = s.create(&specs).await.unwrap();
    let list: Vec<Arc<Job>> = ids.iter().map(|i| s.job(*i).unwrap()).collect();
    let done: Arc<[AtomicU64; 2]> = Arc::default();
    let mut set = tokio::task::JoinSet::new();
    let task_time = Duration::from_millis(a.num("task", 300));
    for i in 0..executors {
        let (s, msg, sparse, done) = (s.clone(), msg.clone(), sparse.clone(), done.clone());
        set.spawn(async move {
            let mut buf = Vec::new();
            tokio::time::sleep(task_time * i as u32 / executors as u32).await;
            loop {
                let a = s.scheduler.next().await;
                tokio::time::sleep(task_time).await;
                let kind = a.job.spec.payload as usize;
                let mut none = Vec::new();
                let f = if kind == 1 { sparse.frame(0, &mut buf) } else { msg.frame(u64::from(a.task), &mut none) };
                if f.len() > s.config.inline_bytes && s.grant(&a, f.len()).await != GrantAnswer::Granted {
                    continue;
                }
                loop {
                    match s.report(&a, f, &[]).await {
                        Answer::Busy => tokio::time::sleep(Duration::from_millis(1)).await,
                        Answer::Accepted => {
                            done[kind].fetch_add(1, Relaxed);
                            break;
                        }
                        _ => break,
                    }
                }
            }
        });
    }
    for j in &list[n as usize..] {
        s.scheduler.push(j, 0..j.spec.tasks);
    }
    tokio::time::sleep(Duration::from_secs(first)).await;
    for j in &list[..n as usize] {
        s.scheduler.push(j, 0..j.spec.tasks);
    }
    let mut out = Vec::new();
    let mut last = done[0].load(Relaxed);
    for _ in 0..4 {
        let t = Instant::now();
        tokio::time::sleep(Duration::from_millis(secs * 250)).await;
        let now = done[0].load(Relaxed);
        out.push(format!("{:.0}", (now - last) as f64 / t.elapsed().as_secs_f64()));
        last = now;
    }
    set.abort_all();
    let m = s.metrics.snapshot();
    let early = list[..n as usize].iter().filter(|j| j.core.wrote_early.load(Relaxed)).count();
    println!(
        "small_tasks_per_s={} possible={:.0} sparse_tasks={} put_back={} small_wrote_early={early} evicted_rows={} waits={} slowed={} limited={} cache_mib={:.1}",
        out.join("/"),
        executors as f64 / task_time.as_secs_f64(),
        done[1].load(Relaxed),
        m.put_back,
        m.back_rows,
        m.waits,
        list[n as usize..].iter().filter(|j| j.is_slowed()).count(),
        list[n as usize..].iter().filter(|j| j.core.is_limited()).count(),
        s.pool.peak() as f64 / f64::from(1 << 20)
    );
}

fn main() {
    let mut it = std::env::args().skip(1);
    let run = it.next().unwrap_or_default();
    let a = Args(
        it.map(|x| x.split_once('=').map(|(k, v)| (k.into(), v.into())).expect(USAGE)).collect(),
    );
    if a.num("mem", 0) == 1 {
        alloc::enable();
    }
    let threads = a.num("threads", 16) as usize;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .enable_all()
        .build()
        .unwrap();
    let mut given: Vec<_> = a.0.iter().map(|(k, v)| format!("{k}={v}")).collect();
    given.sort();
    print!("{run} {} | ", given.join(" "));
    rt.block_on(async {
        match run.as_str() {
            "apply" => apply(&a).await,
            "ends" => ends(&a).await,
            "direct" => direct(&a).await,
            "mix" => mix(&a).await,
            "slots" => slots(&a).await,
            "arrive" => arrive(&a).await,
            _ => println!("{USAGE}"),
        }
    });
    rt.shutdown_background();
}
