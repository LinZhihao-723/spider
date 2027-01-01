//! A real scheduler and real execution managers with real task executors, whose connections to the
//! storage service and to the scheduler lead through proxies that break them.

use std::path::Path;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use serde_json::json;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::process::Child;
use tokio::process::Command;
use tokio::sync::Notify;
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::driver::Link;
use crate::plan::Plan;
use crate::service::HOST;
use crate::service::Life;
use crate::service::free_port;
use crate::storage_kills::tight;
use crate::world::JobSpec;
use crate::world::Random;
use crate::world::Shape;
use crate::world::World;
use crate::world::mix;
use crate::world::random_outcome;

/// A report has more bytes than this, and no other request to the storage service has.
const REPORT: usize = 12 << 10;

/// What happens to a report, in percent.
#[derive(Clone, Copy)]
pub struct Cluster {
    pub num_managers: u64,

    /// Execution managers beside those that take only control tasks.
    pub num_control_only: u64,

    /// The execution manager gets a `SIGKILL` while it sends the report.
    pub killed: u64,

    /// The execution manager gets a `SIGKILL` after it sent the report, before the answer.
    pub killed_before_answer: u64,

    /// The connection breaks within the report.
    pub broken: u64,

    /// The storage service answers, and then the connection breaks before the answer passes.
    pub answer_lost: u64,

    /// The scheduler assigns a task, and then the connection breaks before the answer passes. This
    /// is for each assignment, not for each report.
    pub assignment_lost: u64,
}

#[derive(Debug, Default)]
pub struct Counts {
    pub reports: AtomicU64,
    pub killed: AtomicU64,
    pub killed_before_answer: AtomicU64,
    pub broken: AtomicU64,
    pub answer_lost: AtomicU64,
    pub assignments_lost: AtomicU64,

    /// Execution managers that ended by themselves, for example as they lost the storage service.
    pub ended: AtomicU64,
    pub schedulers_ended: AtomicU64,

    /// Reports that an execution manager sent again, and those that were stale then.
    pub repeated: AtomicU64,
    pub stale_after_repeat: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fate {
    None,
    Killed,
    KilledBeforeAnswer,
    Broken,
    AnswerLost,
}

fn binary(name: &str) -> PathBuf {
    std::env::var_os("SPIDER_CRASH_BIN_DIR").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/release")
                .join(name)
        },
        |dir| PathBuf::from(dir).join(name),
    )
}

fn spawn(name: &str, dir: &Path, number: &str, config: &serde_json::Value) -> (Child, PathBuf) {
    let path = dir.join(format!("{name}-{number}.yaml"));
    std::fs::write(&path, config.to_string()).unwrap();
    let log = dir.join(format!("{name}-{number}.log"));
    let child = Command::new(binary(name))
        .arg("--config")
        .arg(path)
        .env("RUST_LOG", "info")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    (child, log)
}

impl Cluster {
    /// Keeps the scheduler and the execution managers running until it is aborted.
    pub async fn run(
        self,
        world: Arc<World>,
        links: watch::Receiver<Option<Link>>,
        dir: PathBuf,
        counts: Arc<Counts>,
    ) {
        let scheduler_port = free_port();
        let mut set = JoinSet::new();
        set.spawn(run_scheduler(
            scheduler_port,
            world.clone(),
            links.clone(),
            dir.clone(),
            counts.clone(),
        ));
        for number in 0..self.num_managers + self.num_control_only {
            set.spawn(self.run_manager(
                number,
                scheduler_port,
                world.clone(),
                links.clone(),
                dir.clone(),
                counts.clone(),
            ));
        }
        if let Some(result) = set.join_next().await {
            world.violated(format!("a part of the cluster ended: {result:?}"));
        }
        std::future::pending().await
    }

    async fn run_manager(
        self,
        number: u64,
        scheduler_port: u16,
        world: Arc<World>,
        mut links: watch::Receiver<Option<Link>>,
        dir: PathBuf,
        counts: Arc<Counts>,
    ) {
        for life in 0.. {
            let _ = links.wait_for(Option::is_some).await;
            let listener = TcpListener::bind((HOST, 0)).await.unwrap();
            let scheduler_listener = TcpListener::bind((HOST, 0)).await.unwrap();
            let killed = Arc::new(Notify::new());
            let proxy = Proxy {
                cluster: self,
                random: Random(mix(number << 32 ^ life)),
                world: world.clone(),
                links: links.clone(),
                counts: counts.clone(),
                killed: killed.clone(),
            };
            let config = json!({
                "connection_pool_size": 1,
                "is_control_only": number >= self.num_managers,
                "liveness": {
                    "scheduler_heartbeat_interval_sec": 1,
                    "storage_heartbeat_interval_sec": 1,
                },
                "scheduler": {
                    "host": HOST,
                    "port": scheduler_listener.local_addr().unwrap().port(),
                },
                "scheduler_poll_wait_ms": 200,
                "storage": {"host": HOST, "port": listener.local_addr().unwrap().port()},
                "task_executor": {
                    "bin_path": std::env::var("SPIDER_TASK_EXECUTOR_BIN").unwrap(),
                    "num_executors": test_utils::num_executors(),
                    "package_dir": std::env::var("SPIDER_TDL_PACKAGE_DIR").unwrap(),
                },
            });
            let mut proxy = JoinSet::from_iter([proxy.run(listener)]);
            proxy.spawn(pass_to_scheduler(
                scheduler_listener,
                scheduler_port,
                self.assignment_lost,
                Random(mix(number << 32 ^ life ^ 1 << 63)),
                counts.clone(),
            ));
            let (mut child, log) = spawn(
                "spider-execution-manager",
                &dir,
                &format!("{number}-{life}"),
                &config,
            );
            tokio::select! {
                () = killed.notified() => child.kill().await.unwrap(),
                _ = child.wait() => {
                    counts.ended.fetch_add(1, SeqCst);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                () = count_repeats(&log, &counts) => {}
            }
            proxy.shutdown().await;
        }
    }
}

/// The way of one execution manager to the scheduler, which loses `lost` percent of the assignments
/// together with their connection.
async fn pass_to_scheduler(
    listener: TcpListener,
    port: u16,
    lost: u64,
    mut random: Random,
    counts: Arc<Counts>,
) {
    const DATA: u8 = 0;

    /// An answer with a task is longer than this, all others are shorter.
    const MIN_ASSIGNMENT: usize = 10;

    let mut set = JoinSet::new();
    while let Ok((client, _)) = listener.accept().await {
        let (mut random, counts) = (Random(random.next()), counts.clone());
        set.spawn(async move {
            let Ok(server) = TcpStream::connect((HOST, port)).await else {
                return;
            };
            let _ = (client.set_nodelay(true), server.set_nodelay(true));
            let (mut from_client, mut to_client) = client.into_split();
            let (mut from_server, mut to_server) = server.into_split();
            let answers = async {
                loop {
                    let mut header = [0; 9];
                    if from_server.read_exact(&mut header).await.is_err() {
                        return;
                    }
                    let size = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
                    let mut payload = vec![0; size];
                    if from_server.read_exact(&mut payload).await.is_err() {
                        return;
                    }
                    if header[3] == DATA && size > MIN_ASSIGNMENT && random.below(100) < lost {
                        counts.assignments_lost.fetch_add(1, SeqCst);
                        return;
                    }
                    if to_client.write_all(&header).await.is_err()
                        || to_client.write_all(&payload).await.is_err()
                    {
                        return;
                    }
                }
            };
            tokio::select! {
                _ = tokio::io::copy(&mut from_client, &mut to_server) => {}
                () = answers => {}
            }
        });
    }
}

/// Follows the log of an execution manager.
async fn count_repeats(log: &Path, counts: &Counts) {
    let mut file = tokio::fs::File::open(log).await.unwrap();
    let mut text = Vec::new();
    loop {
        file.read_to_end(&mut text).await.unwrap();
        let end = text
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map_or(0, |at| at + 1);
        for line in String::from_utf8_lossy(&text[..end]).lines() {
            if line.contains("Repeating it.") {
                counts.repeated.fetch_add(1, SeqCst);
            }
            if line.contains("The repeated report is stale") {
                counts.stale_after_repeat.fetch_add(1, SeqCst);
            }
        }
        text.drain(..end);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn run_scheduler(
    port: u16,
    world: Arc<World>,
    mut links: watch::Receiver<Option<Link>>,
    dir: PathBuf,
    counts: Arc<Counts>,
) {
    let listener = TcpListener::bind((HOST, 0)).await.unwrap();
    let config = json!({
        "connection_pool_size": 2,
        "host": HOST,
        "port": port,
        "runtime": {
            "advertised_endpoint": {"host": HOST, "port": port},
            "em_registry": {"dead_em_cutoff_sec": 4, "liveness_tracking_interval_ms": 500},
            "scheduler": scheduler_policy(),
        },
        "storage_endpoint": {"host": HOST, "port": listener.local_addr().unwrap().port()},
    });
    let mut proxy = JoinSet::new();
    let plain_links = links.clone();
    proxy.spawn(async move {
        let mut set = JoinSet::new();
        while let Ok((mut client, _)) = listener.accept().await {
            let port = plain_links.borrow().as_ref().map(|link| link.port);
            set.spawn(async move {
                if let Some(port) = port
                    && let Ok(mut server) = TcpStream::connect((HOST, port)).await
                {
                    let _ = tokio::io::copy_bidirectional(&mut client, &mut server).await;
                }
            });
        }
    });
    for life in 0.. {
        let _ = links.wait_for(Option::is_some).await;
        let (mut child, _) = spawn("spider-scheduler", &dir, &life.to_string(), &config);
        if child.wait().await.unwrap().success() {
            world.violated("the scheduler ended by itself with success".to_owned());
        }
        counts.schedulers_ended.fetch_add(1, SeqCst);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// # Returns
///
/// The policy that `POLICY` names, or `adaptive_round_robin`, with its configuration.
fn scheduler_policy() -> serde_json::Value {
    let policy = std::env::var("POLICY").unwrap_or_else(|_| "adaptive_round_robin".to_owned());
    let config = if policy == "adaptive_round_robin" {
        json!({"active_job_list_capacity": 1024, "storage_poll_timeout_ms": 1000})
    } else {
        json!({
            "active_job_queue_capacity": 16,
            "cleanup_ready_task_capacity": 256,
            "commit_ready_task_capacity": 256,
            "dispatch_queue_capacity": 16,
            "finalizing_job_expiration_timeout_sec": 300,
            "ready_task_capacity": 1_048_576,
            "storage_poll_timeout_ms": 10,
            "tick_interval_ms": 5,
        })
    };
    json!({"policy": policy, "config": config})
}

/// The way of one execution manager to the storage service.
struct Proxy {
    cluster: Cluster,
    random: Random,
    world: Arc<World>,
    links: watch::Receiver<Option<Link>>,
    counts: Arc<Counts>,

    /// Told when the execution manager has to be killed.
    killed: Arc<Notify>,
}

impl Proxy {
    async fn run(mut self, listener: TcpListener) {
        let mut set = JoinSet::new();
        while let Ok((client, _)) = listener.accept().await {
            let port = self.links.borrow().as_ref().map(|link| link.port);
            let Some(port) = port else {
                continue;
            };
            set.spawn(pass(
                client,
                port,
                self.cluster,
                Random(self.random.next()),
                self.world.clone(),
                self.counts.clone(),
                self.killed.clone(),
            ));
        }
    }
}

/// Passes one connection on until it ends or a fault is due.
async fn pass(
    client: TcpStream,
    port: u16,
    cluster: Cluster,
    mut random: Random,
    world: Arc<World>,
    counts: Arc<Counts>,
    killed: Arc<Notify>,
) {
    let Ok(server) = TcpStream::connect((HOST, port)).await else {
        return;
    };
    let _ = (client.set_nodelay(true), server.set_nodelay(true));
    let (mut from_client, mut to_client) = client.into_split();
    let (mut from_server, mut to_server) = server.into_split();
    // Whether the next answer must not pass, and whether an answer has passed since the last
    // report began.
    let loses_answer = AtomicBool::new(false);
    let kills_at_answer = AtomicBool::new(false);
    let is_answered = AtomicBool::new(true);

    let requests = async {
        let mut buffer = vec![0; 16 << 10];
        let mut size = 0;
        let mut fate = (Fate::None, 0);
        loop {
            let Ok(num_bytes) = from_client.read(&mut buffer).await else {
                return;
            };
            if num_bytes == 0 {
                return;
            }
            if is_answered.swap(false, SeqCst) {
                (size, fate) = (0, (Fate::None, 0));
            }
            let was_report = size > REPORT;
            size += num_bytes;
            if size > REPORT && !was_report {
                counts.reports.fetch_add(1, SeqCst);
                world.moved();
                let mut chance = random.below(100);
                fate.1 = REPORT + random.below(200 << 10) as usize;
                for (percent, kind) in [
                    (cluster.killed, Fate::Killed),
                    (cluster.killed_before_answer, Fate::KilledBeforeAnswer),
                    (cluster.broken, Fate::Broken),
                    (cluster.answer_lost, Fate::AnswerLost),
                ] {
                    if chance < percent {
                        fate.0 = kind;
                        break;
                    }
                    chance -= percent;
                }
                match fate.0 {
                    Fate::AnswerLost => loses_answer.store(true, SeqCst),
                    Fate::KilledBeforeAnswer => kills_at_answer.store(true, SeqCst),
                    _ => {}
                }
            }
            if size > REPORT && size >= fate.1 {
                match fate.0 {
                    Fate::Killed => {
                        counts.killed.fetch_add(1, SeqCst);
                        killed.notify_one();
                        std::future::pending::<()>().await;
                    }
                    Fate::Broken => {
                        counts.broken.fetch_add(1, SeqCst);
                        return;
                    }
                    _ => {}
                }
            }
            if to_server.write_all(&buffer[..num_bytes]).await.is_err() {
                return;
            }
        }
    };
    let answers = async {
        const HEADERS: u8 = 1;

        loop {
            // An HTTP/2 frame: its length, type, flags and stream.
            let mut header = [0; 9];
            if from_server.read_exact(&mut header).await.is_err() {
                return;
            }
            let size = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
            let mut payload = vec![0; size];
            if from_server.read_exact(&mut payload).await.is_err() {
                return;
            }
            if header[3] == HEADERS {
                if loses_answer.load(SeqCst) {
                    counts.answer_lost.fetch_add(1, SeqCst);
                    return;
                }
                if kills_at_answer.load(SeqCst) {
                    counts.killed_before_answer.fetch_add(1, SeqCst);
                    killed.notify_one();
                    std::future::pending::<()>().await;
                }
                is_answered.store(true, SeqCst);
            }
            if to_client.write_all(&header).await.is_err()
                || to_client.write_all(&payload).await.is_err()
            {
                return;
            }
        }
    };
    tokio::select! {
        () = requests => {}
        () = answers => {}
    }
}

fn jobs(seed: u64, num_jobs: u64) -> Vec<JobSpec> {
    let mut random = Random(mix(seed));
    (0..num_jobs)
        .map(|number| {
            let (num_keys, key_size) =
                [(300, 60), (2000, 100), (9000, 100)][random.below(3) as usize];
            let num_tasks = 2 + random.below(8) as usize;
            let job = JobSpec::of(
                seed * 100 + number,
                num_tasks,
                &[Shape::Generated(num_keys, key_size)],
            );
            if number % 2 == 0 {
                job
            } else {
                job.with_results(|| random_outcome(&mut random))
            }
        })
        .collect()
}

async fn run_all(name: &str, cluster: Cluster, has_kills: bool) {
    let Some(port) = crate::db_port() else {
        return;
    };
    let mut set = JoinSet::new();
    let seed = crate::number("SEED", 700);
    for seed in seed..seed + crate::number("SEEDS", 4) {
        let name = format!("{name}_{seed}");
        set.spawn(async move {
            let mut random = Random(mix(seed));
            let mut plan = Plan::new(&name, port, seed, jobs(seed, 12)).await;
            // Reports of 1 MB have to fit.
            plan.setup.memory_limit_mib = 32;
            plan.setup.settings = tight(&mut random);
            plan.cluster = Some(cluster);
            if has_kills {
                plan.lives = (0..4)
                    .map(|number| {
                        let ms = 1000 + random.below(4000);
                        match number % 2 {
                            0 => Life::killed_after(ms),
                            _ => Life::killed_at("any", 200 + random.below(3000)),
                        }
                    })
                    .collect();
            }
            (seed, plan.run().await)
        });
    }
    let mut failures = Vec::new();
    while let Some(result) = set.join_next().await {
        match result.unwrap() {
            (seed, Ok(outcome)) => println!(
                "seed {seed}: storage killed at {:?}, {:?}, {}",
                outcome.kills, outcome.trouble, outcome.summary
            ),
            (seed, Err(error)) => failures.push(format!("seed {seed}: {error}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own, the binaries and `integration-test-tasks`"]
async fn execution_managers_are_killed_with_a_report_on_its_way() {
    let cluster = Cluster {
        num_managers: 4,
        num_control_only: 2,
        killed: 15,
        killed_before_answer: 15,
        broken: 0,
        answer_lost: 0,
        assignment_lost: 0,
    };
    run_all("managers", cluster, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own, the binaries and `integration-test-tasks`"]
async fn connections_break_before_the_answer() {
    let cluster = Cluster {
        num_managers: 4,
        num_control_only: 2,
        killed: 0,
        killed_before_answer: 0,
        broken: 15,
        answer_lost: 30,
        assignment_lost: 0,
    };
    run_all("answers", cluster, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own, the binaries and `integration-test-tasks`"]
async fn everything_is_killed_at_once() {
    let cluster = Cluster {
        num_managers: 4,
        num_control_only: 2,
        killed: 5,
        killed_before_answer: 5,
        broken: 5,
        answer_lost: 10,
        assignment_lost: 10,
    };
    run_all("everything", cluster, true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "requires a MariaDB of its own, the binaries and `integration-test-tasks`"]
async fn connections_to_the_scheduler_break_with_a_task_on_its_way() {
    let cluster = Cluster {
        num_managers: 4,
        num_control_only: 2,
        killed: 0,
        killed_before_answer: 0,
        broken: 0,
        answer_lost: 0,
        assignment_lost: 20,
    };
    run_all("assignments", cluster, false).await;
}
