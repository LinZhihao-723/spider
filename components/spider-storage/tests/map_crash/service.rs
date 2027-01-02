//! The storage service as a process of its own, on a database of its own.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::process::Stdio;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU16;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;
use std::time::Instant;

use serde_json::json;
use sqlx::MySqlPool;
use sqlx::mysql::MySqlConnectOptions;
use sqlx::mysql::MySqlPoolOptions;
use tokio::net::TcpStream;
use tokio::process::Child;
use tokio::process::Command;

pub const HOST: &str = "127.0.0.1";

/// A database that is dropped only if its test passes.
#[derive(Clone)]
pub struct TestDb {
    pub name: String,
    pub pool: MySqlPool,
}

fn password() -> String {
    std::env::var("SPIDER_CRASH_DB_ROOT_PASSWORD").unwrap_or_else(|_| "spider-password".to_owned())
}

impl TestDb {
    /// Creates an empty database on the server at `port`.
    pub async fn create(name: &str, port: u16) -> Self {
        let options = MySqlConnectOptions::new()
            .host(HOST)
            .port(port)
            .username("root")
            .password(&password());
        let admin = MySqlPoolOptions::new()
            .max_connections(1)
            .connect_with(options.clone())
            .await
            .expect("the database should be up");
        let name = format!("crash_{name}");
        sqlx::raw_sql(&format!("DROP DATABASE IF EXISTS `{name}`; CREATE DATABASE `{name}`"))
            .execute(&admin)
            .await
            .unwrap();
        admin.close().await;
        let pool = MySqlPoolOptions::new()
            .max_connections(4)
            .acquire_timeout(Duration::from_secs(10))
            .connect_lazy_with(options.database(&name));
        Self { name, pool }
    }

    pub async fn drop(self) {
        sqlx::raw_sql(&format!("DROP DATABASE `{}`", self.name))
            .execute(&self.pool)
            .await
            .unwrap();
        self.pool.close().await;
    }
}

/// How the service is started in all lives of a test.
#[derive(Clone)]
pub struct Setup {
    pub db: TestDb,

    /// Where the service finds the database, for a proxy between them.
    pub db_port: u16,
    pub memory_limit_mib: usize,

    /// Settings of the map aggregator as in `SPIDER_TEST_MAP_AGGREGATOR`.
    pub settings: String,

    /// Whether the tasks of new jobs are published before the jobs are stored.
    pub early_publication: bool,
    pub dir: PathBuf,
}

/// One life of the service, and what ends it.
#[derive(Clone, Default, Debug)]
pub struct Life {
    /// As in `SPIDER_TEST_FAULTS`.
    pub faults: String,

    /// As in `SPIDER_TEST_DELAYS`.
    pub delays: String,

    /// More settings, as in [`Setup::settings`].
    pub settings: String,

    /// When a `SIGKILL` comes from outside, from the start of the process on.
    pub kill_after: Option<Duration>,
}

impl Life {
    pub fn killed_at(step: &str, num_hits: u64) -> Self {
        Self {
            faults: format!("kill={step}#{num_hits}"),
            ..Self::default()
        }
    }

    pub fn killed_after(ms: u64) -> Self {
        Self {
            kill_after: Some(Duration::from_millis(ms)),
            ..Self::default()
        }
    }
}

pub struct Server {
    pub child: Child,
    pub port: u16,
    pub log: PathBuf,
    pub start: Instant,
}

/// Every process that runs tests takes a block of ports of its own, so that tests which run side by
/// side never send reports to each other's services.
///
/// # Returns
///
/// A free port outside of the range that connections take theirs from.
pub fn free_port() -> u16 {
    const FIRST_PORT: u16 = 10_000;
    const NUM_BLOCKS: u16 = 55;
    const BLOCK_SIZE: u16 = 400;
    static BLOCK: OnceLock<TcpListener> = OnceLock::new();
    static NEXT: AtomicU16 = AtomicU16::new(0);

    let block = BLOCK.get_or_init(|| {
        let first = (std::process::id() % u32::from(NUM_BLOCKS)) as u16;
        (first..first + NUM_BLOCKS)
            .map(|number| number % NUM_BLOCKS)
            .find_map(|number| TcpListener::bind((HOST, FIRST_PORT + number * BLOCK_SIZE)).ok())
            .expect("a block of ports should be free")
    });
    let base = block.local_addr().unwrap().port() + 1;
    loop {
        let port = base + NEXT.fetch_add(1, SeqCst) % (BLOCK_SIZE - 1);
        if TcpListener::bind((HOST, port)).is_ok() {
            return port;
        }
    }
}

impl Server {
    pub fn spawn(setup: &Setup, life: &Life, number: usize) -> Self {
        let port = free_port();
        let config = json!({
            "host": HOST,
            "port": port,
            "runtime": {
                "db": {
                    "host": HOST,
                    "port": setup.db_port,
                    "name": setup.db.name,
                    "max_connections": 8,
                    "credentials": {"username": "root", "password": password()},
                },
                "job_creation": {"early_publication": setup.early_publication},
                "map_aggregator": {"memory_limit_mib": setup.memory_limit_mib},
                "task_instance_pool": {"execution_manager_stale_cutoff_sec": 4, "gc_interval_sec": 1},
            },
        });
        let config_path = setup.dir.join(format!("storage-{number}.yaml"));
        std::fs::write(&config_path, config.to_string()).unwrap();
        let log = setup.dir.join(format!("storage-{number}.log"));
        let child = Command::new(env!("CARGO_BIN_EXE_spider-storage"))
            .arg("--config")
            .arg(config_path)
            .env("RUST_LOG", std::env::var("SPIDER_CRASH_LOG").unwrap_or_else(|_| "warn".to_owned()))
            .env("SPIDER_TEST_FAULTS", &life.faults)
            .env("SPIDER_TEST_DELAYS", &life.delays)
            .env(
                "SPIDER_TEST_MAP_AGGREGATOR",
                format!("{};{}", setup.settings, life.settings),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        Self {
            child,
            port,
            log,
            start: Instant::now(),
        }
    }

    /// Waits until the service takes connections.
    pub async fn accepts(port: u16) {
        while TcpStream::connect((HOST, port)).await.is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    pub fn signal(&self, name: &str) {
        let pid = self.child.id().expect("the process should run");
        signal(pid, name);
    }

    pub fn is_stopped(&self) -> bool {
        self.child.id().is_some_and(|pid| {
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .is_ok_and(|stat| stat.rsplit(") ").next().is_some_and(|rest| rest.starts_with('T')))
        })
    }

    /// The step at which the process killed or stopped itself.
    pub fn fault(&self) -> Option<String> {
        let log = std::fs::read(&self.log).unwrap_or_default();
        String::from_utf8_lossy(&log)
            .lines()
            .find_map(|line| line.split_once("fault: signal ").map(|(_, rest)| rest.to_owned()))
            .and_then(|rest| rest.split_once(" at ").map(|(_, step)| step.to_owned()))
    }

    fn all_errors(&self) -> Vec<String> {
        let log = std::fs::read(&self.log).unwrap_or_default();
        String::from_utf8_lossy(&log)
            .lines()
            .filter(|line| line.contains("\"ERROR\"") || line.contains("panicked"))
            .map(|line| line.chars().take(400).collect())
            .collect()
    }

    /// The errors that the process logged last.
    pub fn errors(&self) -> String {
        let errors = self.all_errors();
        errors[errors.len().saturating_sub(4)..].join("\n")
    }

    /// Whether the process ended because a new service took over. That one ends the open
    /// transactions of the old one by killing their connections.
    pub fn is_fenced_off(&self) -> bool {
        self.all_errors().iter().any(|error| {
            error.contains("newer") || error.contains("error communicating with database")
        })
    }
}

pub fn signal(pid: u32, name: &str) {
    let status = std::process::Command::new("kill")
        .args([&format!("-{name}"), &pid.to_string()])
        .status()
        .unwrap();
    assert!(status.success());
}

pub fn is_killed(status: ExitStatus) -> bool {
    std::os::unix::process::ExitStatusExt::signal(&status) == Some(9)
}
