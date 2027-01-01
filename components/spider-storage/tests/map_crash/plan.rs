//! One test: jobs, the lives of the service in which they run, and the check in the end.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;
use std::time::Instant;

use tokio::sync::watch;

use crate::cluster::Cluster;
use crate::cluster::Counts;
use crate::driver::Driver;
use crate::driver::Link;
use crate::driver::Trouble;
use crate::driver::check_answers;
use crate::driver::check_results;
use crate::service::Life;
use crate::service::Server;
use crate::service::Setup;
use crate::service::TestDb;
use crate::service::is_killed;
use crate::world::JobSpec;
use crate::world::World;

/// The longest time in which nothing may happen.
const HANG: Duration = Duration::from_secs(60);

/// How long a life that isn't the last one goes on once all jobs have ended.
const AFTER_THE_JOBS: Duration = Duration::from_secs(1);

/// The longest time that a life may take.
const TOO_LONG: Duration = Duration::from_secs(500);

pub struct Plan {
    pub setup: Setup,
    pub jobs: Vec<JobSpec>,
    pub trouble: Trouble,

    /// The lives before the last one, which lasts until all jobs have ended.
    pub lives: Vec<Life>,
    pub last: Life,

    /// Whether the service may end by itself, since its database fails.
    pub may_fail: bool,
    pub looks_late: bool,

    /// Real execution managers with a real scheduler instead of the workers.
    pub cluster: Option<Cluster>,
    pub num_workers: u64,
    pub seed: u64,
}

#[derive(Debug, Default)]
pub struct Outcome {
    /// The steps at which the service was killed, or `outside`.
    pub kills: Vec<String>,
    pub num_failures: usize,
    pub trouble: Arc<Counts>,
    pub summary: String,

    /// How often a task got the right stage result.
    pub num_stage_results: u64,
}

/// # Returns
///
/// An empty directory for the files of the test `name`.
pub fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("SPIDER_CRASH_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
    let dir = base.join(format!("spider-crash-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

impl Plan {
    pub async fn new(name: &str, db_port: u16, seed: u64, jobs: Vec<JobSpec>) -> Self {
        Self {
            setup: Setup {
                db: TestDb::create(name, db_port).await,
                db_port,
                memory_limit_mib: 8,
                settings: String::new(),
                early_publication: crate::is_early(),
                dir: dir(name),
            },
            jobs,
            trouble: crate::driver::ALL,
            lives: Vec::new(),
            last: Life::default(),
            may_fail: false,
            looks_late: false,
            cluster: None,
            num_workers: 24,
            seed,
        }
    }

    /// Runs the plan, and removes its database and files if everything is right.
    pub async fn run(self) -> Result<Outcome, String> {
        let setup = self.setup.clone();
        let result = self.try_run().await;
        if result.is_ok() {
            setup.db.drop().await;
            let _ = std::fs::remove_dir_all(setup.dir);
            return result;
        }
        result.map_err(|error| {
            format!("{error}\n(database {}, files {})", setup.db.name, setup.dir.display())
        })
    }

    async fn try_run(self) -> Result<Outcome, String> {
        let world = Arc::new(World::new(
            self.jobs,
            self.setup.db.pool.clone(),
            self.looks_late,
        ));
        let (links, receiver) = watch::channel(None);
        let driver = Driver {
            world: world.clone(),
            links: receiver,
            trouble: self.trouble,
            is_lenient: self.may_fail,
            submits_at_once: self.setup.early_publication,
            num_workers: if self.cluster.is_some() { 0 } else { self.num_workers },
            seed: self.seed,
        };
        let mut driver = tokio::task::JoinSet::from_iter([driver.run(true)]);
        let trouble = Arc::new(Counts::default());
        if let Some(cluster) = self.cluster {
            let (dir, trouble) = (self.setup.dir.clone(), trouble.clone());
            driver.spawn(cluster.run(world.clone(), links.subscribe(), dir, trouble));
        }
        driver.spawn(watch_world(world.clone()));

        let mut outcome = Outcome::default();
        let mut lives = self.lives.into_iter();
        let mut number = 0;
        loop {
            let life = lives.next().filter(|_| !world.is_over());
            let is_last = life.is_none();
            let life = life.unwrap_or_else(|| self.last.clone());
            let mut server = Server::spawn(&self.setup, &life, number);
            let end = live(&mut server, &world, &links, &life, is_last).await;
            number += 1;
            if let Some(what) = world.violation() {
                return Err(format!("{what}\n{}", server.errors()));
            }
            match end {
                End::Over => {
                    let link = links.borrow().clone().ok_or("the service isn't up")?;
                    let result = finish(&world, &link).await;
                    links.send_replace(None);
                    driver.shutdown().await;
                    outcome.trouble = trouble;
                    outcome.summary = format!(
                        "{}; {} accepted, {} busy, {} refused, {} stage results",
                        result.map_err(|error| format!("{error}\n{}", server.errors()))?,
                        world.num_accepted.load(SeqCst),
                        world.num_busy.load(SeqCst),
                        world.num_refused.load(SeqCst),
                        world.num_stage_results.load(SeqCst),
                    );
                    outcome.num_stage_results = world.num_stage_results.load(SeqCst);
                    stop(server).await?;
                    return Ok(outcome);
                }
                End::Killed => {
                    outcome.kills.push(server.fault().unwrap_or_else(|| "outside".to_owned()));
                }
                End::Failed(_) if self.may_fail => outcome.num_failures += 1,
                End::Failed(what) => return Err(format!("{what}\n{}", server.errors())),
            }
            links.send_replace(None);
            if self.may_fail {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

#[derive(Debug)]
pub enum End {
    /// All jobs have ended.
    Over,
    Killed,
    Failed(String),
}

/// Waits for the end of one life of the service.
pub async fn live(
    server: &mut Server,
    world: &World,
    links: &watch::Sender<Option<Link>>,
    life: &Life,
    is_last: bool,
) -> End {
    let port = server.port;
    let mut accepts = Box::pin(Server::accepts(port));
    let mut is_up = false;
    let mut over_since = None;
    let mut last_progress = (0, Instant::now());
    let mut ticks = tokio::time::interval(Duration::from_millis(10));
    loop {
        tokio::select! {
            status = server.child.wait() => {
                let status = status.unwrap();
                return if is_killed(status) {
                    End::Killed
                } else {
                    End::Failed(format!("the service ended by itself: {status}"))
                };
            }
            () = &mut accepts, if !is_up => {
                is_up = true;
                links.send_replace(Some(Link::new(port)));
            }
            _ = ticks.tick() => {}
        }
        if let Some(what) = world.violation() {
            return End::Failed(what);
        }
        if is_up && world.is_over() {
            if is_last {
                return End::Over;
            }
            // A fault may still be due while the service cleans. The check is left to the last life.
            let since = *over_since.get_or_insert_with(Instant::now);
            if since.elapsed() > AFTER_THE_JOBS {
                server.child.start_kill().unwrap();
            }
        }
        if life.kill_after.is_some_and(|after| server.start.elapsed() > after) {
            server.child.start_kill().unwrap();
        }
        let progress = world.progress.load(SeqCst);
        // Before it is up, the service may delete many old pairs in small steps.
        if progress != last_progress.0 || !is_up {
            last_progress = (progress, Instant::now());
        }
        if last_progress.1.elapsed() > HANG || server.start.elapsed() > TOO_LONG {
            let open: Vec<_> = world
                .jobs
                .iter()
                .filter(|job| job.end.get().is_none())
                .map(|job| format!("{:?} {:?}", job.id.get(), job.spec))
                .collect();
            let what = format!("nothing moves (last life: {is_last}): {}", open.join("; "));
            world.violated(what.clone());
            return End::Failed(what);
        }
    }
}

/// Looks for ended jobs until all have ended.
pub async fn watch_world(world: Arc<World>) {
    while !world.is_over() {
        if world.look().await.is_err() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub async fn finish(world: &World, link: &Link) -> Result<String, String> {
    let summary = world.check().await?;
    check_answers(link, world).await?;
    check_results(link, world).await?;
    Ok(summary)
}

/// Ends a healthy service, which must then report a success.
pub async fn stop(mut server: Server) -> Result<(), String> {
    server.signal("TERM");
    let status = tokio::time::timeout(Duration::from_secs(40), server.child.wait())
        .await
        .map_err(|_| "the service doesn't stop")?
        .unwrap();
    if status.success() {
        return Ok(());
    }
    Err(format!("the service stopped with {status}\n{}", server.errors()))
}
