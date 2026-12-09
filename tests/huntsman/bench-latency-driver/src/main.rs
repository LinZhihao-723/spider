//! Full-stack micro-benchmark driver for early publication and `SubmitJob` (DESIGN 12.6).
//!
//! Submits one job at a time to a deployed Spider stack, waits for it, and reads the stamp files
//! that the `bench_latency` TDL package wrote to compute:
//!
//! * M1: first root `stamp` entry minus the client clock just before the first RPC.
//! * M2: first child `stamp` entry minus `spawn_child`'s exit stamp.
//! * M3: client clock at the reply (`SubmitJob`'s, or `StartJob`'s) minus the same start.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use anyhow::Context;
use clap::Parser;
use spider_client::SpiderClient;
use spider_core::job::JobState;
use spider_core::task::DataTypeDescriptor;
use spider_core::task::TaskDescriptor;
use spider_core::task::TaskGraph;
use spider_core::task::TdlContext;
use spider_core::task::ValueTypeDescriptor;
use spider_core::types::id::JobId;
use spider_core::types::id::ResourceGroupId;
use spider_core::types::id::SubmissionToken;
use spider_core::types::io::TaskGraphInput;
use spider_core::types::io::TaskGraphInputBuilder;
use spider_core::types::resource_group::ExternalResourceGroupCredentials;
use tonic::transport::Endpoint;

const MAX_CLOCK_STEP_US: f64 = 500.0;

#[derive(Parser)]
struct Args {
    /// Storage endpoint, e.g. http://127.0.0.1:50051.
    #[arg(long)]
    endpoint: String,
    /// Host directory that the workers' `/bench-stamps` is bind-mounted from.
    #[arg(long)]
    stamp_dir: PathBuf,
    /// CSV output (appended; header written if the file is empty).
    #[arg(long)]
    out: PathBuf,
    /// Free-form labels recorded in every row.
    #[arg(long, default_value = "")]
    flag: String,
    #[arg(long, default_value = "")]
    stack: String,
    /// Comma-separated cells `<metric>:<mode>:<k>`: metric m1 or m2, mode reg or sub, k tasks.
    /// For m1, k is the root graph's stamp count; for m2, the root is one `spawn_child(k)` task.
    #[arg(long, default_value = "m1:reg:1,m1:reg:607,m1:sub:1,m1:sub:607,m2:sub:1,m2:sub:607")]
    cells: String,
    #[arg(long, default_value_t = 50)]
    warmup: usize,
    #[arg(long, default_value_t = 300)]
    iters: usize,
    #[arg(long, default_value_t = 100)]
    gap_ms: u64,
    #[arg(long, default_value_t = 60)]
    job_timeout_s: u64,
}

struct Cell {
    metric: String,
    sub: bool,
    k: u64,
}

struct Stamps {
    root_stamps: Vec<u64>,
    child_stamps: Vec<u64>,
    spawn_exits: Vec<u64>,
}

fn wall_us() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1e6)
}

/// A pair of clock readings whose `wall - mono` difference exposes realtime clock steps.
struct ClockPoint {
    wall_us: f64,
    mono: Instant,
}

impl ClockPoint {
    fn now() -> Self {
        Self {
            wall_us: wall_us(),
            mono: Instant::now(),
        }
    }
}

fn int64() -> DataTypeDescriptor {
    DataTypeDescriptor::Value(ValueTypeDescriptor::int64())
}

fn task(name: &str) -> TaskDescriptor {
    TaskDescriptor {
        tdl_context: TdlContext {
            package: "bench_latency".to_owned(),
            task_func: name.to_owned(),
        },
        execution_policy: None,
        inputs: vec![int64()],
        outputs: vec![int64()],
        input_sources: None,
        wait_for: Vec::new(),
    }
}

fn build_root(cell: &Cell) -> anyhow::Result<(TaskGraph, TaskGraphInput)> {
    let mut graph = TaskGraph::default();
    let mut inputs = TaskGraphInputBuilder::new();
    if cell.metric == "m1" {
        for tag in 0..cell.k {
            graph.insert_task(task("stamp"))?;
            inputs.append_task_input(&tag)?;
        }
    } else {
        graph.insert_task(task("spawn_child"))?;
        inputs.append_task_input(&cell.k)?;
    }
    Ok((graph, inputs.build()))
}

fn parse_cells(spec: &str) -> anyhow::Result<Vec<Cell>> {
    spec.split(',')
        .map(|part| {
            let fields: Vec<&str> = part.split(':').collect();
            anyhow::ensure!(fields.len() == 3, "bad cell {part:?}");
            Ok(Cell {
                metric: fields[0].to_owned(),
                sub: match fields[1] {
                    "sub" => true,
                    "reg" => false,
                    other => anyhow::bail!("bad mode {other:?}"),
                },
                k: fields[2].parse()?,
            })
        })
        .collect()
}

/// Reads the bytes appended to every stamp file since the last call.
fn read_new_stamps(
    dir: &Path,
    offsets: &mut HashMap<PathBuf, u64>,
    root: JobId,
) -> anyhow::Result<Stamps> {
    use std::io::Read;
    use std::io::Seek;
    let mut stamps = Stamps {
        root_stamps: Vec::new(),
        child_stamps: Vec::new(),
        spawn_exits: Vec::new(),
    };
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "log") {
            continue;
        }
        let offset = offsets.entry(path.clone()).or_insert(0);
        let mut file = std::fs::File::open(&path)?;
        file.seek(std::io::SeekFrom::Start(*offset))?;
        let mut text = String::new();
        file.read_to_string(&mut text)?;
        *offset += text.len() as u64;
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            anyhow::ensure!(f.len() == 4, "bad stamp line {line:?}");
            let job: u64 = f[0].parse()?;
            let micros: u64 = f[2].parse()?;
            match (f[3], job == root.get()) {
                ("stamp", true) => stamps.root_stamps.push(micros),
                ("stamp", false) => stamps.child_stamps.push(micros),
                ("spawn_exit", true) => stamps.spawn_exits.push(micros),
                _ => {}
            }
        }
    }
    Ok(stamps)
}

async fn wait_terminal(client: &SpiderClient, job: JobId, timeout: Duration) -> anyhow::Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match client.get_job_state(job).await? {
            JobState::Succeeded => return Ok(()),
            JobState::Failed | JobState::Cancelled => anyhow::bail!("job {job:?} did not succeed"),
            _ => {}
        }
        anyhow::ensure!(Instant::now() < deadline, "job timed out");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

struct Outcome {
    job_id: u64,
    m1_us: f64,
    m2_us: f64,
    m3_us: f64,
    reg_reply_us: f64,
    drift_us: f64,
    reject: String,
}

async fn iteration(
    client: &SpiderClient,
    rg: ResourceGroupId,
    cell: &Cell,
    args: &Args,
    offsets: &mut HashMap<PathBuf, u64>,
) -> anyhow::Result<Outcome> {
    let (graph, input) = build_root(cell)?;
    let start = ClockPoint::now();
    let (job, reply_us, reg_reply_us) = if cell.sub {
        let submitted = client
            .submit_and_start_job(rg, &graph, &input, SubmissionToken::generate())
            .await?;
        (submitted.job_id, wall_us(), f64::NAN)
    } else {
        let job = client.submit_job(rg, &graph, &input).await?;
        let reg = wall_us();
        client.start_job(job).await?;
        (job, wall_us(), reg - start.wall_us)
    };
    wait_terminal(client, job, Duration::from_secs(args.job_timeout_s)).await?;
    let end = ClockPoint::now();
    let stamps = read_new_stamps(&args.stamp_dir, offsets, job)?;
    let drift = (end.wall_us - start.wall_us) - end.mono.duration_since(start.mono).as_secs_f64() * 1e6;
    let mut out = Outcome {
        job_id: job.get(),
        m1_us: f64::NAN,
        m2_us: f64::NAN,
        m3_us: reply_us - start.wall_us,
        reg_reply_us,
        drift_us: drift,
        reject: String::new(),
    };
    if drift.abs() > MAX_CLOCK_STEP_US {
        out.reject = "clock_step".to_owned();
    }
    let min = |v: &[u64]| v.iter().copied().min();
    if cell.metric == "m1" {
        if stamps.root_stamps.len() as u64 != cell.k || !stamps.child_stamps.is_empty() {
            out.reject = format!("stamp_count root={} child={}", stamps.root_stamps.len(), stamps.child_stamps.len());
        } else if let Some(first) = min(&stamps.root_stamps) {
            out.m1_us = first as f64 - start.wall_us;
        }
    } else if stamps.child_stamps.len() as u64 != cell.k || stamps.spawn_exits.len() != 1 || !stamps.root_stamps.is_empty() {
        out.reject = format!(
            "stamp_count root={} child={} exits={}",
            stamps.root_stamps.len(),
            stamps.child_stamps.len(),
            stamps.spawn_exits.len()
        );
    } else if let (Some(first), Some(exit)) = (min(&stamps.child_stamps), stamps.spawn_exits.first()) {
        out.m2_us = first as f64 - *exit as f64;
        out.m1_us = f64::NAN;
    }
    Ok(out)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let cells = parse_cells(&args.cells)?;
    let endpoint = Endpoint::from_shared(args.endpoint.clone()).context("bad endpoint")?;
    let client = SpiderClient::builder(endpoint).connect().await?;
    let rg = client
        .add_or_verify_resource_group(ExternalResourceGroupCredentials::new(
            "bench-latency".to_owned(),
            b"bench-latency-password".to_vec(),
        ))
        .await?;
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&args.out)?;
    if out.metadata()?.len() == 0 {
        writeln!(out, "flag,stack,metric,mode,k,phase,iter,valid,reject,job_id,m1_us,m2_us,m3_us,reg_reply_us,drift_us")?;
    }
    let mut offsets: HashMap<PathBuf, u64> = HashMap::new();
    // Skip whatever earlier jobs wrote.
    read_new_stamps(&args.stamp_dir, &mut offsets, JobId::from(0))?;
    for cell in &cells {
        let mode = if cell.sub { "sub" } else { "reg" };
        for (phase, target) in [("warmup", args.warmup), ("measure", args.iters)] {
            let mut valid = 0;
            let mut attempts = 0;
            while valid < target {
                attempts += 1;
                anyhow::ensure!(attempts <= target * 3 + 10, "too many rejected iterations");
                tokio::time::sleep(Duration::from_millis(args.gap_ms)).await;
                let o = iteration(&client, rg, cell, &args, &mut offsets).await?;
                let ok = o.reject.is_empty();
                if ok {
                    valid += 1;
                }
                writeln!(
                    out,
                    "{},{},{},{},{},{},{},{},{},{},{:.1},{:.1},{:.1},{:.1},{:.1}",
                    args.flag, args.stack, cell.metric, mode, cell.k, phase, attempts, u8::from(ok),
                    o.reject, o.job_id, o.m1_us, o.m2_us, o.m3_us, o.reg_reply_us, o.drift_us
                )?;
                out.flush()?;
            }
        }
        eprintln!("cell {}:{}:{} done", cell.metric, mode, cell.k);
    }
    Ok(())
}
