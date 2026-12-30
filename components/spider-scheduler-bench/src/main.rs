//! A black-box benchmark of the scheduler service against a mock storage service and mock execution
//! managers.

#![allow(clippy::cast_precision_loss)]

mod analysis;
mod fleet;
mod null_scheduler;
mod scheduler_process;
mod storage;
mod storage_proxy;
mod workloads;

use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use clap::Args;
use clap::Parser;
use clap::Subcommand;
use serde_json::json;
use tokio::net::TcpListener;

use crate::fleet::Fleet;
use crate::scheduler_process::SchedulerProcess;
use crate::scheduler_process::SchedulerSpec;
use crate::storage::InboundRpc;
use crate::storage::MockStorage;
use crate::storage::STORAGE_THREAD_NAME;
use crate::storage_proxy::StorageProxy;
use crate::workloads::Workload;

#[derive(Debug, Parser)]
#[command(about = "Benchmark a spider-scheduler binary over gRPC.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run one workload against a scheduler and print the result as JSON.
    Run(Box<RunArgs>),

    /// Serve the policy-free FIFO scheduler that measures the harness ceiling.
    NullScheduler {
        #[arg(long)]
        config: PathBuf,
    },
}

#[derive(Args, Debug)]
struct RunArgs {
    /// The scheduler binary, or `null` for the built-in FIFO scheduler.
    #[arg(long)]
    scheduler: String,

    /// The scheduler's server configuration. The harness overrides its endpoints.
    #[arg(long)]
    config: PathBuf,

    /// Override a configuration value, as in `runtime.scheduler.config.tick_interval_ms=1`.
    #[arg(long = "set", value_name = "PATH=VALUE")]
    overrides: Vec<String>,

    /// The name of the variant, recorded in the result.
    #[arg(long, default_value = "")]
    label: String,

    /// The `RUST_LOG` of the scheduler.
    #[arg(long, default_value = "warn")]
    log_level: String,

    /// The CPU list the scheduler is confined to, as `taskset -c` takes it.
    #[arg(long)]
    scheduler_cpus: Option<String>,

    /// The network round trip to simulate between the scheduler and storage.
    #[arg(long, default_value_t = 0)]
    storage_rtt_ms: u64,

    /// Answer this RPC with `UNIMPLEMENTED`, as an older storage service does.
    #[arg(long, value_enum, value_name = "RPC")]
    storage_refuses: Vec<InboundRpc>,

    /// Break every connection between the scheduler and storage at this interval, once the
    /// scheduler has started.
    #[arg(long)]
    storage_break_ms: Option<u64>,

    /// Write the result here instead of to the standard output.
    #[arg(long)]
    out: Option<PathBuf>,

    #[command(subcommand)]
    workload: Workload,
}

fn main() -> anyhow::Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    match Cli::parse().command {
        Command::Run(args) => runtime.block_on(run(*args)),
        Command::NullScheduler { config } => runtime.block_on(null_scheduler::run(&config)),
    }
}

async fn run(args: RunArgs) -> anyhow::Result<()> {
    let (binary, leading_args) = if args.scheduler == "null" {
        (std::env::current_exe()?, vec!["null-scheduler".to_owned()])
    } else {
        (PathBuf::from(&args.scheduler), Vec::new())
    };
    let spec = SchedulerSpec {
        binary,
        leading_args,
        config: args.config,
        overrides: args.overrides,
        log_level: args.log_level,
        cpus: args.scheduler_cpus,
    };
    let run_dir =
        std::env::temp_dir().join(format!("spider-scheduler-bench-{}", std::process::id()));
    std::fs::create_dir_all(&run_dir)?;

    let storage = MockStorage::new(
        Duration::from_millis(args.storage_rtt_ms),
        args.storage_refuses.clone(),
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let mut storage_port = listener.local_addr()?.port();
    // Dropping a runtime in an async context panics, which would hide the error that ends the run.
    let storage_runtime = Box::leak(Box::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(STORAGE_WORKER_THREADS)
            .thread_name(STORAGE_THREAD_NAME)
            .enable_all()
            .build()?,
    ));
    let service = storage.clone();
    storage_runtime.spawn(async move {
        let listener = TcpListener::from_std(listener).expect("the storage listener must be valid");
        service.serve(listener).await
    });

    let proxy = StorageProxy::default();
    if args.storage_break_ms.is_some() {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let proxied_port = std::mem::replace(&mut storage_port, listener.local_addr()?.port());
        storage_runtime.spawn(proxy.clone().serve(listener, proxied_port));
    }

    let mut scheduler = SchedulerProcess::spawn(&spec, storage_port, &run_dir).await?;
    if let Some(interval) = args.storage_break_ms {
        storage_runtime.spawn(proxy.break_connections(Duration::from_millis(interval)));
    }
    let mut fleet = Fleet::connect(
        storage.clone(),
        scheduler.port,
        args.workload.max_ems(),
        args.workload.task_duration(),
    )
    .await?;
    if args.workload.is_spread() {
        fleet.shorten_first_tasks();
    }
    let (metrics, trace) = args
        .workload
        .run(&storage, fleet, &mut scheduler)
        .await
        .with_context(|| format!("see {}", run_dir.display()))?;
    let result = json!({
        "label": args.label,
        "scheduler": Path::new(&args.scheduler).file_name().map(|name| name.to_string_lossy()),
        "scheduler_config": scheduler.config["runtime"]["scheduler"],
        "log_level": spec.log_level,
        "scheduler_cpus": spec.cpus,
        "storage_rtt_ms": args.storage_rtt_ms,
        "storage_refuses": args.storage_refuses,
        "storage_break_ms": args.storage_break_ms,
        "workload": args.workload,
        "metrics": metrics,
        "correctness": trace.check(&storage),
        "storage": storage.stats().to_json(),
        "process": scheduler.stop().await?,
    });
    std::fs::remove_dir_all(&run_dir)?;

    let text = serde_json::to_string_pretty(&result)?;
    if let Some(out) = args.out {
        std::fs::write(out, text + "\n")?;
    } else {
        println!("{text}");
    }
    Ok(())
}

const STORAGE_WORKER_THREADS: usize = 4;
