//! The scheduler under test, run as a child process.

use std::fs::File;
use std::path::Path;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::Context;
use anyhow::bail;
use serde_json::Value;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::process::Child;
use tokio::process::Command;

/// How to launch the scheduler under test.
pub struct SchedulerSpec {
    pub binary: PathBuf,
    pub leading_args: Vec<String>,
    pub config: PathBuf,
    pub overrides: Vec<String>,
    pub log_level: String,
    pub cpus: Option<String>,
}

/// A running scheduler under test.
pub struct SchedulerProcess {
    pub port: u16,
    pub config: yaml_serde::Value,
    child: Child,
    pid: u32,
    log_path: PathBuf,
}

impl SchedulerProcess {
    pub async fn spawn(
        spec: &SchedulerSpec,
        storage_port: u16,
        run_dir: &Path,
    ) -> anyhow::Result<Self> {
        let port = TcpListener::bind("127.0.0.1:0").await?.local_addr()?.port();
        let mut config: yaml_serde::Value = yaml_serde::from_reader(File::open(&spec.config)?)?;
        for (path, value) in [
            ("port", port),
            ("storage_endpoint.port", storage_port),
            ("runtime.advertised_endpoint.port", port),
        ] {
            set_path(&mut config, path, yaml_serde::to_value(value)?)?;
        }
        for item in &spec.overrides {
            let (path, value) = item.split_once('=').context("--set expects PATH=VALUE")?;
            set_path(&mut config, path, yaml_serde::from_str(value)?)?;
        }
        let config_path = run_dir.join("scheduler.yaml");
        yaml_serde::to_writer(File::create(&config_path)?, &config)?;

        let mut command = spec.cpus.as_ref().map_or_else(
            || Command::new(&spec.binary),
            |cpus| {
                let mut command = Command::new("taskset");
                command.arg("-c").arg(cpus).arg(&spec.binary);
                command
            },
        );
        let log_path = run_dir.join("scheduler.log");
        let child = command
            .args(&spec.leading_args)
            .arg("--config")
            .arg(&config_path)
            .env("RUST_LOG", &spec.log_level)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(File::create(&log_path)?)
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to spawn {}", spec.binary.display()))?;
        let pid = child.id().context("the scheduler exited immediately")?;
        let mut process = Self {
            port,
            config,
            child,
            pid,
            log_path,
        };
        for _ in 0..500 {
            if TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
                return Ok(process);
            }
            if !process.is_running()? {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        bail!(
            "the scheduler did not start; see {}",
            process.log_path.display()
        );
    }

    pub fn is_running(&mut self) -> anyhow::Result<bool> {
        Ok(self.child.try_wait()?.is_none())
    }

    pub fn cpu_seconds(&self) -> f64 {
        cpu_seconds(self.pid)
    }

    /// Terminates the scheduler.
    ///
    /// # Returns
    ///
    /// How it exited, what it logged, and its periodic stats.
    pub async fn stop(mut self) -> anyhow::Result<Value> {
        let exited_early = !self.is_running()?;
        if !exited_early {
            Command::new("kill")
                .arg(self.pid.to_string())
                .status()
                .await?;
        }
        let waited = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await;
        let exit_code = if let Ok(status) = waited {
            status?.code()
        } else {
            self.child.kill().await?;
            None
        };
        let log = std::fs::read_to_string(&self.log_path)?;
        let sample: Vec<&str> = log.lines().take(3).collect();
        let stats: Vec<Value> = log.lines().filter_map(parse_stats_line).collect();
        Ok(json!({
            "exited_early": exited_early,
            "exit_code": exit_code,
            "log_lines": log.lines().count(),
            "log_sample": sample,
            "stats": stats,
        }))
    }
}

/// # Returns
///
/// The user and system CPU time the process `pid` has consumed, in seconds.
pub fn cpu_seconds(pid: u32) -> f64 {
    const TICKS_PER_SECOND: f64 = 100.0;
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
            let user: f64 = fields.get(11)?.parse().ok()?;
            let system: f64 = fields.get(12)?.parse().ok()?;
            Some((user + system) / TICKS_PER_SECOND)
        })
        .unwrap_or(f64::NAN)
}

pub fn thread_cpu_seconds(name: &str) -> f64 {
    let nanos: u64 = std::fs::read_dir("/proc/self/task")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|thread| {
            std::fs::read_to_string(thread.path().join("comm"))
                .is_ok_and(|comm| comm.trim_end() == name)
        })
        .filter_map(|thread| {
            let stat = std::fs::read_to_string(thread.path().join("schedstat")).ok()?;
            stat.split_whitespace().next()?.parse::<u64>().ok()
        })
        .sum();
    Duration::from_nanos(nanos).as_secs_f64()
}

fn parse_stats_line(line: &str) -> Option<Value> {
    let mut line: Value = serde_json::from_str(line).ok()?;
    let timestamp = line["timestamp"].take();
    let mut fields = line["fields"].take();
    fields.get("passes")?;
    fields["timestamp"] = timestamp;
    Some(fields)
}

fn set_path(
    root: &mut yaml_serde::Value,
    path: &str,
    value: yaml_serde::Value,
) -> anyhow::Result<()> {
    let mut node = root;
    for key in path.split('.') {
        node = node
            .as_mapping_mut()
            .with_context(|| format!("{path}: the parent of {key} is not a mapping"))?
            .entry(key.into())
            .or_insert(yaml_serde::Value::Null);
        if node.is_null() && !path.ends_with(key) {
            *node = yaml_serde::Value::Mapping(yaml_serde::Mapping::new());
        }
    }
    *node = value;
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::parse_stats_line;

    #[test]
    fn only_stats_lines_are_parsed() {
        let stats = json!({
            "timestamp": "2026-01-01T00:00:00.123456Z",
            "level": "INFO",
            "fields": {"passes": 3, "min_margin": -1},
        });
        assert_eq!(
            parse_stats_line(&stats.to_string()),
            Some(json!({
                "timestamp": "2026-01-01T00:00:00.123456Z",
                "passes": 3,
                "min_margin": -1,
            }))
        );
        assert_eq!(parse_stats_line(r#"{"fields":{"message":"other"}}"#), None);
        assert_eq!(parse_stats_line("not JSON"), None);
    }
}
