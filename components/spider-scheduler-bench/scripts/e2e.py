#!/usr/bin/env python3
"""Times the `nn` end-to-end test against real services, with the variants interleaved.

Every run starts a MariaDB container, the storage service, one scheduler and the execution managers
from scratch, and appends one JSON line to `<out-dir>/<variant>.jsonl`. Runs already present are
skipped.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from compare import CLOCKS
from compare import append
from compare import canary_ms
from compare import read_lines
from compare import wait_until_quiet
from sweep import CONFIG_DIR
from sweep import VARIANTS

E2E_VARIANTS = ["cap32", "cap4096", "adaptive"]
DATABASE = "spider-db"
USER = "spider-user"
PASSWORD = "spider-password"
START_TIMEOUT_SECONDS = 60
TEST_TIMEOUT_SECONDS = 400

STORAGE_CONFIG = """
host: "127.0.0.1"
port: {storage_port}
runtime:
  db: {{host: "127.0.0.1", max_connections: 64, name: "{database}", port: {database_port}}}
  job_cache_gc: {{gc_interval_sec: 30, terminated_job_retention_sec: 300}}
  task_instance_pool:
    execution_manager_stale_cutoff_sec: 60
    gc_interval_sec: 30
    message_channel_capacity: 128
"""

EXECUTION_MANAGER_CONFIG = """
connection_pool_size: 4
liveness: {{scheduler_heartbeat_interval_sec: 1, storage_heartbeat_interval_sec: 1}}
scheduler: {{host: "127.0.0.1", port: {scheduler_port}}}
scheduler_poll_wait_ms: 1000
storage: {{host: "127.0.0.1", port: {storage_port}}}
task_executor:
  bin_path: "{bin_dir}/spider-task-executor"
  inherited_env: []
  max_log_line_bytes: 65536
  package_dir: "{package_dir}"
"""

GRANT = f"""docker_process_sql <<EOSQL
GRANT PROCESS ON *.* TO '{USER}'@'%';
EOSQL
"""


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_for(is_ready, what):
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while not is_ready():
        if time.monotonic() > deadline:
            raise RuntimeError(f"{what} did not start")
        time.sleep(0.2)


def is_listening(port):
    with socket.socket() as client:
        return client.connect_ex(("127.0.0.1", port)) == 0


def accepts_queries(container):
    command = ["docker", "exec", container, "mariadb", "-h127.0.0.1", f"-u{USER}"]
    command += [f"-p{PASSWORD}", DATABASE, "-e", "SELECT 1"]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def scheduler_config(variant, storage_port, scheduler_port):
    text = (CONFIG_DIR / VARIANTS[variant]["config"]).read_text()
    text = text.replace(
        'storage_endpoint: {host: "127.0.0.1", port: 0}',
        f'storage_endpoint: {{host: "127.0.0.1", port: {storage_port}}}',
    ).replace("port: 0", f"port: {scheduler_port}")
    for key, value in VARIANTS[variant].get("set", {}).items():
        lines = [
            f"      {key}: {value}" if line.strip().startswith(f"{key}:") else line
            for line in text.splitlines()
        ]
        text = "\n".join(lines)
    return text


def run_once(args, variant, run_dir):
    env = os.environ | {
        "RUST_LOG": args.log_level,
        "SPIDER_STORAGE_DB_USERNAME": USER,
        "SPIDER_STORAGE_DB_PASSWORD": PASSWORD,
    }
    database_port, storage_port, scheduler_port = free_port(), free_port(), free_port()
    container = f"spider-scheduler-bench-mariadb-{os.getpid()}"
    grant_path = run_dir / "grant.sh"
    grant_path.write_text(GRANT)
    grant_path.chmod(0o644)
    processes = {}

    def start(name, binary, config):
        path = run_dir / f"{name}.yaml"
        path.write_text(config)
        with (run_dir / f"{name}.log").open("w") as log:
            processes[name] = subprocess.Popen(
                [str(binary), "--config", str(path)], stdout=log, stderr=log, env=env
            )

    command = ["docker", "run", "-d", "--rm", "--name", container]
    command += ["-p", f"127.0.0.1:{database_port}:3306"]
    for key, value in {
        "DATABASE": DATABASE,
        "USER": USER,
        "PASSWORD": PASSWORD,
        "ROOT_PASSWORD": PASSWORD,
    }.items():
        command += ["-e", f"MYSQL_{key}={value}"]
    command += ["-v", f"{grant_path}:/docker-entrypoint-initdb.d/grant.sh:ro", args.database_image]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        wait_for(lambda: accepts_queries(container), "the database")
        ports = {
            "storage_port": storage_port,
            "scheduler_port": scheduler_port,
            "database_port": database_port,
        }
        start(
            "storage",
            args.bin_dir / "spider-storage",
            STORAGE_CONFIG.format(database=DATABASE, **ports),
        )
        wait_for(lambda: is_listening(storage_port), "storage")
        binary = args.new if variant.startswith("adaptive") else args.old
        start("scheduler", binary, scheduler_config(variant, storage_port, scheduler_port))
        wait_for(lambda: is_listening(scheduler_port), "the scheduler")
        for index in range(args.ems):
            start(
                f"em{index}",
                args.bin_dir / "spider-execution-manager",
                EXECUTION_MANAGER_CONFIG.format(
                    bin_dir=args.bin_dir, package_dir=args.package_dir, **ports
                ),
            )
        time.sleep(2)

        test_env = env | {
            "SPIDER_ENDPOINT": f"http://127.0.0.1:{storage_port}",
            "SPIDER_CONCURRENCY": "8",
        }
        services = {name: processes[name].pid for name in ("storage", "scheduler")}
        cpu_before = service_cpu_seconds(services)
        clocks = [time.clock_gettime(clock) for clock in CLOCKS]
        test = subprocess.run(
            [str(args.test_binary), "--nocapture"],
            env=test_env,
            capture_output=True,
            check=False,
            text=True,
            timeout=TEST_TIMEOUT_SECONDS,
        )
        monotonic, raw = (
            time.clock_gettime(clock) - before
            for clock, before in zip(CLOCKS, clocks, strict=True)
        )
        cpu = {
            name: round(seconds - cpu_before[name], 2)
            for name, seconds in service_cpu_seconds(services).items()
        }
        exited = [name for name, process in processes.items() if process.poll() is not None]
        return {
            "ok": test.returncode == 0 and not exited,
            "seconds": round(monotonic, 3),
            "seconds_raw": round(raw, 3),
            "clock_rate": round(monotonic / raw, 4),
            "cpu_seconds": cpu,
            "exited_early": exited,
            "warnings": count_warnings(run_dir),
            "warning_sample": warning_sample(run_dir),
            "output": test.stdout[-500:] + test.stderr[-500:],
        }
    finally:
        for process in reversed(processes.values()):
            process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)


def service_cpu_seconds(services):
    seconds = {}
    for name, pid in services.items():
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        seconds[name] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return seconds


def warnings_in(path):
    return [line for line in path.read_text().splitlines() if "WARN" in line or "ERROR" in line]


def count_warnings(run_dir):
    counts = {path.stem: len(warnings_in(path)) for path in sorted(run_dir.glob("*.log"))}
    return {name: count for name, count in counts.items() if count}


def warning_sample(run_dir):
    return [
        lines[0][:300]
        for name in ("em0", "scheduler", "storage")
        if (lines := warnings_in(run_dir / f"{name}.log"))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True, help="the unmodified scheduler")
    parser.add_argument("--new", type=Path, required=True, help="the adaptive scheduler")
    parser.add_argument(
        "--bin-dir", type=Path, required=True, help="storage, execution manager, task executor"
    )
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True, help="holds nn/libnn.so")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--database-image", default="mariadb:10.11.16")
    parser.add_argument("--ems", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--log-level", default="warn")
    args = parser.parse_args()
    for repeat in range(1, args.repeats + 1):
        shift = repeat % len(E2E_VARIANTS)
        for variant in E2E_VARIANTS[shift:] + E2E_VARIANTS[:shift]:
            path = args.out_dir / f"{variant}.jsonl"
            if any(run["repeat"] == repeat for run in read_lines(path)):
                continue
            waited = wait_until_quiet()
            run = {"case": "nn", "variant": variant, "repeat": repeat, "ems": args.ems}
            run |= {"waited": waited, "log_level": args.log_level, "canary_ms": canary_ms()}
            with tempfile.TemporaryDirectory(prefix="spider-e2e-") as run_dir:
                run |= run_once(args, variant, Path(run_dir))
            append(path, run)
            print({key: value for key, value in run.items() if key != "output"}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
