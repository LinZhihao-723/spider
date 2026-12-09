#!/usr/bin/env bash
# Deploys / tears down one fresh Spider compose stack for the early-publication latency benchmark.
#
#   stack.sh build                      build host binaries + thin images + stage the TDL package
#   stack.sh up <true|false> <stack-id> [poll_ms tick_ms]
#                                        deploy a fresh stack; writes $STATE_DIR/<stack-id>.env
#   stack.sh down <stack-id>            tear the stack down (containers, volumes, stamp dir)
#
# Environment: SPIDER_WT (worktree, default: this repo), BENCH_OUT (default: the results dir),
# WORKERS (default 8), DISPATCH_QUEUE_CAPACITY (default 32).
# External database: set REMOTE_DB_ENV=<credentials.env> (keys host, port, database, user, password,
# root_password). The compose database service is disabled, storage connects to host:port, and the
# database is dropped and recreated before the stack starts. The password only goes through the
# process environment, never into a file.
set -o errexit -o nounset -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wt="${SPIDER_WT:-$(cd "$here/../../.." && pwd)}"
out="${BENCH_OUT:-/home/lzh/dev/spider-remote/claude/job-tree-optimization/bench/stack}"
stage="$wt/build/bench-stack"
state_dir="$out/state"
compose_dir="$wt/tools/deployment/spider-compose"
workers="${WORKERS:-8}"
queue="${DISPATCH_QUEUE_CAPACITY:-32}"
db_image="${SPIDER_DATABASE_IMAGE_REF:-mariadb:10.11.16}"

export CARGO_BUILD_JOBS=8

remote_db="${REMOTE_DB_ENV:-}"
remote_ssh="${REMOTE_DB_SSH:-lzh@10.1.0.18}"
remote_container="${REMOTE_DB_CONTAINER:-spider-bench-remote-db}"

# Loads the credentials into DB_* shell variables (not exported except where noted).
load_remote_creds() {
    DB_HOST="$(sed -n 's/^host=//p' "$remote_db")"
    DB_PORT="$(sed -n 's/^port=//p' "$remote_db")"
    DB_NAME="$(sed -n 's/^database=//p' "$remote_db")"
    DB_USER="$(sed -n 's/^user=//p' "$remote_db")"
    DB_PASSWORD="$(sed -n 's/^password=//p' "$remote_db")"
    DB_ROOT_PASSWORD="$(sed -n 's/^root_password=//p' "$remote_db")"
}

reset_remote_db() {
    # The root password goes over ssh stdin (first line), not on any command line or file.
    {
        echo "$DB_ROOT_PASSWORD"
        cat <<EOSQL
DROP DATABASE IF EXISTS \`$DB_NAME\`;
CREATE DATABASE \`$DB_NAME\`;
GRANT ALL ON \`$DB_NAME\`.* TO '$DB_USER'@'%';
FLUSH PRIVILEGES;
EOSQL
    } | ssh -o BatchMode=yes "$remote_ssh" \
        "IFS= read -r pw; docker exec -i -e MYSQL_PWD=\"\$pw\" $remote_container mariadb -uroot"
}

rev() { git -C "$wt" rev-parse --short=8 HEAD; }
dirty() { [[ -z "$(git -C "$wt" status --porcelain --untracked-files=no -- components tools taskfiles tests Cargo.toml Cargo.lock)" ]] || echo "-dirty"; }
tag() { echo "$(rev)$(dirty)"; }

cmd_build() {
    cd "$wt"
    cargo build --release -j 8 -p spider-storage -p spider-scheduler -p spider-execution-manager \
        -p spider-task-executor
    cargo build --release -j 8 -p bench-latency -p bench-latency-driver
    rm -rf "$stage"
    mkdir -p "$stage/bin" "$stage/tdl_packages/bench_latency"
    for b in spider-storage spider-scheduler spider-execution-manager spider-task-executor; do
        cp "target/release/$b" "$stage/bin/"
    done
    cp target/release/libbench_latency.so "$stage/tdl_packages/bench_latency/"
    cp target/release/bench-latency-driver "$stage/"
    cp "$here/Dockerfile" "$stage/Dockerfile"
    local t; t="$(tag)"
    for svc in storage scheduler worker; do
        docker build --target "$svc" --tag "spider-bench/$svc:$t" "$stage" >/dev/null
    done
    echo "$t" > "$stage/image-tag"
    echo "built images spider-bench/{storage,scheduler,worker}:$t"
}

cmd_up() {
    local flag="${1:?flag true|false}" id="${2:?stack id}" poll="${3:-1}" tick="${4:-1}"
    [[ "$flag" == true || "$flag" == false ]] || { echo "flag must be true|false" >&2; exit 2; }
    [[ -f "$stage/image-tag" ]] || { echo "run '$0 build' first" >&2; exit 2; }
    local t; t="$(<"$stage/image-tag")"
    mkdir -p "$state_dir"
    if [[ -n "$(docker ps -q)" ]]; then
        echo "refusing to deploy: containers are already running:" >&2
        docker ps --format '{{.Names}}' >&2
        exit 3
    fi
    local project="spider-bench-${id}"
    local port; port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
    local stamp_dir="$out/stamps/$id"
    rm -rf "$stamp_dir"; mkdir -p "$stamp_dir"; chmod 777 "$stamp_dir"
    local envfile="$state_dir/$id.compose.env"
    cat > "$envfile" <<EOT
SPIDER_STORAGE_PUBLISHED_PORT=$port
SPIDER_DATABASE_IMAGE_REF=$db_image
SPIDER_WORKER_REPLICAS=$workers
SPIDER_SCHEDULER_POLICY=resource_group_round_robin
SPIDER_SCHEDULER_RESOURCE_GROUP_ROUND_ROBIN_DISPATCH_QUEUE_CAPACITY=$queue
SPIDER_SCHEDULER_RESOURCE_GROUP_ROUND_ROBIN_STORAGE_POLL_TIMEOUT_MS=$poll
SPIDER_SCHEDULER_RESOURCE_GROUP_ROUND_ROBIN_TICK_INTERVAL_MS=$tick
SPIDER_STORAGE_JOB_CREATION_EARLY_PUBLICATION=$flag
SPIDER_STORAGE_LOG_LEVEL=INFO
SPIDER_SCHEDULER_LOG_LEVEL=INFO
SPIDER_WORKER_LOG_LEVEL=INFO
EOT
    cat > "$state_dir/$id.env" <<EOT
PROJECT=$project
ENDPOINT=http://127.0.0.1:$port
STAMP_DIR=$stamp_dir
FLAG=$flag
IMAGE_TAG=$t
POLL_MS=$poll
TICK_MS=$tick
EOT
    local remote_files=()
    if [[ -n "$remote_db" ]]; then
        load_remote_creds
        reset_remote_db
        {
            echo "REMOTE_DB_HOST=$DB_HOST"
            echo "SPIDER_DATABASE_PORT=$DB_PORT"
            echo "SPIDER_DATABASE_NAME=$DB_NAME"
            echo "SPIDER_STORAGE_DB_USERNAME=$DB_USER"
        } >> "$envfile"
        echo "REMOTE_DB_ENV=$remote_db" >> "$state_dir/$id.env"
        remote_files=(--file "$here/compose.remote-db.yaml")
        export SPIDER_STORAGE_DB_PASSWORD="$DB_PASSWORD"
    fi
    cd "$compose_dir"
    SPIDER_PULL_POLICY=missing \
    SPIDER_STORAGE_IMAGE_REF="spider-bench/storage:$t" \
    SPIDER_SCHEDULER_IMAGE_REF="spider-bench/scheduler:$t" \
    SPIDER_WORKER_IMAGE_REF="spider-bench/worker:$t" \
    SPIDER_WORKER_LIBRARY_DIR="$stage/tdl_packages" \
    BENCH_STAMP_DIR="$stamp_dir" \
        docker compose --project-name "$project" --env-file "$envfile" \
        --file compose.yaml --file compose.local.yaml --file "$here/compose.bench.yaml" \
        "${remote_files[@]}" up --detach --wait --wait-timeout 300
    # Verify the effective configuration and record provenance.
    local cfg; cfg="$(docker exec "${project}-spider-storage-1" cat /etc/spider/storage.yaml)"
    if [[ -n "$remote_db" ]]; then
        grep -q "host: \"$DB_HOST\"" <<<"$cfg" && grep -q "port: $DB_PORT" <<<"$cfg" \
            || { echo "remote DB address not applied" >&2; exit 4; }
        [[ -z "$(docker ps -q --filter "name=${project}-spider-database")" ]] \
            || { echo "local database is running" >&2; exit 4; }
    fi
    grep -q "early_publication: $flag" <<<"$cfg" || { echo "flag not applied" >&2; exit 4; }
    {
        echo "--- storage.yaml"; echo "$cfg"
        echo "--- scheduler.yaml"; docker exec "${project}-spider-scheduler-1" cat /etc/spider/scheduler.yaml
        echo "--- images"; docker ps --format '{{.Names}} {{.Image}}'
        echo "--- workers"; docker ps --filter "name=${project}-spider-worker" -q | wc -l
    } > "$state_dir/$id.deploy.txt"
    sleep 5
    echo "stack $id up: $(grep ENDPOINT "$state_dir/$id.env")"
}

cmd_down() {
    local id="${1:?stack id}"
    local project="spider-bench-${id}"
    cd "$compose_dir"
    local envfile="$state_dir/$id.compose.env"
    SPIDER_WORKER_LIBRARY_DIR="$stage/tdl_packages" BENCH_STAMP_DIR="$out/stamps/$id" \
        docker compose --project-name "$project" --env-file "$envfile" \
        --file compose.yaml --file compose.local.yaml --file "$here/compose.bench.yaml" \
        down --volumes --remove-orphans
    rm -rf "$out/stamps/$id"
}

case "${1:-}" in
    build) cmd_build ;;
    up) shift; cmd_up "$@" ;;
    down) shift; cmd_down "$@" ;;
    *) sed -n 2,12p "$0"; exit 2 ;;
esac
