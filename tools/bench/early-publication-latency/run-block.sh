#!/usr/bin/env bash
# Runs one measurement block: fresh stack -> driver -> teardown.
#
#   run-block.sh <true|false> <stack-id> <csv> [poll_ms tick_ms] [-- extra driver args]
#
# The stack is torn down on exit, also on failure. Storage/scheduler logs are saved next to the CSV.
set -o errexit -o nounset -o pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
wt="${SPIDER_WT:-$(cd "$here/../../.." && pwd)}"
out="${BENCH_OUT:-/home/lzh/dev/spider-remote/claude/job-tree-optimization/bench/stack}"
flag="${1:?flag true|false}"; id="${2:?stack id}"; csv="${3:?csv}"; shift 3
poll=1; tick=1
if [[ $# -ge 2 && "$1" != "--" ]]; then poll="$1"; tick="$2"; shift 2; fi
[[ "${1:-}" == "--" ]] && shift

trap '"$here/stack.sh" down "$id" || true' EXIT
"$here/stack.sh" up "$flag" "$id" "$poll" "$tick"
. "$out/state/$id.env"
mkdir -p "$(dirname "$csv")"
"$wt/build/bench-stack/bench-latency-driver" --endpoint "$ENDPOINT" --stamp-dir "$STAMP_DIR" \
    --out "$csv" --flag "$flag" --stack "$id" "$@"
mkdir -p "$out/logs"
for svc in storage scheduler; do
    docker logs "${PROJECT}-spider-$svc-1" 2>&1 | gzip > "$out/logs/$id-$svc.log.gz" || true
done
