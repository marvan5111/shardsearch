#!/usr/bin/env bash
# Start a local cluster, run the load generator against it, and clean up.
#
#   scripts/cluster.sh SHARDS [loadgen args...]
#
# SHARDS=0 runs a single node with no router (the baseline). SHARDS>=1 runs that many shard nodes plus a router.
# Environment: DIM (128), SYNC (never|always, default never), BASE_PORT (50200), BIN (./target/release),
#   REPLICAS (nodes per shard, default 1; above 1 each shard is a replicated group), MIN_SYNC (follower acks per write, default 1).
# Example: scripts/cluster.sh 4 --inserts 100000 --searches 20000 --concurrency 32 --recall 200 --ef 40
set -euo pipefail
N=${1:?usage: cluster.sh SHARDS [loadgen args...]}; shift
BIN=${BIN:-./target/release}; BASE=${BASE_PORT:-50200}; DIM=${DIM:-128}; SYNC=${SYNC:-never}; R=${REPLICAS:-1}; MIN_SYNC=${MIN_SYNC:-1}
tmp=$(mktemp -d); pids=()
cleanup() { [ ${#pids[@]} -gt 0 ] && kill -9 "${pids[@]}" 2>/dev/null || true; rm -rf "$tmp"; }
trap cleanup EXIT
wait_port() { for _ in $(seq 100); do (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null && return 0; sleep 0.1; done; echo "port $1 never came up" >&2; exit 1; }

if [ "$N" -eq 0 ]; then
  "$BIN/shardsearch-server" --dir "$tmp/n0" --dim "$DIM" --addr 127.0.0.1:$BASE --sync "$SYNC" 2>/dev/null & pids+=($!)
  wait_port $BASE
  echo "== single node, no router =="
else
  list=""; ports=(); extra=()
  [ "$R" -gt 1 ] && extra=(--replicated --min-sync "$MIN_SYNC")
  for i in $(seq "$N"); do
    group=""
    for r in $(seq "$R"); do
      p=$((BASE + (i - 1) * R + r))
      "$BIN/shardsearch-server" --dir "$tmp/s${i}_$r" --dim "$DIM" --addr 127.0.0.1:$p --sync "$SYNC" "${extra[@]}" 2>/dev/null & pids+=($!)
      ports+=($p)
      group="$group${group:+,+}http://127.0.0.1:$p"
    done
    list="$list${list:+,}${group//,+/+}"
  done
  for p in "${ports[@]}"; do wait_port "$p"; done
  "$BIN/shardsearch-router" --addr 127.0.0.1:$BASE --shards "$list" 2>/dev/null & pids+=($!)
  wait_port $BASE
  echo "== router + $N shard(s) x $R replica(s), min-sync $MIN_SYNC =="
fi
"$BIN/shardsearch-loadgen" --addr http://127.0.0.1:$BASE --dim "$DIM" "$@"
