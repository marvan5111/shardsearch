#!/usr/bin/env bash
# The docker-compose cluster without Docker: 2 shards x 3 replicas + router, then the RAG demo, then kill nodes.
#   scripts/demo-local.sh            (needs `cargo build --release` first)
set -euo pipefail
BIN=${BIN:-./target/release}; BASE=${BASE_PORT:-50300}; DIM=256
tmp=$(mktemp -d); pids=(); names=()
cleanup() { [ ${#pids[@]} -gt 0 ] && kill -9 "${pids[@]}" 2>/dev/null || true; rm -rf "$tmp"; }
trap cleanup EXIT
wait_port() { for _ in $(seq 100); do (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null && return 0; sleep 0.1; done; echo "port $1 never came up" >&2; exit 1; }

spec=""
for g in 1 2; do
  group=""
  for r in 1 2 3; do
    p=$((BASE + g * 10 + r))
    "$BIN/shardsearch-server" --dir "$tmp/s$g$r" --dim $DIM --addr 127.0.0.1:$p --sync always --replicated --min-sync 1 2>/dev/null & pids+=($!); names+=("shard$g-node$r")
    group="$group${group:+"+"}http://127.0.0.1:$p"
  done
  spec="$spec${spec:+,}$group"
done
for g in 1 2; do for r in 1 2 3; do wait_port $((BASE + g * 10 + r)); done; done
"$BIN/shardsearch-router" --addr 127.0.0.1:$BASE --shards "$spec" 2>"$tmp/router.log" & pids+=($!)
wait_port $BASE
export SHARDSEARCH_ADDR=http://127.0.0.1:$BASE SHARDSEARCH_STORE=$tmp/chunks.tsv
Q="how does failover work"

echo "== ingest README.md and the proto file into 2 shards x 3 replicas =="
"$BIN/shardsearch-rag" ingest README.md proto
echo; echo "== ask: $Q =="
"$BIN/shardsearch-rag" ask --k 2 "$Q"

echo; echo "== kill -9 the first node of each shard (one of them may be a leader), wait for failover =="
kill -9 "${pids[0]}" "${pids[3]}"; sleep 3
"$BIN/shardsearch-rag" ask --k 2 "$Q"
echo; echo "== router log (elections) =="; cat "$tmp/router.log"
