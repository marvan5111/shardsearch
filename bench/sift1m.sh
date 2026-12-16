#!/usr/bin/env bash
# Full benchmark on SIFT1M (1,000,000 base vectors, 128 dims). Writes bench/results/sift1m.md.
#
#   bench/sift1m.sh                 # everything it can run
#   SKIP_QDRANT=1 bench/sift1m.sh   # without Docker/Qdrant
#
# Parts:  A  index alone, in process: ShardSearch (bench) vs FAISS HNSW, 1 thread, same M / efConstruction
#         B  ShardSearch server over gRPC (loadgen), 1 and 16 clients
#         C  Qdrant over gRPC (docker), same data and parameters (its client is Python: compare recall and build time, not QPS)
# Needs: cargo, python3 with numpy faiss-cpu h5py (part A), plus qdrant-client and docker (part C), and ~3 GB RAM.
# Download: the original FTP server first; if FTP is blocked, the same data as an HDF5 file over HTTP (needs h5py).
set -euo pipefail
cd "$(dirname "$0")/.."
M=${M:-16}; EFC=${EFC:-200}; EFS=${EFS:-10,20,40,80,160,320}; CLIENTS=${CLIENTS:-16}; QUERIES=${QUERIES:-1000}
D=bench/data; OUT=${OUT:-bench/results/sift1m.md}; mkdir -p "$D" bench/results
BIN=target/release
cargo build --release --bins 2>&1 | tail -1

# BASE_FILE / QUERY_FILE substitute another dataset (used to smoke-test this script on a small file).
if [ -z "${BASE_FILE:-}" ] && [ ! -f "$D/sift/sift_base.fvecs" ]; then
  mkdir -p "$D/sift"
  echo "downloading SIFT1M: trying the original FTP server first (20 s limit; many networks block FTP)..."
  if curl -fL --connect-timeout 20 --retry 0 -o "$D/sift.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz; then
    tar -xzf "$D/sift.tar.gz" -C "$D"
  else
    echo "FTP failed; using the same dataset over HTTP from ann-benchmarks (501 MB) and converting it to .fvecs"
    [ -f "$D/sift-128-euclidean.hdf5" ] || curl -fL --retry 3 --continue-at - -o "$D/sift-128-euclidean.hdf5" http://ann-benchmarks.com/sift-128-euclidean.hdf5
    python3 - "$D" <<'PY'
import sys, h5py, numpy as np
d = sys.argv[1]
f = h5py.File(f"{d}/sift-128-euclidean.hdf5", "r")
for name, out in (("train", "sift_base.fvecs"), ("test", "sift_query.fvecs")):
    a = np.asarray(f[name], dtype=np.float32)
    n, dim = a.shape
    buf = np.empty((n, dim + 1), dtype=np.float32)
    buf.view(np.int32)[:, 0] = dim          # .fvecs rows: [dim as int32][dim x float32]
    buf[:, 1:] = a
    buf.tofile(f"{d}/sift/{out}")
    print(f"wrote {d}/sift/{out}: {n} x {dim}")
PY
  fi
fi
BASE=${BASE_FILE:-$D/sift/sift_base.fvecs}
QUERY=$D/query_$QUERIES.fvecs
head -c $((QUERIES * 516)) "${QUERY_FILE:-$D/sift/sift_query.fvecs}" > "$QUERY"        # first N queries: 4 + 128*4 = 516 bytes each

{
  echo "# SIFT1M results"
  echo
  echo "- date: $(date -u +%Y-%m-%d)"
  echo "- cpu: $(lscpu | sed -n 's/^Model name:[[:space:]]*//p') ($(nproc) threads), $(free -g | awk '/Mem:/{print $2}') GB RAM, $(uname -sr)"
  echo "- data: SIFT1M, 1,000,000 base vectors, 128 dims, first $QUERIES queries, recall@10 against an exact scan"
  echo "- HNSW: M=$M, efConstruction=$EFC; ShardSearch commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo
} > "$OUT"
section() { { echo; echo "## $1"; echo; } | tee -a "$OUT"; }

section "A. Index alone, in process, 1 thread (ShardSearch bench)"
$BIN/bench --base "$BASE" --query "$QUERY" --m "$M" --efc "$EFC" --ef "$EFS" 2>&1 | tee -a "$OUT"
section "A. FAISS HNSW, same data and parameters, 1 thread"
python3 bench/faiss_baseline.py "$BASE" "$QUERY" "$M" "$EFC" "$EFS" 2>&1 | tee -a "$OUT"

section "B. ShardSearch server over gRPC (one node, no router; inserts with 16 clients, searches with 1 and $CLIENTS clients)"
tmp=$(mktemp -d); pids=()
trap '[ ${#pids[@]} -gt 0 ] && kill -9 "${pids[@]}" 2>/dev/null; docker rm -f shardsearch-bench-qdrant >/dev/null 2>&1; rm -rf "$tmp"' EXIT
$BIN/shardsearch-server --dir "$tmp/n" --dim 128 --addr 127.0.0.1:50651 --m "$M" --efc "$EFC" --sync never 2>/dev/null & pids+=($!)
for _ in $(seq 100); do (exec 3<>/dev/tcp/127.0.0.1/50651) 2>/dev/null && break; sleep 0.1; done
$BIN/shardsearch-loadgen --addr http://127.0.0.1:50651 --base "$BASE" --query "$QUERY" --efs "$EFS" \
  --concurrency 16 --search-concurrency "1,$CLIENTS" --recall "$QUERIES" 2>&1 | tee -a "$OUT"
kill -9 "${pids[@]}"; pids=()

if [ -z "${SKIP_QDRANT:-}" ]; then
  section "C. Qdrant over gRPC, same data, M=$M, ef_construct=$EFC"
  docker run -d --name shardsearch-bench-qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant >/dev/null
  for _ in $(seq 100); do curl -sf http://127.0.0.1:6333/healthz >/dev/null && break; sleep 0.5; done
  docker image inspect qdrant/qdrant --format 'Qdrant image: {{.Id}}' | tee -a "$OUT"
  python3 bench/qdrant_baseline.py "$BASE" "$QUERY" "$M" "$EFC" "$EFS" "$CLIENTS" 2>&1 | tee -a "$OUT"
fi
echo; echo "wrote $OUT"
