# ShardSearch

A distributed vector search engine written in Rust. Built in public, milestone by milestone.

**Status: milestone 2 of 6** (durable single node: write-ahead log, crash recovery, gRPC API).

## Roadmap

| # | Milestone | Status |
|---|---|---|
| 1 | Single-node HNSW from scratch + recall/latency benchmark vs FAISS | done |
| 2 | Write-ahead log, crash recovery, gRPC API | done |
| 3 | Sharding and router (parallel fan-out, top-k merge) | next |
| 4 | Leader/follower replication and failover, kill-a-node test | |
| 5 | RAG demo, Docker Compose one-command setup, CI | |
| 6 | Full benchmark write-up (SIFT1M, vs FAISS and Qdrant), architecture diagram | |

## Milestone 1 results

Setup: 100,000 vectors, 128 dimensions (clustered Gaussian mixture, 256 clusters), 1,000 queries, k=10,
M=16, ef_construction=200, one thread, x86_64 Linux. Ground truth from an exact scan. Both systems read the same
data (`bench --dump` writes the files, `bench/faiss_baseline.py` reads them) and both ran on the same machine.

| ef_search | ShardSearch recall@10 | FAISS recall@10 | ShardSearch p50 / p99 (us) | FAISS p50 / p99 (us) | ShardSearch QPS | FAISS QPS |
|---|---|---|---|---|---|---|
| 10 | 0.2916 | 0.2951 | 48 / 100 | 53 / 99 | 19,281 | 14,607 |
| 20 | 0.4131 | 0.4213 | 75 / 149 | 81 / 152 | 12,069 | 10,080 |
| 40 | 0.5611 | 0.5596 | 126 / 246 | 130 / 253 | 7,300 | 6,535 |
| 80 | 0.6899 | 0.7083 | 224 / 409 | 221 / 418 | 4,247 | 4,060 |
| 160 | 0.8222 | 0.8313 | 395 / 709 | 383 / 675 | 2,465 | 2,434 |
| 320 | 0.9261 | 0.9282 | 693 / 1111 | 688 / 1104 | 1,443 | 1,401 |

Build time: ShardSearch 28.7 s (3,482 inserts/s), FAISS 33.2 s (3,013 inserts/s).

What this shows:
- Recall is within about 0.02 of FAISS at every setting, which is the correctness check for the from-scratch implementation.
- Latency and throughput are at parity with FAISS at useful recall levels (ef 80 and above, within about 5%).
  The larger gap at low ef is probably FAISS's Python binding overhead (one call per query), not a real advantage.
  A fair latency comparison needs FAISS's C++ API and is planned for milestone 6.
- The synthetic data is deliberately hard (isotropic noise inside clusters), so absolute recall is lower than on
  real embeddings. Milestone 6 reports SIFT1M.

## Milestone 2: durability and the gRPC API

**How it works.** Every insert is appended to a write-ahead log (`vectors.wal`) before it touches the index, and the
reply is sent only after that. On start-up the log is replayed to rebuild the index. HNSW construction is
deterministic for a given insert order and seed, so the rebuilt index returns identical results (tested).

- **Record format:** length, CRC32 of the payload, then the payload. Recovery replays records in order and stops at the
  first record that is short, the wrong size or fails its checksum. It truncates the log there, so a torn write can
  never sit in front of later writes. A failed append rolls the file back for the same reason.
- **Ordering:** the log lock is held while an insert is logged and applied, so log order equals id order.
- **Sync policy:** `--sync always` (default) fsyncs before acknowledging; `--sync never` leaves flushing to the OS.
- **API (`proto/shardsearch.proto`):** `Insert`, `Search`, `Stats`. Bad input (wrong dimension, NaN, infinity) is
  rejected before it reaches the log.

**Tests (25 unit + 3 end-to-end).** The end-to-end tests start the real server binary and kill it with SIGKILL:
1. Insert 300 vectors, `kill -9`, restart: all 300 are present and searchable.
2. Append a partial record to the log (a crash mid-append), restart: the partial record is dropped (the server reports
   how many bytes), the next insert gets the correct id, and it survives another kill.
3. Eight concurrent writers insert until the server is killed: every insert the server acknowledged is present after
   restart. (Inserts whose reply was lost in the crash may or may not be present, which is correct.)

**Measured on a 2-core cloud VM** (load generator and server share the cores, 128 dimensions, 16 concurrent clients):

| | per second | p50 | p99 |
|---|---|---|---|
| insert, `--sync never` | 3,532 | 3.8 ms | 17 ms |
| insert, `--sync always` | 2,085 | 6.8 ms | 26 ms |
| search over gRPC (50k vectors, default ef) | 7,890 | 1.9 ms | 4.4 ms |

Making every write durable cost about 41% of insert throughput in this setup. Numbers depend on the disk.

**Known limits.**
- The kill tests prove survival of a *process* crash. They cannot prove survival of power loss, which depends on the
  disk honouring fsync.
- There are no snapshots yet, so restart time grows with the number of vectors (replay re-inserts every vector, at
  roughly the original build rate). Snapshots are planned.
- Each insert does its own fsync. Group commit (one fsync for many concurrent inserts) would recover most of the cost.
- Mid-file corruption (bit rot) is treated like a torn tail: replay stops there and the rest is dropped, and the dropped
  byte count is reported at start-up.

## Run it

```bash
cargo test --release
cargo run --release --bin bench -- --n 100000 --dim 128 --queries 1000
# real data:
cargo run --release --bin bench -- --base sift_base.fvecs --query sift_query.fvecs
# FAISS baseline on the same data:
cargo run --release --bin bench -- --n 100000 --dim 128 --dump /tmp/syn128
python3 bench/faiss_baseline.py /tmp/syn128_base.fvecs /tmp/syn128_query.fvecs 16 200

# run a node and load it:
cargo run --release --bin shardsearch-server -- --dir ./data --dim 128 --addr 127.0.0.1:50051
cargo run --release --bin shardsearch-loadgen -- --dim 128 --inserts 5000 --searches 20000 --concurrency 16
```

## Layout

- `src/hnsw.rs`: HNSW index (diversity-heuristic neighbour selection, O(1)-reset visited set)
- `src/distance.rs`: auto-vectorized squared L2 kernel
- `src/brute.rs`: exact k-NN for ground truth
- `src/wal.rs`: write-ahead log (checksums, torn-write recovery)
- `src/engine.rs`: index + log, log-then-apply ordering
- `src/service.rs`, `proto/shardsearch.proto`: gRPC service
- `src/bin/bench.rs`: recall@k, p50/p99 latency, QPS for the index alone
- `src/bin/shardsearch-server.rs`, `src/bin/shardsearch-loadgen.rs`: node and load generator
- `tests/crash_recovery.rs`: kill -9 tests against the real binary
