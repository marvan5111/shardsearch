# ShardSearch

A distributed vector search engine written in Rust. Built in public, milestone by milestone.

**Status: milestone 1 of 6** (single-node HNSW, benchmarked against FAISS).

## Roadmap

| # | Milestone | Status |
|---|---|---|
| 1 | Single-node HNSW from scratch + recall/latency benchmark vs FAISS | done |
| 2 | Write-ahead log, crash recovery, gRPC API | next |
| 3 | Sharding and router (parallel fan-out, top-k merge) | |
| 4 | Leader/follower replication and failover, kill-a-node test | |
| 5 | RAG demo, Docker Compose one-command setup, CI | |
| 6 | Full benchmark write-up (SIFT1M, vs FAISS and Qdrant), architecture diagram | |

## Milestone 1 results

Setup: 100,000 vectors, 128 dimensions (clustered Gaussian mixture, 256 clusters), 1,000 queries, k=10,
M=16, ef_construction=200, one thread. Ground truth from exact scan. Same data fed to both systems
(`bench --dump` writes the files; `bench/faiss_baseline.py` reads them).

| ef_search | ShardSearch recall@10 | FAISS recall@10 | ShardSearch p50 / p99 (us) | FAISS p50 / p99 (us) | ShardSearch QPS | FAISS QPS |
|---|---|---|---|---|---|---|
| 10 | 0.2916 | 0.2958 | 27 / 71 | 44 / 117 | 33,089 | 18,237 |
| 40 | 0.5611 | 0.5596 | 70 / 171 | 92 / 220 | 12,762 | 9,275 |
| 160 | 0.8222 | 0.8313 | 196 / 402 | 241 / 457 | 4,840 | 3,836 |
| 320 | 0.9261 | 0.9282 | 367 / 735 | 458 / 848 | 2,628 | 2,064 |

Build: 19 s (5,200 inserts/s) vs FAISS 23 s (4,300 inserts/s).

Caveats, stated plainly:
- Recall matches FAISS within about 0.01 at every ef, which is the correctness check for the implementation.
- The FAISS latency is measured through the Python binding, one query per call, so it includes binding overhead.
  The latency and QPS columns are not yet a fair head-to-head. Milestone 6 repeats this against FAISS's C++ API.
- The synthetic data is deliberately hard (isotropic noise inside clusters), so absolute recall is lower than on real
  embeddings. Milestone 6 reports SIFT1M.

## Run it

```bash
cargo test --release
cargo run --release --bin bench -- --n 100000 --dim 128 --queries 1000
# real data:
cargo run --release --bin bench -- --base sift_base.fvecs --query sift_query.fvecs
# FAISS baseline on the same data:
cargo run --release --bin bench -- --n 100000 --dim 128 --dump /tmp/syn128
python3 bench/faiss_baseline.py /tmp/syn128_base.fvecs /tmp/syn128_query.fvecs 16 200
```

## Layout

- `src/hnsw.rs`: HNSW index (diversity-heuristic neighbour selection, O(1)-reset visited set)
- `src/distance.rs`: auto-vectorized squared L2 kernel
- `src/brute.rs`: exact k-NN for ground truth
- `src/bin/bench.rs`: recall@k, p50/p99 latency, QPS
