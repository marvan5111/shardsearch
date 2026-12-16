# SIFT1M results

- date: 2026-12-16
- cpu: Intel(R) Core(TM) i7-14700 (28 threads), 14 GB RAM, Linux 7.0.0-48-generic
- data: SIFT1M, 1,000,000 base vectors, 128 dims, first 1000 queries, recall@10 against an exact scan
- HNSW: M=16, efConstruction=200; ShardSearch commit 2651001


## A. Index alone, in process, 1 thread (ShardSearch bench)

data: fvecs files, n=1000000, dim=128, queries=1000, k=10
index: M=16, ef_construction=200
build: 669.0s (1495 inserts/s)
ground truth (exact scan): 66.3s, 66289 us/query

| ef_search | recall@10 | p50 (us) | p99 (us) | QPS (1 thread) |
|---|---|---|---|---|
| 10 | 0.6862 | 69 | 114 | 14030 |
| 20 | 0.8153 | 111 | 159 | 8957 |
| 40 | 0.9131 | 187 | 255 | 5387 |
| 80 | 0.9692 | 338 | 428 | 3033 |
| 160 | 0.9906 | 624 | 769 | 1647 |
| 320 | 0.9978 | 1169 | 1410 | 886 |

## A. FAISS HNSW, same data and parameters, 1 thread

data: n=1000000, dim=128, queries=1000, k=10
faiss build: 941.4s (1062 inserts/s)

| ef_search | recall@10 | p50 (us) | p99 (us) | QPS (1 thread, per-query calls) | QPS (1 thread, one batched call) |
|---|---|---|---|---|---|
| 10 | 0.7007 | 91 | 159 | 9135 | 13271 |
| 20 | 0.8288 | 132 | 206 | 6693 | 8179 |
| 40 | 0.9255 | 230 | 312 | 4090 | 4767 |
| 80 | 0.9765 | 413 | 510 | 2374 | 2622 |
| 160 | 0.9946 | 767 | 913 | 1311 | 1377 |
| 320 | 0.9990 | 1531 | 1793 | 665 | 680 |

## B. ShardSearch server over gRPC (one node, no router; inserts with 16 clients, searches with 1 and 16 clients)

server: http://127.0.0.1:50651, dim 128, concurrency 16, 0 vectors already stored

| phase | requests | per second | p50 (us) | p99 (us) | max (us) |
|---|---|---|---|---|---|
| insert | 1000000 | 1152 | 14300 | 37399 | 95656 |
| search ef=10 clients=1 | 1000 | 1453 | 701 | 875 | 941 |
| search ef=20 clients=1 | 1000 | 1370 | 747 | 952 | 1063 |
| search ef=40 clients=1 | 1000 | 1185 | 860 | 1002 | 1162 |
| search ef=80 clients=1 | 1000 | 954 | 1055 | 1198 | 1319 |
| search ef=160 clients=1 | 1000 | 734 | 1376 | 1611 | 1898 |
| search ef=320 clients=1 | 1000 | 516 | 1976 | 2279 | 2346 |
| search ef=10 clients=16 | 1000 | 11881 | 1282 | 2028 | 3053 |
| search ef=20 clients=16 | 1000 | 12141 | 1260 | 2041 | 2196 |
| search ef=40 clients=16 | 1000 | 9922 | 1530 | 2313 | 2540 |
| search ef=80 clients=16 | 1000 | 8569 | 1762 | 2792 | 3777 |
| search ef=160 clients=16 | 1000 | 7009 | 2190 | 3267 | 4120 |
| search ef=320 clients=16 | 1000 | 5119 | 2964 | 4437 | 5239 |

server now holds 1000000 vectors (1 of 1 shards answering), WAL 529000012 bytes

| ef | recall@10 (1000 queries, exact scan over 1000000 vectors) |
|---|---|
| 10 | 0.6772 |
| 20 | 0.8137 |
| 40 | 0.9133 |
| 80 | 0.9695 |
| 160 | 0.9905 |
| 320 | 0.9965 |

