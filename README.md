# ShardSearch

A distributed vector search engine written in Rust. Built in public, milestone by milestone.

**Status: all 6 milestones done.** SIFT1M results are below.

## Architecture

```mermaid
flowchart LR
  C["Client or RAG demo"] -->|gRPC| R["Router and failover coordinator<br/>(stateless)"]
  R -->|"insert: round-robin to one shard<br/>search: fan out to all, merge top-k"| L0 & L1
  subgraph S0["Shard 0 (replicated group)"]
    L0["Leader"] -->|"log entry, acknowledged by min-sync followers"| F0a["Follower"]
    L0 --> F0b["Follower"]
  end
  subgraph S1["Shard 1 (replicated group)"]
    L1["Leader"] --> F1a["Follower"]
    L1 --> F1b["Follower"]
  end
  R -.->|"status every 200 ms, promote, fence, re-attach"| S0
  R -.-> S1
```

Inside every node a write goes `write-ahead log (checksummed, fsync)` then `HNSW index`; on restart the log is replayed.
Global vector ids are `(shard << 32) | local_id`, so the router holds no state.

## Roadmap

| # | Milestone | Status |
|---|---|---|
| 1 | Single-node HNSW from scratch + recall/latency benchmark vs FAISS | done |
| 2 | Write-ahead log, crash recovery, gRPC API | done |
| 3 | Sharding and router (parallel fan-out, top-k merge) | done |
| 4 | Leader/follower replication and failover, kill-a-node test | done |
| 5 | RAG demo, Docker Compose one-command setup, CI | done |
| 6 | Full benchmark (SIFT1M, vs FAISS and Qdrant), architecture diagram | done |

## Milestone 1 results

Setup: 100,000 vectors, 128 dimensions (clustered Gaussian mixture, 256 clusters), 1,000 queries drawn from the same
clusters, k=10, M=16, ef_construction=200, one thread, 2-core x86_64 cloud VM. Ground truth from an exact scan.
Both systems read the same data (`bench --dump` writes the files, `bench/faiss_baseline.py` reads them).
FAISS is measured with one batched call on one thread, so Python call overhead is excluded.

| ef_search | ShardSearch recall@10 | FAISS recall@10 | ShardSearch p50 / p99 (us) | ShardSearch QPS | FAISS QPS |
|---|---|---|---|---|---|
| 10 | 0.8073 | 0.8228 | 26 / 61 | 35,879 | 36,179 |
| 20 | 0.9397 | 0.9394 | 29 / 63 | 31,183 | 25,716 |
| 40 | 0.9907 | 0.9873 | 46 / 90 | 20,097 | 17,840 |
| 80 | 0.9995 | 0.9995 | 73 / 133 | 13,216 | 11,811 |
| 160 | 1.0000 | 0.9999 | 118 / 213 | 8,205 | 6,228 |
| 320 | 1.0000 | 1.0000 | 166 / 272 | 5,909 | 5,178 |

Build: ShardSearch 15.7 s (6,389 inserts/s), FAISS 18.9 s (5,303 inserts/s).

How to read this:
- Recall matches FAISS at every setting, which is the correctness check for the from-scratch implementation.
- Throughput is comparable. ShardSearch is ahead by 10-30% at most settings, but this is a shared VM and FAISS's own
  numbers varied by up to 30% between runs, so the honest summary is parity, not a win. Repeating this on a quiet
  machine with FAISS's C++ API and SIFT1M is planned for milestone 6.

How the first version got slower than FAISS, and what fixed it:
- The first version stored links as `Vec<Vec<Vec<u32>>>` (pointer chasing on every neighbour lookup) and allocated
  fresh heaps on every query. On the data above it was 1.4-2.2x slower than FAISS at ef >= 40.
- Layer-0 links now live in one flat array, search buffers are reused per thread, and neighbour vectors are prefetched
  before their distances are computed. Same graph, same recall, 1.5-2.3x higher throughput.

Correction: an earlier version of this benchmark generated queries from different cluster centres than the data, so
queries sat away from the data and recall looked far lower (0.56 at ef=40 instead of 0.99). Data and queries now share
cluster centres (`datagen::clustered`), with a test that checks it.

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

**Tests (23 unit + 3 end-to-end).** The end-to-end tests start the real server binary and kill it with SIGKILL:
1. Insert 300 vectors, `kill -9`, restart: all 300 are present and searchable.
2. Append a partial record to the log (a crash mid-append), restart: the partial record is dropped (the server reports
   how many bytes), the next insert gets the correct id, and it survives another kill.
3. Eight concurrent writers insert until the server is killed: every insert the server acknowledged is present after
   restart. (Inserts whose reply was lost in the crash may or may not be present, which is correct.)

**Measured on a 2-core cloud VM** (load generator and server share the cores, 128 dimensions, 16 concurrent clients):

| | per second | p50 | p99 |
|---|---|---|---|
| insert, `--sync never` | 3,947 | 3.4 ms | 16 ms |
| insert, `--sync always` | 2,283 | 6.5 ms | 24 ms |
| search over gRPC (50k vectors, default ef) | 10,115 | 1.5 ms | 3.5 ms |

Making every write durable cost about 42% of insert throughput in this setup. Numbers depend on the disk.

**Known limits.**
- The kill tests prove survival of a *process* crash. They cannot prove survival of power loss, which depends on the
  disk honouring fsync.
- There are no snapshots yet, so restart time grows with the number of vectors (replay re-inserts every vector, at
  roughly the original build rate). Snapshots are planned.
- Each insert does its own fsync. Group commit (one fsync for many concurrent inserts) would recover most of the cost.
- Mid-file corruption (bit rot) is treated like a torn tail: replay stops there and the rest is dropped, and the dropped
  byte count is reported at start-up.

## Milestone 3: sharding

A router (`shardsearch-router`) speaks the same gRPC API as a node and spreads the data over N nodes.

- **Global ids:** `(shard index << 32) | local id`. The router stores nothing, so it can be restarted freely.
- **Insert:** round-robin across shards. If a shard refuses the connection, the router tries the next one. If a shard
  *times out*, the router returns the error and does not retry elsewhere, because the first shard may have stored the
  vector and a retry could create a duplicate.
- **Search:** sent to all shards in parallel, then the per-shard top-k lists are merged. The true global top-k always
  lies inside the union of the per-shard top-k, so merging loses nothing.
- **Failures:** by default a search fails with `UNAVAILABLE` if any shard does not answer within the timeout.
  With `--allow-partial` the router answers from the shards that did and reports `shards_failed` in the response.
  `Stats` reports `shards_up` out of `shards_total`.
- **Bad requests** (wrong dimension, NaN) are rejected once, not retried around the cluster.

**Tests (27 unit + 3 single-node + 5 cluster end-to-end).** The cluster tests start real shard and router processes:
inserts spread exactly evenly and every vector is found by its global id; sharded search over 4 shards agrees with an
exact scan (recall above 0.95); a killed shard makes searches fail by default, inserts skip it, and when restarted it
replays its log and its vectors are searchable again; partial mode answers from the survivors and says how many
shards were missing; invalid requests are rejected cleanly.

**Measured** on a 2-core cloud VM (`scripts/cluster.sh N --inserts 40000 --searches 8000 --concurrency 8 --recall 300 --ef 40`).
40,000 vectors, 128 dimensions, k=10, no fsync. The load generator, router and every shard share the same 2 cores.

| setup | insert/s | search/s | search p50 / p99 (us) | recall@10 |
|---|---|---|---|---|
| single node, no router | 3,509 | 9,617 | 769 / 1,908 | 0.9970 |
| router + 1 shard | 3,663 | 6,372 | 1,239 / 2,076 | 0.9973 |
| router + 2 shards | 3,836 | 4,288 | 1,781 / 3,556 | 0.9993 |
| router + 4 shards | 3,748 | 2,327 | 3,344 / 5,952 | 0.9997 |

What this does and does not show:
- **Cost of the router:** one extra gRPC hop adds about 0.5 ms at the median (769 us to 1,239 us).
- **Search throughput falls as shards are added here.** Every query goes to every shard, so total work per query grows
  with the shard count, and on 2 cores nothing runs in parallel. HNSW search time grows only logarithmically with index
  size, so splitting the data does not make each shard's search much cheaper either. Sharding buys *capacity* (data that
  does not fit on one machine) and parallel writes, not faster searches on the same data.
- **Recall rises slightly** (0.9970 to 0.9997) because each shard searches with the same `ef` over a smaller graph.
- **Insert throughput is flat here** because the 2 cores are saturated. See the next table for a machine with free cores.

**Write scaling, measured on a 28-thread machine** (`scripts/cluster.sh N --inserts 100000 --searches 0 --concurrency 32`).
100,000 vectors, 128 dimensions, no fsync. The load generator, router and all shards run on the same machine.

| setup | inserts/s | vs single node | p50 / p99 (ms) |
|---|---|---|---|
| single node, no router | 2,411 | 1.0x | 13.1 / 46.1 |
| router + 4 shards | 8,919 | 3.7x | 2.5 / 11.7 |
| router + 8 shards | 13,664 | 5.7x | 2.3 / 4.1 |

A single node serialises writes behind one lock, so 32 concurrent clients queue up (13 ms median). Each shard has its
own lock, so writes to different shards run in parallel. Scaling is below linear because the router and the load
generator share the same CPUs and every insert pays one extra network hop.

**Known limits.**
- A shard with a single node that is down makes its vectors unavailable until it restarts. Run it as a replicated group (milestone 4) to avoid that.
- The router is a single point of failure, and a search waits for the slowest shard.
- Placement is round-robin, with no rebalancing or resharding. Each shard holds at most 2^32 vectors.

## Milestone 4: replication and failover

Each shard can be a **group** of replicas: one leader, the rest followers. This is primary/backup with epoch fencing,
not Raft. The design in short:

- **Write path.** The leader appends to its own log (not yet visible to searches), sends the entry to the followers,
  and only after `--min-sync` followers (default 1) have acknowledged does it apply the entry to its index and reply
  to the client. An acknowledged write therefore exists on at least two nodes.
- **Epochs.** Every leadership change gets a higher epoch, stored on disk with an atomic rename. Every replicated entry
  records the epoch it was written in. A node rejects anything from a lower epoch, so a leader that was replaced
  (a "zombie") cannot get a write acknowledged: its next write is refused and it steps down.
- **Log repair.** A follower whose log is behind, or has diverged from the leader's, is repaired by finding the last
  entry where both logs agree (binary search over entry epochs), truncating the follower there and streaming the leader's
  entries in batches. The follower rebuilds its index from the log, which is deterministic.
- **Failover.** The router doubles as the coordinator. Each 200 ms it asks every replica for its status. If the leader is
  gone for two ticks it promotes the reachable replica with the most complete log (last entry's epoch, then length) at
  `max_epoch + 1`, fences the others, and re-attaches returning nodes. Searches and inserts through the router wait
  for the new leader instead of failing.
- **Restart.** A restarted node always comes back as unassigned and never serves as a leader until the coordinator
  assigns it, so a node that was down cannot resume an old leadership.

Run it: `REPLICAS=3 scripts/cluster.sh 2 --inserts 20000 --searches 0 --concurrency 32` (2 shards, 3 replicas each).
Nodes take `--replicated --min-sync N`; the router takes replicas joined with `+`:
`--shards http://a:1+http://b:2+http://c:3,http://d:4+http://e:5+http://f:6`.

**What is tested** (`tests/replication.rs`, real processes, kill -9):
- a group elects a leader and every follower ends with the same log;
- kill the leader after acknowledged writes: failover, nothing acknowledged is lost, writes continue;
- kill the leader while 8 writers insert concurrently: every insert that was acknowledged is found afterwards
  (472 acknowledged in one run);
- a killed leader restarts, rejoins as a follower and catches up;
- a deposed leader's write is refused with FAILED_PRECONDITION and its log does not grow;
- two diverged logs of equal length are cut back to the agreement point and replaced, and the contents (not just the
  counters) are checked afterwards.

The replication tests were run 40 times in a row without a failure after one real bug was fixed: with `min-sync 1` on
three nodes the leader commits once one follower acknowledges, which left the third follower behind if writes then
stopped. The coordinator now repairs quiet-period lag.

**Measured** (2-core VM, so the nodes, router and load generator all compete for the same two cores; treat as a rough guide):

| setup | inserts/s |
|---|---|
| one node, no router | 4,930 |
| router + one node | 4,821 |
| router + 3 replicas, `min-sync 1` | 1,093 |

Time from killing the leader to the first successful write through the router was 130 to 210 ms (6 runs, 3 replicas).

**Known limits.** Stated plainly because they matter:
- The router/coordinator is a single process. If it dies, running nodes keep serving, but nobody reacts to the next
  failure until it restarts. It keeps no state, so restarting it is safe. This is the main thing Raft would remove.
- It is not a consensus protocol. A network partition that separates the coordinator from the leader, but not the
  leader from the followers, can cause an unnecessary failover. Epoch fencing keeps the data consistent, but the
  old leader's clients get errors until they reconnect.
- Inserts through the router are **at-least-once** across a failover: if the reply to an insert is lost, retrying may
  store the vector twice. A timed-out insert is deliberately not retried by the router.
- Writes in a group are serialised across the replication round trip, with no batching, hence the lower rate above.
  Group commit is the obvious next step. Catch-up of a far-behind node also blocks writes while it runs.
- With 2 replicas and `min-sync 1`, losing either node stops writes (one node cannot reach a quorum). Use 3 replicas.
  With `min-sync 0` writes continue but an acknowledged write may exist only on the leader.
- Searches go to the leader only, so followers add durability, not search throughput.

## Milestone 5: RAG demo, one-command cluster, CI

```bash
docker compose up --build                              # 2 shards x 3 replicas + router, on localhost:50100
docker compose run --rm rag ingest /corpus             # chunk, embed and insert this README and the proto file
docker compose run --rm rag ask "how does failover work"
docker compose run --rm rag ask --prompt "what is promoted on failover"   # prints an LLM-ready prompt with the context
docker compose kill s1a s2a                            # kill nodes; ask again, the cluster keeps answering
```

Without Docker, `scripts/demo-local.sh` runs the same topology as plain processes, ingests the README and proto file,
asks a question, kills a node in each shard with `kill -9`, asks again and prints the router's election log.

**What the demo is, and is not.** `shardsearch-rag` splits files into chunks, embeds each chunk, inserts the vectors
through the router, and keeps `id -> (file, text)` in a plain text file. `ask` embeds the question, searches the
cluster and prints the matching chunks (or a prompt for a language model; it does not call one). The embedder is
**lexical**: a hashed bag of words and word pairs with crude stemming, no model download and no network. It matches shared
words, not meaning, so "car" will not find "automobile", and on the README it returns topical but not always the best chunk.
It is a stand-in so the pipeline runs anywhere; any model that outputs a fixed-size vector can replace
`rag::embed` (and `--dim`) without touching the search engine. The vector search, replication and failover underneath
are the real parts.

**Docker.** One image holds all binaries. It builds for a generic CPU: the repo's `.cargo/config.toml` uses
`target-cpu=native`, which is right for benchmarking on your own machine but would crash with "illegal instruction"
on a different CPU, so the Dockerfile removes it. For a faster distance kernel on a known CPU, build with
`--build-arg RUSTFLAGS="-C target-cpu=x86-64-v3"`. The compose file's configuration is validated (`docker compose config`),
but I could not run Docker in my development environment, so the image build and the compose run are exercised by the CI
job below and by you, not by me; the same topology and flags were run natively with `scripts/demo-local.sh`.

**CI** (`.github/workflows/ci.yml`): `cargo fmt --check`, build, the whole test suite (unit, crash recovery, sharding,
replication, RAG), clippy (reported, not enforced, since new Rust versions add lints), and a Docker job that brings the
cluster up, runs the RAG demo, kills two nodes and asks again.

## Benchmark on SIFT1M

`bench/sift1m.sh` downloads SIFT1M (1,000,000 vectors, 128 dims, about 160 MB) and writes `bench/results/sift1m.md` with the
CPU model, thread count and commit at the top. It runs three comparisons with the same M (16), efConstruction (200), data and
recall measurement (recall@10 against an exact scan):

- **A. Index alone, in process, one thread:** ShardSearch's `bench` against FAISS HNSW.
- **B. Server over gRPC:** ShardSearch (one node) with 1 and 16 clients.
- **C. Server over gRPC:** Qdrant (in Docker) with 1 and 16 clients. Skipped with `SKIP_QDRANT=1`.

```bash
pip install numpy faiss-cpu h5py qdrant-client     # h5py only if FTP is blocked; qdrant-client only for part C
bench/sift1m.sh
```

### Results (Intel Core i7-14700, 28 threads, 14 GB RAM, Linux; 1M vectors, 1000 queries, M=16, efConstruction=200)

The raw tables are in `bench/results/sift1m.md` and `bench/results/qdrant.txt`. This is one run on one machine, with no
repetitions, so differences of a few percent are within noise.

**A. Index alone, one thread, against FAISS HNSW.** The two reach slightly different recall at the same `ef`, so the fair
comparison is throughput at equal recall (interpolated between the measured points):

| recall@10 | ShardSearch (queries/s) | FAISS, one batched call | FAISS, one call per query |
|---|---|---|---|
| 0.90 | 5,767 | 5,496 (1.05x) | 4,657 (1.24x) |
| 0.95 | 3,692 | 3,577 (1.03x) | 3,149 (1.17x) |
| 0.97 | 2,965 | 2,830 (1.05x) | 2,544 (1.17x) |
| 0.99 | 1,675 | 1,622 (1.03x) | 1,525 (1.10x) |

**Reading:** ShardSearch's query speed is at parity with FAISS's HNSW (3-5% ahead of its best, batched path, which is
inside the noise of a single run). Index build took 669 s against FAISS's 941 s (1.4x faster, one thread each).
At the same `ef` ShardSearch's recall is 0.5 to 1.5 points lower (for example 0.913 against 0.926 at ef=40), so my
graph is a little less accurate per unit of search effort; closing that gap is future work.

**B. ShardSearch server over gRPC (one node, WAL without fsync).** Inserting 1,000,000 vectors with 16 clients ran at
1,152 inserts/s (writes are serialised behind one lock). Searches, with recall measured against an exact scan:

| ef | recall@10 | 1 client: queries/s, p50, p99 | 16 clients: queries/s, p50, p99 |
|---|---|---|---|
| 40 | 0.913 | 1,185 / 0.86 ms / 1.0 ms | 9,922 / 1.5 ms / 2.3 ms |
| 80 | 0.970 | 954 / 1.06 ms / 1.2 ms | 8,569 / 1.8 ms / 2.8 ms |
| 160 | 0.991 | 734 / 1.4 ms / 1.6 ms | 7,009 / 2.2 ms / 3.3 ms |

**C. Qdrant: no speed comparison is claimed.** Qdrant ran with the same M and ef_construct, and it reaches much higher
recall at the same `ef` setting (0.988 at ef=40, where ShardSearch has 0.913). I do not compare its queries per second with
ShardSearch's, because the measurement is not like for like: Qdrant was queried from a Python client, ShardSearch from a
Rust one. Qdrant's median latency was 3.9 ms at ef=10, when the server's own search work is a fraction of a millisecond, and
its 16-client p99 was 50 to 70 ms; that points at the client (Python, one process) as the limit. What the run does show:
Qdrant uploaded and indexed 1M vectors in 78 s using many threads, against ShardSearch's 669 s single-threaded build, and
it is a mature system with features ShardSearch does not have (filtering, quantisation, persistence tuning, a cluster
protocol). A fair speed comparison would use the same client for both; that is not done here.

## Run it

```bash
cargo test --release
cargo run --release --bin bench -- --n 100000 --dim 128 --queries 1000
# real data:
cargo run --release --bin bench -- --base sift_base.fvecs --query sift_query.fvecs
# FAISS baseline on the same data:
cargo run --release --bin bench -- --n 100000 --dim 128 --dump /tmp/syn128
python3 bench/faiss_baseline.py /tmp/syn128_base.fvecs /tmp/syn128_query.fvecs 16 200

# run a 4-shard cluster plus router locally, load it and check recall:
scripts/cluster.sh 4 --inserts 40000 --searches 8000 --concurrency 8 --recall 300 --ef 40

# run a node and load it:
cargo run --release --bin shardsearch-server -- --dir ./data --dim 128 --addr 127.0.0.1:50051
cargo run --release --bin shardsearch-loadgen -- --dim 128 --inserts 5000 --searches 20000 --concurrency 16
```

## Layout

- `src/hnsw.rs`: HNSW index (flat layer-0 links, reusable search buffers, prefetching, diversity-heuristic neighbour selection)
- `src/datagen.rs`: synthetic clustered data shared by the benchmark and load generator
- `src/distance.rs`: auto-vectorized squared L2 kernel
- `src/brute.rs`: exact k-NN for ground truth
- `src/wal.rs`: write-ahead log (checksums, torn-write recovery)
- `src/engine.rs`: index + log, log-then-apply ordering
- `src/service.rs`, `proto/shardsearch.proto`: gRPC service
- `src/bin/bench.rs`: recall@k, p50/p99 latency, QPS for the index alone
- `src/router.rs`: sharding router and failover coordinator (id scheme, fan-out, top-k merge, failure policy, leader election)
- `src/replication.rs`: leader write path, log repair, epoch fencing, the replica RPCs
- `src/bin/shardsearch-server.rs`, `src/bin/shardsearch-router.rs`, `src/bin/shardsearch-loadgen.rs`: node, router, load generator (with recall check)
- `src/rag.rs`, `src/bin/shardsearch-rag.rs`: RAG demo (lexical embedder, chunker, ingest/ask CLI)
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`: one-command cluster and CI
- `bench/sift1m.sh`, `bench/faiss_baseline.py`, `bench/qdrant_baseline.py`: the SIFT1M benchmark and its baselines
- `scripts/cluster.sh`: start a local cluster (`REPLICAS=3` for replicated shards), load it, clean up
- `scripts/demo-local.sh`: the compose cluster plus the RAG demo and a node kill, without Docker
- `tests/crash_recovery.rs`, `tests/sharding.rs`, `tests/replication.rs`, `tests/rag.rs`: end-to-end tests against the real binaries
