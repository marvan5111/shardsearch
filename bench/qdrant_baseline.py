"""Qdrant HNSW baseline over gRPC on the same .fvecs data, same M / ef_construct, same recall measurement.

Needs a running Qdrant (docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant) and `pip install qdrant-client numpy faiss-cpu`.
Prints a table comparable to `shardsearch-loadgen`: per ef, recall@10 and latency / throughput with 1 client and N clients.
Caveat: this client is Python and `shardsearch-loadgen` is Rust, so the queries-per-second of the two are NOT comparable (the
Python client, not the server, is the limit). The recall and the build time are comparable."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import faiss
from qdrant_client import QdrantClient, models

def read_fvecs(path):
    a = np.fromfile(path, dtype=np.int32)
    dim = a[0]
    return a.reshape(-1, dim + 1)[:, 1:].copy().view(np.float32)

base_path, query_path = sys.argv[1], sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else 16
efc = int(sys.argv[4]) if len(sys.argv) > 4 else 200
efs = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "10,20,40,80,160,320").split(",")]
clients = int(sys.argv[6]) if len(sys.argv) > 6 else 16
k = 10
NAME = "bench"

base, queries = read_fvecs(base_path), read_fvecs(query_path)
n, dim = base.shape
print(f"data: n={n}, dim={dim}, queries={len(queries)}, k={k}, M={M}, ef_construct={efc}")

flat = faiss.IndexFlatL2(dim); flat.add(base)
_, truth = flat.search(queries, k)          # exact answers; ids are row numbers, which are also the Qdrant point ids

client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True, timeout=120)
if client.collection_exists(NAME):
    client.delete_collection(NAME)
client.create_collection(
    NAME,
    vectors_config=models.VectorParams(size=dim, distance=models.Distance.EUCLID),
    hnsw_config=models.HnswConfigDiff(m=M, ef_construct=efc),
)
t = time.time()
client.upload_collection(NAME, vectors=base, ids=range(n), batch_size=256, parallel=1)
uploaded = time.time() - t
while client.get_collection(NAME).status != models.CollectionStatus.GREEN:   # GREEN: the HNSW index is built
    time.sleep(1)
built = time.time() - t
print(f"qdrant upload: {uploaded:.1f}s ({n/uploaded:.0f} inserts/s), until index built and green: {built:.1f}s")

def one(q, ef):
    t0 = time.perf_counter()
    r = client.query_points(NAME, query=q.tolist(), limit=k, search_params=models.SearchParams(hnsw_ef=ef, exact=False), with_payload=False)
    return time.perf_counter() - t0, [p.id for p in r.points]

def run(ef, workers):
    for q in queries[:50]:
        one(q, ef)                                              # warm-up
    t_all = time.time()
    if workers == 1:
        out = [one(q, ef) for q in queries]
    else:
        with ThreadPoolExecutor(workers) as pool:
            out = list(pool.map(lambda q: one(q, ef), queries))
    wall = time.time() - t_all
    lat = sorted(x[0] * 1e6 for x in out)
    hits = sum(len(set(ids) & set(truth[i].tolist())) for i, (_, ids) in enumerate(out))
    return hits / (len(queries) * k), len(queries) / wall, lat[len(lat) // 2], lat[int(len(lat) * 0.99)]

print(f"\n| ef | recall@{k} | clients | per second | p50 (us) | p99 (us) |\n|---|---|---|---|---|---|")
for ef in efs:
    for w in (1, clients):
        rec, qps, p50, p99 = run(ef, w)
        print(f"| {ef} | {rec:.4f} | {w} | {qps:.0f} | {p50:.0f} | {p99:.0f} |")
