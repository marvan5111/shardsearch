"""FAISS HNSW baseline on the same .fvecs data as the Rust bench (single thread, same M / ef)."""
import sys, time
import numpy as np
import faiss

def read_fvecs(path):
    a = np.fromfile(path, dtype=np.int32)
    dim = a[0]
    return a.reshape(-1, dim + 1)[:, 1:].copy().view(np.float32)

base_path, query_path = sys.argv[1], sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else 16
efc = int(sys.argv[4]) if len(sys.argv) > 4 else 200
efs = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "10,20,40,80,160,320").split(",")]
k = 10

faiss.omp_set_num_threads(1)
base, queries = read_fvecs(base_path), read_fvecs(query_path)
n, dim = base.shape
print(f"data: n={n}, dim={dim}, queries={len(queries)}, k={k}")

flat = faiss.IndexFlatL2(dim); flat.add(base)
_, truth = flat.search(queries, k)

t = time.time()
idx = faiss.IndexHNSWFlat(dim, M)
idx.hnsw.efConstruction = efc
idx.add(base)
build = time.time() - t
print(f"faiss build: {build:.1f}s ({n/build:.0f} inserts/s)")

print("\n| ef_search | recall@10 | p50 (us) | p99 (us) | QPS (1 thread, per-query calls) | QPS (1 thread, one batched call) |\n|---|---|---|---|---|---|")
for ef in efs:
    idx.hnsw.efSearch = ef
    for q in queries[:50]:
        idx.search(q[None], k)
    lat, hits = [], 0
    t_all = time.time()
    for qi, q in enumerate(queries):
        t = time.perf_counter()
        _, I = idx.search(q[None], k)
        lat.append((time.perf_counter() - t) * 1e6)
        hits += len(set(I[0]) & set(truth[qi]))
    secs = time.time() - t_all
    lat.sort()
    # One call for all queries: no per-query Python overhead, still a single thread.
    t = time.perf_counter()
    idx.search(queries, k)
    batch_qps = len(queries) / (time.perf_counter() - t)
    print(f"| {ef} | {hits/(len(queries)*k):.4f} | {lat[len(lat)//2]:.0f} | {lat[int(len(lat)*0.99)]:.0f} | {len(queries)/secs:.0f} | {batch_qps:.0f} |")
