"""Vector search experiment: exact k-NN vs simplified HNSW (ef=10, ef=50)."""
import time

import numpy as np

from exact_search import exact_knn
from hnsw import HNSW

N, DIM, N_QUERIES, K, M, SEED = 1000, 64, 10, 10, 8, 42


def make_data(n=N, dim=DIM, nq=N_QUERIES, seed=SEED):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, dim))
    queries = rng.normal(size=(nq, dim))
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return data, queries


def run():
    data, queries = make_data()
    index = HNSW(DIM, M=M, seed=SEED)
    t0 = time.perf_counter()
    index.build(data)
    build_s = time.perf_counter() - t0
    layers = [sum(1 for l in index.levels if l >= i) for i in range(index.max_level + 1)]

    truth, t_exact = [], []
    for q in queries:
        t = time.perf_counter()
        truth.append([i for i, _ in exact_knn(data, q, K)])
        t_exact.append(time.perf_counter() - t)

    rows = [("exact", "-", 1.0, np.mean(t_exact) * 1000, len(data))]
    for ef in (10, 50):
        recalls, times, dists = [], [], []
        for q, gt in zip(queries, truth):
            index.dist_computations = 0
            t = time.perf_counter()
            found = [i for i, _ in index.search(q, k=K, ef=ef)]
            times.append(time.perf_counter() - t)
            dists.append(index.dist_computations)
            recalls.append(len(set(found) & set(gt)) / K)
        rows.append((f"HNSW", ef, float(np.mean(recalls)), np.mean(times) * 1000, float(np.mean(dists))))

    lines = [f"Data: {N} unit vectors, dim={DIM}, {N_QUERIES} queries, seed={SEED}, k={K}, M={M}",
             f"HNSW build time: {build_s:.2f}s; nodes per layer (0..top): {layers}; "
             f"entry point: node {index.entry_point}", "",
             "| method | ef | mean recall@10 | mean query time (ms) | mean distance computations |",
             "|---|---|---|---|---|"]
    for m, ef, rec, ms, dc in rows:
        lines.append(f"| {m} | {ef} | {rec:.3f} | {ms:.3f} | {dc:.0f} |")

    # pick the first query whose greedy descent actually moves away from the entry point
    qi = 0
    for i, q in enumerate(queries):
        tr = []
        index.search(q, k=K, ef=50, trace=tr)
        if any(f"settled on node {n}" in line and n != index.entry_point
               for line in tr for n in range(len(data)) if f"settled on node {n} " in line):
            qi = i
            break
    trace = []
    found = index.search(queries[qi], k=K, ef=50, trace=trace)
    lines += ["", f"HNSW query trace (query {qi}, ef=50):"] + ["  " + t for t in trace]
    exact_ids = truth[qi]
    lines.append(f"  exact top-10 ids      : {exact_ids}")
    lines.append(f"  HNSW  top-10 ids      : {[i for i, _ in found]}")
    out = "\n".join(lines)
    print(out)
    with open("benchmark_results.txt", "w", encoding="utf-8") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    run()
