#!/usr/bin/env python3
"""faiss_ref.py -- comparison against a mature library on the *same* data.

FAISS 1.16.1 (Johnson, Douze & Jegou, 2019) is the de-facto reference for
similarity search, so it is the natural "related work" baseline:
  * IndexFlatL2           exact scan, SIMD + OpenMP
  * IndexIVFFlat(nlist=1024)  same algorithm class as ours
  * IndexHNSWFlat(M=32)   graph-based, the usual production choice for RAG

The comparison is at the level of *service* metrics: recall@10 against the
float64 exact ground truth, throughput (QPS) and amortised latency when a
batch of 1000 queries is searched with T threads.
"""
import json
import os
import time

import faiss
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CFG = json.load(open(os.path.join(ROOT, "configs", "config.json")))
N, D, K = CFG["dataset"]["n"], CFG["dataset"]["d"], CFG["dataset"]["k"]
NQ = CFG["dataset"]["nq"]
NLIST = CFG["ivf"]["nlists"]
REPS = 3


def load():
    base = np.memmap(os.path.join(DATA, "base.f32"), dtype=np.float32, mode="r", shape=(N, D))
    q = np.fromfile(os.path.join(DATA, "query.f32"), dtype=np.float32).reshape(NQ, D)
    gt = np.fromfile(os.path.join(DATA, "gt_ids.i32"), dtype=np.int32).reshape(NQ, K)
    return base, q, gt


def recall(pred, gt, k=K):
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(gt, pred)]))


def bench(index, q, tag, threads, repeat=REPS):
    faiss.omp_set_num_threads(threads)
    best = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        Dv, I = index.search(q, K)
        best.append((time.perf_counter() - t0) * 1e3)
    ms = min(best)
    return {"library": "faiss", "index": tag, "threads": threads,
            "total_ms": round(ms, 2), "lat_per_query_ms": round(ms / NQ, 4),
            "qps": round(NQ / (ms / 1e3), 1),
            "recall10": round(recall(I, np.fromfile(os.path.join(DATA, "gt_ids.i32"),
                                                    dtype=np.int32).reshape(NQ, K)), 4)}


if __name__ == "__main__":
    base, q, gt = load()
    rows = []

    for T in (1, 4, 10):
        index = faiss.IndexFlatL2(D)
        index.add(np.asarray(base))
        r = bench(index, q, "IndexFlatL2(exact)", T)
        rows.append(r)
        print(r)

    for T in (1, 4):
        qz = faiss.IndexFlatL2(D)
        t0 = time.perf_counter()
        index = faiss.IndexIVFFlat(qz, D, NLIST, faiss.METRIC_L2)
        rng = np.random.default_rng(7 + 1)
        sidx = rng.choice(N, size=min(CFG["ivf"]["kmeans_sample"], N), replace=False)
        index.train(np.asarray(base[sidx]))
        index.add(np.asarray(base))
        index.nprobe = 32
        build = time.perf_counter() - t0
        r = bench(index, q, "IndexIVFFlat(nlist=1024, nprobe=32)", T)
        r["build_s"] = round(build, 2)
        rows.append(r)
        print(r)

    for M, ef in ((32, 64), (32, 128)):
        index = faiss.IndexHNSWFlat(D, M)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = ef
        t0 = time.perf_counter()
        index.add(np.asarray(base))
        build = time.perf_counter() - t0
        r = bench(index, q, f"IndexHNSWFlat(M={M}, efSearch={ef})", 1, repeat=2)
        r["build_s"] = round(build, 2)
        rows.append(r)
        print(r)

    import csv
    p = os.path.join(ROOT, "results", "tableG_faiss.csv")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("-> results/tableG_faiss.csv")
