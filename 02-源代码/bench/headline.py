#!/usr/bin/env python3
"""headline.py -- drift-free headline comparison (interleaved / round-robin).

Absolute latencies on a laptop drift by 20-30% between sessions (DVFS, thermal,
background daemons).  Measuring variant 1..N once, in order, therefore compares
variants measured minutes apart.  This script measures every variant in short
rounds, round-robin, and reports the per-variant *median over rounds*, so a slow
phase hits all variants equally.

Output: results/tableA_headline.csv
"""
import csv
import json
import os
import statistics
import subprocess
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "raw")
BIN = os.path.join(ROOT, "bin", "knn_cli")
CFG = json.load(open(os.path.join(ROOT, "configs", "config.json")))["dataset"]

N, D, K = CFG["n"], CFG["d"], CFG["k"]
NQ = 200
ROUNDS = 3


def cli_p50(args):
    out = os.path.join(RAW, "headline_tmp.json")
    subprocess.run([BIN] + [str(a) for a in args + ["--reps", 2, "--out", out]],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def numpy_p50(kind):
    X = np.memmap(os.path.join(DATA, "base.f32"), dtype=np.float32, mode="r", shape=(N, D))
    Q = np.fromfile(os.path.join(DATA, "query.f32"), dtype=np.float32).reshape(-1, D)[:NQ]
    lat = []
    for i in range(NQ):
        t = time.perf_counter()
        if kind == "v0":
            diff = X - Q[i]
            dist = (diff * diff).sum(1)
            np.argpartition(dist, K)[:K]
        else:
            s = X @ Q[i]
            np.argpartition(-s, K)[:K]
        lat.append((time.perf_counter() - t) * 1e3)
    return float(np.percentile(lat, 50))


BASE = ["--base", f"{DATA}/base.f32", "--n", N, "--d", D,
        "--query", f"{DATA}/query.f32", "--nq", NQ, "--k", K, "--threads", 1]
IVF = ["--mode", "ivf", "--ids", f"{DATA}/ivf_ids.i32", "--offsets", f"{DATA}/ivf_offsets.i64",
       "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024, "--nprobe", 32]
IVF8 = ["--mode", "ivf8", "--ids", f"{DATA}/ivf_ids.i32", "--offsets", f"{DATA}/ivf_offsets.i64",
        "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024,
        "--list-i8", f"{DATA}/ivf_list_i8.i8", "--list-s2", f"{DATA}/ivf_list_s2.f32",
        "--list-scale", f"{DATA}/ivf_list_s.f32", "--rerank", 64]
IVFPQ = ["--mode", "ivfpq", "--ids", f"{DATA}/ivf_ids.i32", "--offsets", f"{DATA}/ivf_offsets.i64",
         "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024, "--nprobe", 32,
         "--pq-codes", f"{DATA}/ivf_pq_codes.u8", "--pq-codebook", f"{DATA}/ivf_pq_codebook.f32",
         "--pq-m", 32, "--pq-s2", f"{DATA}/ivf_pq_s2.f32", "--rerank", 128]

VARIANTS = [
    ("V0_numpy_broadcast", "numpy_v0"),
    ("V1b_numpy_gemv_topk", "numpy_v1b"),
    ("V3_c_simd", BASE + ["--mode", "simd"]),
    ("V4_c_simd_batch4", BASE + ["--mode", "batch", "--qb", 4]),
    ("V7_ivf_p32_reordered", BASE + IVF + ["--list-vec", f"{DATA}/ivf_list_vec.f32"]),
    ("V8_ivf_p32_gather", BASE + IVF + ["--indirect", 1]),
    ("V9_ivf8_p32_r64", BASE + IVF8 + ["--nprobe", 32]),
    ("V10_ivf8_adaptive", BASE + IVF8 + ["--nprobe", 64, "--adapt", 1.05, "--nprobe-min", 16]),
    ("V11_ivfpq_m32", BASE + IVFPQ),
]

if __name__ == "__main__":
    acc = {name: [] for name, _ in VARIANTS}
    extra = {}
    for r in range(ROUNDS):
        for name, spec in VARIANTS:
            if isinstance(spec, str):
                p50 = numpy_p50("v0" if spec == "numpy_v0" else "v1b")
                extra[name] = {"nq": NQ, "threads": 1}
            else:
                rec = cli_p50(spec)
                p50 = rec["p50_ms"]
                extra[name] = {"dist_comps_per_query": rec["dist_comps_per_query"],
                               "stream_mb_per_query": rec["stream_mb_per_query"],
                               "bw_gbs": rec["effective_bw_gbs"], "threads": 1,
                               "p95_ms": rec["p95_ms"], "nq": NQ}
            acc[name].append(p50)
            print(f"round {r+1} {name:26s} p50={p50:.3f} ms", flush=True)

    rows = []
    ref = statistics.median(acc["V0_numpy_broadcast"])
    for name, _ in VARIANTS:
        med = statistics.median(acc[name])
        row = {"variant": name, "p50_ms": round(med, 4),
               "rounds_ms": "/".join(f"{x:.3f}" for x in acc[name]),
               "spread_pct": round(100 * (max(acc[name]) - min(acc[name])) / med, 1),
               "speedup_vs_V0": round(ref / med, 2)}
        row.update({k: v for k, v in extra.get(name, {}).items() if k in
                    ("dist_comps_per_query", "stream_mb_per_query", "bw_gbs")})
        rows.append(row)
        print(f"-> {name:26s} median p50={med:8.3f} ms  {ref/med:6.2f}x  rounds={row['rounds_ms']}")

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    p = os.path.join(ROOT, "results", "tableA_headline.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("-> results/tableA_headline.csv")
