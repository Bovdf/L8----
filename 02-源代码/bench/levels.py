#!/usr/bin/env python3
"""levels.py -- interleaved measurement of the kernel-level steps (V2/V3/V4).

The report quotes "scalar -> SIMD -> batch" speed-ups, so those three variants
must be measured in the same tight round-robin as the headline table: otherwise
DVFS drift between runs can create an artificial factor of 1.4.
"""
import csv
import json
import os
import statistics
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "raw")
BIN = os.path.join(ROOT, "bin", "knn_cli")
CFG = json.load(open(os.path.join(ROOT, "configs", "config.json")))["dataset"]
N, D, K, NQ, ROUNDS = CFG["n"], CFG["d"], CFG["k"], 200, 3

BASE = ["--base", f"{DATA}/base.f32", "--n", N, "--d", D,
        "--query", f"{DATA}/query.f32", "--nq", NQ, "--k", K,
        "--threads", 1, "--reps", 2]
CASES = [
    ("V2_c_scalar", BASE + ["--mode", "scalar"]),
    ("V3_c_simd", BASE + ["--mode", "simd"]),
    ("V4_c_simd_batch2", BASE + ["--mode", "batch", "--qb", 2]),
    ("V4_c_simd_batch4", BASE + ["--mode", "batch", "--qb", 4]),
]

if __name__ == "__main__":
    acc = {n: [] for n, _ in CASES }
    meta = {}
    for r in range(ROUNDS):
        for name, args in CASES:
            out = os.path.join(RAW, "levels_tmp.json")
            subprocess.run([BIN] + [str(a) for a in args + ["--out", out]],
                           check=True, stdout=subprocess.DEVNULL)
            rec = json.load(open(out))
            acc[name].append(rec["p50_ms"])
            meta[name] = rec
            print(f"round {r+1} {name:20s} p50={rec['p50_ms']:7.3f} ms  bw={rec['effective_bw_gbs']:6.1f} GB/s")
    rows = []
    for name, _ in CASES:
        med = statistics.median(acc[name])
        rows.append({"variant": name, "p50_ms": round(med, 3),
                     "rounds_ms": "/".join(f"{x:.2f}" for x in acc[name]),
                     "spread_pct": round(100 * (max(acc[name]) - min(acc[name])) / med, 1),
                     "bw_gbs": meta[name]["effective_bw_gbs"],
                     "stream_mb_per_query": meta[name]["stream_mb_per_query"],
                     "dist_comps_per_query": meta[name]["dist_comps_per_query"]})
    p = os.path.join(ROOT, "results", "tableH_levels.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    scal = statistics.median(acc["V2_c_scalar"])
    for r in rows:
        print(f"-> {r['variant']:20s} {r['p50_ms']:7.3f} ms  {scal/r['p50_ms']:5.2f}x vs scalar")
