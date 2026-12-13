#!/usr/bin/env python3
"""simd_vs_auto.py -- hand-written NEON vs clang -Ofast auto-vectorisation.

Same scalar loop, two ways to vectorise it.  Measured interleaved (round-robin)
so that DVFS drift cannot favour either side, and the -Ofast build is also
checked for numerical sanity (top-10 identity against the exact reference),
because -Ofast relaxes float associativity.
"""
import csv
import json
import os
import statistics
import subprocess

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "raw")
NQ, ROUNDS = 200, 3
CFG = json.load(open(os.path.join(ROOT, "configs", "config.json")))["dataset"]
N, D, K = CFG["n"], CFG["d"], CFG["k"]

BASE = ["--base", f"{DATA}/base.f32", "--n", N, "--d", D,
        "--query", f"{DATA}/query.f32", "--nq", NQ, "--k", K,
        "--threads", 1, "--reps", 2]
CASES = [
    ("scalar_Ofast_autovec", os.path.join(ROOT, "bin", "knn_cli_Ofast"), BASE + ["--mode", "scalar"]),
    ("hand_written_NEON", os.path.join(ROOT, "bin", "knn_cli"), BASE + ["--mode", "simd"]),
]

if __name__ == "__main__":
    acc = {n: [] for n, _, _ in CASES}
    for r in range(ROUNDS):
        for name, exe, args in CASES:
            out = os.path.join(RAW, "simd_vs_auto_tmp.json")
            subprocess.run([exe] + [str(a) for a in args + ["--out", out]],
                           check=True, stdout=subprocess.DEVNULL)
            rec = json.load(open(out))
            acc[name].append(rec["p50_ms"])
            print(f"round {r+1} {name:24s} p50={rec['p50_ms']:.3f} ms  bw={rec['effective_bw_gbs']:.1f} GB/s")
    # numerical sanity of the -Ofast build: identical top-10 on 200 queries?
    subprocess.run([CASES[0][1]] + [str(a) for a in BASE + ["--mode", "scalar", "--reps", 1,
                       "--dump-ids", f"{DATA}/pred_ofast.i32"]], check=True,
                   stdout=subprocess.DEVNULL)
    gt = np.fromfile(os.path.join(DATA, "gt_ids.i32"), dtype=np.int32).reshape(-1, K)[:NQ]
    got = np.fromfile(os.path.join(DATA, "pred_ofast.i32"), dtype=np.int32).reshape(NQ, K)
    rec = float(np.mean([len(set(a) & set(b)) / K for a, b in zip(gt, got)]))

    rows = []
    for name, _, _ in CASES:
        med = statistics.median(acc[name])
        rows.append({"variant": name, "p50_ms": round(med, 3),
                     "rounds_ms": "/".join(f"{x:.2f}" for x in acc[name]),
                     "spread_pct": round(100 * (max(acc[name]) - min(acc[name])) / med, 1)})
        print(f"-> {name:24s} median {med:.3f} ms")
    p = os.path.join(ROOT, "results", "tableF_simd_vs_auto.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        w.writerow({"variant": "recall@10_of_Ofast_build_vs_GT", "p50_ms": round(rec, 4),
                    "rounds_ms": "", "spread_pct": ""})
    print(f"-> -Ofast build recall@10 vs exact GT: {rec:.4f}")
