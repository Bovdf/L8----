#!/usr/bin/env python3
"""Calibrate the query-adaptive probing budget.

For every (alpha, pmin, pmax) the CLI scans lists while
    sqrt(dist(q, centroid_L)) <= alpha * sqrt(dist(q, centroid_first))
i.e. it stops as soon as the coarse neighbourhood stops being dense around the
query.  This script sweeps the grid, measures recall@10 and latency, and writes
`results/tableJ_adapt.csv`.  The rule and its threshold are *calibrated on the
first 400 queries only*; the report quotes the 600 held-out queries.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
BIN = os.path.join(ROOT, "bin", "knn_cli")

NQ, K, NCAL = 1000, 10, 400


def base_args(nprobe, extra):
    return [BIN, "--mode", "ivf8", "--base", f"{DATA}/base.f32", "--n", 1000000,
            "--d", 128, "--query", f"{DATA}/query.f32", "--nq", NQ, "--k", K,
            "--threads", 1, "--ids", f"{DATA}/ivf_ids.i32",
            "--offsets", f"{DATA}/ivf_offsets.i64",
            "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024,
            "--nprobe", nprobe, "--list-vec", f"{DATA}/ivf_list_vec.f32",
            "--list-i8", f"{DATA}/ivf_list_i8.i8", "--list-s2", f"{DATA}/ivf_list_s2.f32",
            "--list-scale", f"{DATA}/ivf_list_s.f32", "--rerank", 64,
            "--reps", 1] + extra


def run(args, tag):
    ids = f"{DATA}/pred_{tag}.i32"
    out = f"{RES}/raw/{tag}.json"
    subprocess.run([str(x) for x in args] + ["--dump-ids", ids, "--out", out],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out)), np.fromfile(ids, dtype=np.int32).reshape(NQ, K)


def main():
    gt = np.fromfile(f"{DATA}/gt_ids.i32", dtype=np.int32).reshape(NQ, K)

    def recall(a):
        return float(np.mean([len(set(x) & set(y)) / K for x, y in zip(gt[:NCAL], a[:NCAL])]))

    rows = []
    rec, a = run(base_args(32, []), "J_fixed32")
    rows.append({"rule": "fixed nprobe=32", "alpha": "", "pmin": "", "pmax": 32,
                 "recall10_cal": round(recall(a), 4), "p50_ms": rec["p50_ms"],
                 "comps_per_query": rec["dist_comps_per_query"],
                 "lists_scanned": 32})
    print(rows[-1])

    for pmax in (32, 48, 64):
        for pmin in (8, 12, 16):
            for alpha in (1.0, 1.05, 1.1, 1.2, 1.4, 1.6):
                tag = f"J_a{alpha}_mn{pmin}_mx{pmax}"
                args = base_args(pmax, ["--adapt", alpha, "--nprobe-min", pmin])
                rec, a = run(args, tag)
                scanned = pmax - rec["lists_pruned_per_query"]
                rows.append({"rule": f"adaptive alpha={alpha}", "alpha": alpha,
                             "pmin": pmin, "pmax": pmax,
                             "recall10_cal": round(recall(a), 4),
                             "p50_ms": rec["p50_ms"],
                             "comps_per_query": rec["dist_comps_per_query"],
                             "lists_scanned": round(scanned, 2)})
                print(rows[-1], flush=True)

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "tableJ_adapt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["recall10_cal"] >= 0.95]
    if ok:
        best = min(ok, key=lambda r: r["comps_per_query"])
        print("\nbest at recall>=0.95 on calibration split:", best)


if __name__ == "__main__":
    main()
