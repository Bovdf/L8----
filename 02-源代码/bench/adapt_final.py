#!/usr/bin/env python3
"""Round-robin (drift-free) comparison of the fixed vs adaptive probing budget.

Every variant runs once per round, the rounds are interleaved, and the reported
p50 is the median over rounds.  The adaptive rule is calibrated on queries
[0,400) and the table also reports the held-out slice [400,1000).
"""
import csv
import json
import os
import statistics
import subprocess

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
BIN = os.path.join(ROOT, "bin", "knn_cli")

NQ, K, NCAL = 1000, 10, 400


def run(extra, tag):
    args = [BIN, "--mode", "ivf8", "--base", f"{DATA}/base.f32", "--n", "1000000",
            "--d", "128", "--query", f"{DATA}/query.f32", "--nq", str(NQ),
            "--k", str(K), "--threads", "1", "--ids", f"{DATA}/ivf_ids.i32",
            "--offsets", f"{DATA}/ivf_offsets.i64",
            "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", "1024",
            "--list-vec", f"{DATA}/ivf_list_vec.f32",
            "--list-i8", f"{DATA}/ivf_list_i8.i8", "--list-s2", f"{DATA}/ivf_list_s2.f32",
            "--list-scale", f"{DATA}/ivf_list_s.f32", "--rerank", "64",
            "--reps", "1", "--dump-ids", f"{DATA}/pred_{tag}.i32",
            "--out", f"{RES}/raw/{tag}.json"] + [str(x) for x in extra]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    return json.load(open(f"{RES}/raw/{tag}.json"))


VARIANTS = [
    ("fixed nprobe=32", ["--nprobe", 32]),
    ("adaptive a=1.05 pmin=16 pmax=64", ["--nprobe", 64, "--adapt", 1.05, "--nprobe-min", 16]),
    ("adaptive a=1.10 pmin=16 pmax=64", ["--nprobe", 64, "--adapt", 1.10, "--nprobe-min", 16]),
    ("adaptive a=1.05 pmin=16 pmax=48", ["--nprobe", 48, "--adapt", 1.05, "--nprobe-min", 16]),
    ("adaptive a=1.05 pmin=24 pmax=48", ["--nprobe", 48, "--adapt", 1.05, "--nprobe-min", 24]),
]


def main():
    gt = np.fromfile(f"{DATA}/gt_ids.i32", dtype=np.int32).reshape(NQ, K)
    rounds = {name: [] for name, _ in VARIANTS}
    recs = {}
    for r in range(3):
        for i, (name, extra) in enumerate(VARIANTS):
            tag = f"K_r{r}_v{i}"
            rec = run(extra, tag)
            rounds[name].append(rec)
            ids = np.fromfile(f"{DATA}/pred_{tag}.i32", dtype=np.int32).reshape(NQ, K)
            recs[name] = ids

    rows = []
    for name, _ in VARIANTS:
        med = lambda k: statistics.median([x[k] for x in rounds[name]])
        ids = recs[name]
        r_all = float(np.mean([len(set(x) & set(y)) / K for x, y in zip(gt, ids)]))
        r_ho = float(np.mean([len(set(x) & set(y)) / K for x, y in zip(gt[NCAL:], ids[NCAL:])]))
        scanned = med("nprobe") - med("lists_pruned_per_query")
        rows.append({"variant": name, "p50_ms": round(med("p50_ms"), 3),
                     "p99_ms": round(med("p99_ms"), 3),
                     "rounds_p50": "/".join(f'{x["p50_ms"]:.2f}' for x in rounds[name]),
                     "recall10_all": round(r_all, 4), "recall10_heldout": round(r_ho, 4),
                     "comps_per_query": round(med("dist_comps_per_query")),
                     "lists_scanned": round(scanned, 2),
                     "stream_mb": round(med("stream_mb_per_query"), 1)})
        print(rows[-1], flush=True)

    base = rows[0]
    for row in rows[1:]:
        print(f'  {row["variant"]}: {base["p50_ms"]/row["p50_ms"]:.2f}x faster, '
              f'recall {row["recall10_heldout"]:.4f} vs {base["recall10_heldout"]:.4f}')

    with open(os.path.join(RES, "tableK_adapt_final.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
