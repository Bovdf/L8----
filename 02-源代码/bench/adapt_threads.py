#!/usr/bin/env python3
"""Thread scaling for the two SQ8 configurations (fixed vs adaptive budget).

Writes results/tableL_threads_adapt.csv and feeds fig2_threads.png.
"""
import csv
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
BIN = os.path.join(ROOT, "bin", "knn_cli")
NQ, K = 1000, 10


def run(extra, threads):
    out = os.path.join(RES, "raw", f"L_t{threads}_{extra[1]}.json")
    args = [BIN, "--mode", "ivf8", "--base", f"{DATA}/base.f32", "--n", "1000000",
            "--d", "128", "--query", f"{DATA}/query.f32", "--nq", str(NQ),
            "--k", str(K), "--threads", str(threads), "--ids", f"{DATA}/ivf_ids.i32",
            "--offsets", f"{DATA}/ivf_offsets.i64",
            "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", "1024",
            "--list-vec", f"{DATA}/ivf_list_vec.f32",
            "--list-i8", f"{DATA}/ivf_list_i8.i8", "--list-s2", f"{DATA}/ivf_list_s2.f32",
            "--list-scale", f"{DATA}/ivf_list_s.f32", "--rerank", "64",
            "--reps", "3", "--out", out] + [str(x) for x in extra]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def main():
    rows = []
    for T in (1, 2, 4, 10):
        for name, extra in (("SQ8 fixed nprobe=32", ["--nprobe", 32]),
                            ("SQ8 + adaptive budget",
                             ["--nprobe", 64, "--adapt", 1.05, "--nprobe-min", 16])):
            r = run(extra, T)
            rows.append({"threads": T, "variant": name,
                         "qps": round(r["qps_median"], 1),
                         "p50_ms": round(r["p50_ms"], 3),
                         "p99_ms": round(r["p99_ms"], 3),
                         "bw_gbs": round(r["effective_bw_gbs"], 1)})
            print(rows[-1], flush=True)
    with open(os.path.join(RES, "tableL_threads_adapt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("-> results/tableL_threads_adapt.csv")


if __name__ == "__main__":
    main()
