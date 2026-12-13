#!/usr/bin/env python3
"""build_ivf.py -- build a coarse-quantiser (IVF) index with k-means.

Outputs (all consumed by knn_cli --mode ivf):
  data/ivf_list_vec.f32  n*d  base vectors REORDERED so that every inverted
                              list is one contiguous memory range
  data/ivf_ids.i32       n    original id of each reordered vector
  data/ivf_offsets.i64   nlists+1  prefix sums of list lengths
  data/ivf_centroids.f32 nlists*d coarse centroids
  data/ivf_meta.json     parameters, list-size distribution, build time

The reordering is itself an optimisation (memory-layout level): scanning a list
becomes a sequential stream instead of a random gather over 488 MiB.
"""
import argparse
import json
import os
import time
import numpy as np


def kmeans(X, C, iters, seed, verbose=True):
    """Lloyd's algorithm in float32 with BLAS, chunked to stay inside L2/L3."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=C, replace=False)
    cent = X[idx].copy()
    xn = (X * X).sum(1)
    for it in range(iters):
        t0 = time.perf_counter()
        assign = np.empty(n, dtype=np.int32)
        cn = (cent * cent).sum(1)
        for s in range(0, n, 50000):
            e = min(n, s + 50000)
            # ||x-c||^2 = ||x||^2 - 2xc + ||c||^2   (BLAS GEMM, d x C)
            sim = X[s:e] @ cent.T
            sim *= -2.0
            sim += xn[s:e, None]
            sim += cn[None, :]
            assign[s:e] = sim.argmin(1)
        # re-estimate
        newc = np.zeros_like(cent)
        cnt = np.bincount(assign, minlength=C).astype(np.float64)
        np.add.at(newc, assign, X)
        empty = cnt == 0
        newc[~empty] /= cnt[~empty, None]
        newc[empty] = cent[empty]
        shift = np.linalg.norm(newc - cent, axis=1).mean()
        cent = newc.astype(np.float32)
        if verbose:
            print(f"  kmeans iter {it+1:2d}/{iters}: mean shift {shift:.5f} "
                  f"({time.perf_counter()-t0:.1f}s) empty={int(empty.sum())}")
        if shift < 1e-5:
            break
    return cent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.json")
    ap.add_argument("--datadir", default="data")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    n = cfg["dataset"]["n"]
    d = cfg["dataset"]["d"]
    C = cfg["ivf"]["nlists"]
    sample = cfg["ivf"]["kmeans_sample"]
    iters = cfg["ivf"]["kmeans_iters"]
    seed = cfg["ivf"]["seed"]

    base = np.memmap(os.path.join(a.datadir, "base.f32"), dtype=np.float32,
                     mode="r", shape=(n, d))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 1)
    sidx = rng.choice(n, size=min(sample, n), replace=False)
    Xs = np.asarray(base[sidx])
    print(f"[ivf] k-means: {len(sidx)} samples, {C} lists, d={d}")
    cent = kmeans(Xs, C, iters, seed)
    t_train = time.perf_counter() - t0

    # ---- assign every base vector to its nearest centroid (BLAS, chunked)
    t1 = time.perf_counter()
    xnorm = np.empty(n, dtype=np.float32)
    assign = np.empty(n, dtype=np.int32)
    cn = (cent * cent).sum(1)
    for s in range(0, n, 50000):
        e = min(n, s + 50000)
        blk = np.asarray(base[s:e])
        xnorm[s:e] = (blk * blk).sum(1)
        sim = blk @ cent.T
        sim *= -2.0
        sim += xnorm[s:e, None]
        sim += cn[None, :]
        assign[s:e] = sim.argmin(1)
    t_assign = time.perf_counter() - t1

    # ---- reorder so that each list is contiguous
    t2 = time.perf_counter()
    order = np.argsort(assign, kind="stable").astype(np.int32)
    counts = np.bincount(assign, minlength=C)
    offsets = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    lv = np.memmap(os.path.join(a.datadir, "ivf_list_vec.f32"), dtype=np.float32,
                   mode="w+", shape=(n, d))
    CH = 20000
    for s in range(0, n, CH):
        e = min(n, s + CH)
        lv[s:e] = base[order[s:e]]
    lv.flush()
    del lv

    order.tofile(os.path.join(a.datadir, "ivf_ids.i32"))
    offsets.tofile(os.path.join(a.datadir, "ivf_offsets.i64"))
    np.ascontiguousarray(cent).tofile(os.path.join(a.datadir, "ivf_centroids.f32"))
    t_reorder = time.perf_counter() - t2

    # ---- sanity: every list non-empty, sizes match prefix sums
    assert offsets[-1] == n
    assert counts.min() > 0, f"empty list(s): {int((counts==0).sum())}"

    meta = {
        "nlists": C, "n": n, "d": d,
        "kmeans_sample": int(len(sidx)), "kmeans_iters": iters, "seed": seed,
        "build_time_s": {"train": round(t_train, 3), "assign": round(t_assign, 3),
                         "reorder": round(t_reorder, 3),
                         "total": round(t_train + t_assign + t_reorder, 3)},
        "list_sizes": {"min": int(counts.min()), "max": int(counts.max()),
                       "mean": float(counts.mean()),
                       "p50": float(np.percentile(counts, 50)),
                       "p99": float(np.percentile(counts, 99))},
        "fraction_of_base_scanned_at_nprobe_16":
            float(counts[np.argsort(-counts)].cumsum()[16] / n) if C >= 16 else None,
    }
    json.dump(meta, open(os.path.join(a.datadir, "ivf_meta.json"), "w"), indent=2)
    print(f"[ivf] lists min/max/mean = {counts.min()}/{counts.max()}/{counts.mean():.0f}, "
          f"build {meta['build_time_s']['total']}s")


if __name__ == "__main__":
    main()
