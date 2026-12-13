#!/usr/bin/env python3
"""Train a residual product quantiser for the inverted lists and encode them.

Why residual: the base set is a mixture of ~2000 clusters, so a codebook trained
on raw vectors spends most of its 256 centroids on separating cluster centres
and reconstructs every vector poorly (measured `rel_err` 33% with m=32).  Each
inverted list, however, contains the members of a *single* coarse cluster, so
the residual `r = x - c_L` is a narrow blob (sigma ~0.06) that 256 centroids per
subspace describe very accurately.

Score decomposition used by the C kernel (`--mode ivfpq`):

    ||q - x||^2 = ||q||^2 - 2 q.c_L - 2 <q, r_hat> + ||x||^2

  * `<q, r_hat> = sum_m <q_m, cb[m][code_m]>`  -> query-side LUT, built once
  * `||x||^2` is stored per row (4 B), so no cross-list bias is introduced
  * `c_L` contributes a per-list constant

Files written (all in the *reordered* order used by ivf_ids.i32 / offsets):

  ivf_pq_codes.u8      n * m bytes
  ivf_pq_s2.f32        n floats          ||x||^2 per row
  ivf_pq_codebook.f32  m * ksub * ds
  ivf_pq_meta.json

Usage:
  python3 bench/train_pq.py [--m 16] [--ksub 256] [--iters 15] [--train 100000]
"""
import argparse
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def kmeans(X, ksub, iters, rng):
    """Plain Lloyd k-means with random-sample init (deterministic)."""
    n = X.shape[0]
    C = X[rng.choice(n, size=ksub, replace=False)].astype(np.float32).copy()
    cn = (C * C).sum(1)
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        d2 = cn[None, :] - 2.0 * (X @ C.T)
        assign = d2.argmin(1).astype(np.int32)
        for j in range(ksub):
            sel = assign == j
            if sel.any():
                C[j] = X[sel].mean(0)
        cn = (C * C).sum(1)
    return C, assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(DATA, "base.f32"))
    ap.add_argument("--list-vec", default=os.path.join(DATA, "ivf_list_vec.f32"))
    ap.add_argument("--centroids", default=os.path.join(DATA, "ivf_centroids.f32"))
    ap.add_argument("--offsets", default=os.path.join(DATA, "ivf_offsets.i64"))
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--nlists", type=int, default=1024)
    ap.add_argument("--m", type=int, default=16, help="number of subspaces")
    ap.add_argument("--ksub", type=int, default=256)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--train", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    assert a.d % a.m == 0
    ds = a.d // a.m
    rng = np.random.default_rng(a.seed)
    t_start = time.time()

    lv = np.memmap(a.list_vec, dtype=np.float32, mode="r", shape=(a.n, a.d))
    cen = np.fromfile(a.centroids, dtype=np.float32).reshape(a.nlists, a.d)
    off = np.fromfile(a.offsets, dtype=np.int64)
    assert off[-1] == a.n

    # ---------------------------------------------------------------- training
    take = np.sort(rng.choice(a.n, size=min(a.train, a.n), replace=False))
    lst = np.searchsorted(off[1:], take, side="right")     # list of each row
    assert (lst < a.nlists).all()
    R = np.asarray(lv[take]) - cen[lst]                    # residuals
    print(f"training on {R.shape[0]} residuals, m={a.m} ds={ds} ksub={a.ksub}", flush=True)
    print(f"  ||x|| median {np.linalg.norm(np.asarray(lv[take]), axis=1).mean():.3f}  "
          f"||r|| mean {np.linalg.norm(R, axis=1).mean():.4f}", flush=True)

    cb = np.zeros((a.m, a.ksub, ds), dtype=np.float32)
    inertia = []
    for m in range(a.m):
        Xs = R[:, m * ds:(m + 1) * ds]
        C, assign = kmeans(Xs, a.ksub, a.iters, rng)
        cb[m] = C
        diff = Xs - C[assign]
        inertia.append(float((diff * diff).sum(1).mean()))
        print(f"  subspace {m:2d}/{a.m}  inertia={inertia[-1]:.6f}", flush=True)
    del R

    # ---------------------------------------------------------------- encoding
    n = a.n
    codes = np.zeros((n, a.m), dtype=np.uint8)
    s2 = np.zeros(n, dtype=np.float32)
    t_enc = time.time()
    for cc in range(a.nlists):
        s, e = int(off[cc]), int(off[cc + 1])
        if e <= s:
            continue
        blk = np.asarray(lv[s:e])
        s2[s:e] = (blk * blk).sum(1)
        res = blk - cen[cc]
        out = codes[s:e]
        for m in range(a.m):
            Xs = res[:, m * ds:(m + 1) * ds]
            C = cb[m]
            d2 = (C * C).sum(1)[None, :] - 2.0 * (Xs @ C.T)
            out[:, m] = d2.argmin(1).astype(np.uint8)
        if cc % 128 == 0:
            print(f"  encoded list {cc}/{a.nlists}", flush=True)
    enc_s = time.time() - t_enc

    # ------------------------------------------------- reconstruction accuracy
    sel = np.sort(rng.choice(n, size=20000, replace=False))
    lst = np.searchsorted(off[1:], sel, side="right")
    sample = np.asarray(lv[sel])
    rec = np.empty_like(sample)
    res = sample - cen[lst]
    for m in range(a.m):
        rec[:, m * ds:(m + 1) * ds] = cb[m][codes[sel, m]]
    # residual-domain error: what actually perturbs the inner product <q, r>
    rerr = np.linalg.norm(res - rec, axis=1)
    rnorm = np.linalg.norm(res, axis=1) + 1e-12
    dist_err = 2.0 * np.linalg.norm(sample, axis=1) * rerr       # |delta d^2|

    codes.tofile(os.path.join(DATA, "ivf_pq_codes.u8"))
    s2.tofile(os.path.join(DATA, "ivf_pq_s2.f32"))
    cb.astype(np.float32).tofile(os.path.join(DATA, "ivf_pq_codebook.f32"))

    meta = {
        "m": a.m, "ksub": a.ksub, "ds": ds, "n": n, "d": a.d,
        "quantiser": "residual (x - centroid of its inverted list)",
        "code_bytes_per_row": a.m, "row_bytes": a.m + 4,
        "index_mb": round(n * (a.m + 4) / 2**20, 1),
        "codebook_kb": round(a.m * a.ksub * ds * 4 / 1024, 1),
        "compression_vs_float32": round(4 * a.d / (a.m + 4), 1),
        "train_rows": int(min(a.train, n)), "iters": a.iters, "seed": a.seed,
        "inertia_mean": round(float(np.mean(inertia)), 7),
        "residual_rel_err_mean": round(float((rerr / rnorm).mean()), 4),
        "residual_rel_err_p95": round(float(np.percentile(rerr / rnorm, 95)), 4),
        "abs_dist_err_mean": round(float(dist_err.mean()), 4),
        "gt_dist_median": 0.969,
        "encode_time_s": round(enc_s, 1),
        "build_time_s": round(time.time() - t_start, 1),
    }
    with open(os.path.join(DATA, "ivf_pq_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
