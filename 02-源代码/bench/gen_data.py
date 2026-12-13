#!/usr/bin/env python3
"""gen_data.py -- deterministic synthetic vector workload generator.

Emits the exact byte layout the C kernels read:
  data/base.f32    n*d  float32, row-major (one base vector per row)
  data/query.f32   nq*d float32
  data/meta.json   generation parameters + SHA-256 of both files

Data model (documented in the report, section 3.1):
  * `clusters` Gaussian clusters, centre ~ N(0, 0.6^2) in R^d
  * cluster population is Zipf(alpha) distributed -> heavy-tailed list sizes,
    which is what makes an IVF index behave realistically instead of perfectly
  * in-cluster spread sigma = cluster_sigma (clusters overlap, so no free lunch)
  * outlier_ratio of points are uniform noise (hard queries / false neighbours)
  * queries are drawn from the same mixture with a slightly larger sigma, i.e.
    they are *near* the database but not database points themselves
  * the row order of base.f32 is a random permutation (no accidental locality)
"""
import argparse
import hashlib
import json
import os
import numpy as np


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.json")
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--nq", type=int, default=None)
    ap.add_argument("--d", type=int, default=None)
    a = ap.parse_args()

    cfg = json.load(open(a.config))["dataset"]
    n = a.n or cfg["n"]
    nq = a.nq or cfg["nq"]
    d = a.d or cfg["d"]
    C = cfg["clusters"]
    alpha = cfg["zipf_alpha"]
    sigma = cfg["cluster_sigma"]
    outlier = cfg["outlier_ratio"]
    qmult = cfg["query_sigma_mult"]
    seed = cfg["seed"]

    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # --- cluster centres (placed on a shell of radius 0.6 to keep them separable)
    centres = rng.standard_normal((C, d), dtype=np.float64)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 0.60
    centres = centres.astype(np.float32)

    # --- Zipf population: heavy tail, sum == n
    w = 1.0 / np.power(np.arange(1, C + 1, dtype=np.float64), alpha)
    w /= w.sum()
    counts = rng.multinomial(n, w)

    # --- base vectors, generated cluster by cluster
    base = np.empty((n, d), dtype=np.float32)
    pos = 0
    for c in range(C):
        cnt = counts[c]
        if cnt == 0:
            continue
        blk = rng.standard_normal((cnt, d), dtype=np.float32) * sigma + centres[c]
        base[pos:pos + cnt] = blk
        pos = pos + cnt
    assert pos == n

    # --- uniform outliers
    n_out = int(round(outlier * n))
    idx = rng.choice(n, size=n_out, replace=False)
    base[idx] = rng.uniform(-1.0, 1.0, size=(n_out, d)).astype(np.float32)

    # --- random row order (destroy any generation-order locality)
    base = base[rng.permutation(n)]
    np.ascontiguousarray(base).tofile(os.path.join(a.outdir, "base.f32"))

    # --- queries from the same mixture, slightly wider spread
    qc = rng.choice(C, size=nq, p=w)
    queries = (rng.standard_normal((nq, d), dtype=np.float32) * (sigma * qmult)
               + centres[qc])
    idx = rng.random(nq) < outlier
    queries[idx] = rng.uniform(-1.0, 1.0, size=(int(idx.sum()), d)).astype(np.float32)
    np.ascontiguousarray(queries).tofile(os.path.join(a.outdir, "query.f32"))

    meta = {
        "n": n, "d": d, "nq": nq, "dtype": "float32", "layout": "row-major (AoS)",
        "generator": "gen_data.py",
        "params": cfg,
        "files": {
            "base.f32": {"bytes": os.path.getsize(os.path.join(a.outdir, "base.f32")),
                         "sha256": sha256(os.path.join(a.outdir, "base.f32"))},
            "query.f32": {"bytes": os.path.getsize(os.path.join(a.outdir, "query.f32")),
                          "sha256": sha256(os.path.join(a.outdir, "query.f32"))},
        },
        "cluster_sizes": {"min": int(counts.min()), "max": int(counts.max()),
                          "p50": float(np.percentile(counts, 50)),
                          "gini": float(1 - 2 * np.sum(np.sort(w) * np.arange(1, C + 1)) / C)},
    }
    json.dump(meta, open(os.path.join(a.outdir, "meta.json"), "w"), indent=2)
    print(f"[gen_data] base {n}x{d} ({n*d*4/2**20:.0f} MiB), queries {nq}x{d}")
    print(f"[gen_data] cluster sizes min/max/p50 = "
          f"{counts.min()}/{counts.max()}/{np.percentile(counts,50):.0f}")


if __name__ == "__main__":
    main()
