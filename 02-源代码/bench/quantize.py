#!/usr/bin/env python3
"""quantize.py -- derive the SQ8 (int8) side-car tables for the IVF index.

The base is quantised *per vector* with a symmetric scale
    s_b = max|x| / 127,   code = round(x / s_b)  in [-127, 127]
so that, for a query quantised the same way with scale s_q,

    ||x - q||^2 ~= s_b^2 |code_b|^2 - 2 s_b s_q (code_b . code_q) + s_q^2 |code_q|^2

Only the middle term needs the int8 dot product; the first term is folded into
one float per row (list_s2), the last is a per-query constant.  Ranking is done
on the approximation and the survivors are re-scored in float32 (rerank).

Outputs (reordered order, so an inverted list stays one contiguous stream):
  data/ivf_list_i8.i8    n*d  int8 codes
  data/ivf_list_s.f32    n    per-vector scale s_b
  data/ivf_list_s2.f32   n    s_b^2 * sum(code_b^2)
  data/ivf_radius.f32    nlists  max ||c_L - x|| over x in list L (exact)
  data/ivf_quant_meta.json   sizes, reconstruction error, per-list radii stats

The radius enables exact early termination in the float32 IVF scan:
for every x in list L, ||q-x|| >= ||q-c_L|| - r_L  (triangle inequality).
"""
import argparse
import json
import os
import time

import numpy as np

CH = 50000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.json")
    ap.add_argument("--datadir", default="data")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    n = cfg["dataset"]["n"]
    d = cfg["dataset"]["d"]
    nl = cfg["ivf"]["nlists"]

    base = np.memmap(os.path.join(a.datadir, "base.f32"), dtype=np.float32,
                     mode="r", shape=(n, d))
    order = np.fromfile(os.path.join(a.datadir, "ivf_ids.i32"), dtype=np.int32)
    offsets = np.fromfile(os.path.join(a.datadir, "ivf_offsets.i64"), dtype=np.int64)
    cent = np.fromfile(os.path.join(a.datadir, "ivf_centroids.f32"),
                       dtype=np.float32).reshape(nl, d)
    assert order.size == n and offsets.size == nl + 1 and offsets[-1] == n

    t0 = time.perf_counter()
    codes = np.memmap(os.path.join(a.datadir, "ivf_list_i8.i8"), dtype=np.int8,
                      mode="w+", shape=(n, d))
    scale = np.empty(n, dtype=np.float32)
    s2 = np.empty(n, dtype=np.float32)

    # reconstruction error (relative, L2) on a strided sample
    samp = np.arange(0, n, max(1, n // 20000))
    err = []

    for s in range(0, n, CH):
        e = min(n, s + CH)
        blk = base[order[s:e]]
        mx = np.abs(blk).max(1)
        mx[mx == 0] = 1.0
        sc = (mx / 127.0).astype(np.float32)
        q = np.rint(blk / sc[:, None])
        np.clip(q, -127, 127, out=q)
        qi = q.astype(np.int8)
        codes[s:e] = qi
        scale[s:e] = sc
        s2[s:e] = (sc * sc) * (qi.astype(np.int32).astype(np.float32) ** 2).sum(1)
        # relative reconstruction error for the sampled rows inside this chunk
        lo, hi = np.searchsorted(samp, [s, e])
        idx = samp[lo:hi]
        if idx.size:
            rec = qi[idx - s].astype(np.float32) * sc[idx - s][:, None]
            num = np.linalg.norm(rec - blk[idx - s], axis=1)
            den = np.linalg.norm(blk[idx - s], axis=1)
            err.append(num / np.maximum(den, 1e-9))
    codes.flush()
    scale.tofile(os.path.join(a.datadir, "ivf_list_s.f32"))
    s2.tofile(os.path.join(a.datadir, "ivf_list_s2.f32"))

    # ---- per-list radius: max ||x - c_L|| (exact, float32) -------------------
    t1 = time.perf_counter()
    radius = np.empty(nl, dtype=np.float32)
    cn = (cent * cent).sum(1)
    for L in range(nl):
        s, e = int(offsets[L]), int(offsets[L + 1])
        best = 0.0
        for b in range(s, e, CH):
            bb = min(e, b + CH)
            blk = np.asarray(base[order[b:bb]])
            dd = (blk * blk).sum(1) - 2.0 * (blk @ cent[L]) + cn[L]
            best = max(best, float(dd.max()))
        radius[L] = max(best, 0.0)
    radius.tofile(os.path.join(a.datadir, "ivf_radius.f32"))
    t2 = time.perf_counter()

    err = np.concatenate(err) if err else np.array([0.0])
    meta = {
        "n": n, "d": d, "nlists": nl, "levels": 255,
        "scheme": "symmetric per-vector int8, s = max|x|/127",
        "recon_rel_err": {"mean": float(err.mean()), "p50": float(np.percentile(err, 50)),
                          "p95": float(np.percentile(err, 95)),
                          "max": float(err.max())},
        "radius": {"min": float(radius.min()), "p50": float(np.percentile(radius, 50)),
                   "p95": float(np.percentile(radius, 95)), "max": float(radius.max()),
                   "sqrt_p50": float(np.sqrt(np.percentile(radius, 50)))},
        "bytes": {"f32_lists": n * d * 4, "i8_lists": n * d * 1,
                  "side_cars": n * 8 + nl * 4},
        "build_time_s": {"quantize": round(t1 - t0, 3), "radius": round(t2 - t1, 3),
                         "total": round(t2 - t0, 3)},
    }
    json.dump(meta, open(os.path.join(a.datadir, "ivf_quant_meta.json"), "w"), indent=2)
    print(f"[quant] int8 lists written in {meta['build_time_s']['quantize']}s, "
          f"radius {meta['build_time_s']['radius']}s")
    print(f"[quant] recon rel err mean={err.mean():.5f} p95={np.percentile(err,95):.5f}")
    print(f"[quant] radius sqrt p50={np.sqrt(np.percentile(radius,50)):.3f} "
          f"max={np.sqrt(radius.max()):.3f}")


if __name__ == "__main__":
    main()
