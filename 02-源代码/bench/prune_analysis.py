#!/usr/bin/env python3
"""prune_analysis.py -- why the exact radius bound fails on this dataset.

The C scan implements an exact lower bound

    for all x in list L:   ||q - x|| >= ||q - c_L|| - r_L,   r_L = max||x - c_L||

and stops once that bound exceeds the current k-th distance.  On the 1M-vector
set the pruning rate is 0.  This script quantifies the reason offline:

  * the dataset contains 5% uniform outliers, and a *max* radius is set by them,
  * so r_L is of the same order as the query-to-centroid distance,
  * hence the bound is negative for almost every list.

It then replays the same analysis with a robust radius (per-list 99th
percentile, i.e. splitting each list into a core and a 1% tail that is scanned
unconditionally) and reports how many lists the bound would prune.

Prints a JSON blob; used by the report (section 4.8) and by results/tableI.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CFG = json.load(open(os.path.join(ROOT, "configs", "config.json")))["dataset"]
N, D, K = CFG["n"], CFG["d"], CFG["k"]
NL = 1024
PROBE = 32


def main():
    Q = np.fromfile(os.path.join(DATA, "query.f32"), dtype=np.float32).reshape(-1, D)[:1000]
    C = np.fromfile(os.path.join(DATA, "ivf_centroids.f32"), dtype=np.float32).reshape(NL, D)
    off = np.fromfile(os.path.join(DATA, "ivf_offsets.i64"), dtype=np.int64)
    ids = np.fromfile(os.path.join(DATA, "ivf_ids.i32"), dtype=np.int32)
    rmax = np.fromfile(os.path.join(DATA, "ivf_radius.f32"), dtype=np.float32)
    gt_d = np.fromfile(os.path.join(DATA, "gt_dist.f32"), dtype=np.float32).reshape(-1, K)
    base = np.memmap(os.path.join(DATA, "base.f32"), dtype=np.float32, mode="r", shape=(N, D))

    # per-list robust radius: 99th percentile of ||x - c_L||
    r99 = np.empty(NL, dtype=np.float32)
    for L in range(NL):
        s, e = int(off[L]), int(off[L + 1])
        blk = np.asarray(base[ids[s:e]])
        dd = np.sqrt(np.maximum(((blk - C[L]) ** 2).sum(1), 0))
        r99[L] = float(np.percentile(dd, 99))

    cn = (C * C).sum(1)
    qn = (Q * Q).sum(1)
    dc_all = qn[:, None] - 2.0 * (Q @ C.T) + cn[None, :]
    dc_all = np.maximum(dc_all, 0)

    def simulate(radius, label):
        pruned, rows_kept, rows_total = 0, 0, 0
        for qi in range(Q.shape[0]):
            order = np.argsort(dc_all[qi])[:PROBE]
            kth = gt_d[qi, K - 1]
            stop = PROBE
            for pos, L in enumerate(order):
                lb = np.sqrt(dc_all[qi, L]) - radius[L]
                if lb > 0 and lb * lb >= kth:
                    stop = pos
                    break
            pruned += PROBE - stop
            keep = order[:stop]
            rows_kept += int((off[keep + 1] - off[keep]).sum())
            rows_total += int((off[order + 1] - off[order]).sum())
        return {"bound": label,
                "lists_pruned_per_query": round(pruned / Q.shape[0], 2),
                "prune_rate_lists": round(pruned / (Q.shape[0] * PROBE), 4),
                "rows_scanned_frac": round(rows_kept / rows_total, 4),
                "rows_saved_frac": round(1 - rows_kept / rows_total, 4)}

    out = {
        "nprobe": PROBE, "queries": int(Q.shape[0]),
        "radius_max": {"p50": round(float(np.sqrt(np.median(rmax))), 3),
                       "max": round(float(np.sqrt(rmax.max())), 3)},
        "radius_p99": {"p50": round(float(np.median(r99)), 3),
                       "max": round(float(r99.max()), 3)},
        "centroid_dist_sqrt": {"p50": round(float(np.median(np.sqrt(dc_all))), 3),
                               "p05": round(float(np.percentile(np.sqrt(dc_all), 5)), 3)},
        "results": [simulate(rmax, "max radius (exact, as implemented)"),
                    simulate(r99, "p99 radius (core radius, 1% tail scanned anyway)")],
    }
    p = os.path.join(ROOT, "results", "tableI_prune.json")
    json.dump(out, open(p, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("-> results/tableI_prune.json")


if __name__ == "__main__":
    main()
