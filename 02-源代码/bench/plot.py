#!/usr/bin/env python3
"""plot.py -- figures for the report, from results/table*.csv."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})

C = {"np": "#8a8f98", "scalar": "#c07c1f", "simd": "#1f77b4", "batch": "#2ca02c",
     "ivf": "#d62728", "gather": "#9467bd", "sq8": "#0b6e4f",
     "adapt": "#e377c2", "pq": "#bcbd22"}


def rows(path):
    with open(os.path.join(RES, path)) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- fig 1
def fig_variants():
    fp = os.path.join(RES, "tableA_headline.csv")
    t = rows("tableA_headline.csv" if os.path.exists(fp) else "tableA_latency.csv")
    order = [
        ("V0_numpy_broadcast", "reference: NumPy prototype", "np"),
        ("V1b_numpy_gemv_topk", "reference: BLAS gemv + top-k", "np"),
        ("V3_c_simd", "reference: C kernel, one query", "simd"),
        ("V4_c_simd_batch4", "reference: C kernel, query batch = 4", "batch"),
        ("V7_ivf_p32_reordered", "float32 IVF, nprobe = 32 (recall .95)", "ivf"),
        ("V9_ivf8_p32_r64", "contrib. 1: + SQ8 codes + exact rerank", "sq8"),
        ("V10_ivf8_adaptive", "contrib. 2: + query-adaptive budget", "adapt"),
        ("V11_ivfpq_m32", "contrib. 3: residual PQ (14x smaller)", "pq"),
    ]
    d = {r["variant"]: r for r in t}
    base = fnum(d["V0_numpy_broadcast"]["p50_ms"])
    vals = [fnum(d[k]["p50_ms"]) for k, _, _ in order]
    labels = [lab for _, lab, _ in order]
    colors = [C[c] for _, _, c in order]

    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    y = np.arange(len(vals))
    bars = ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency (ms, log) — median of 3 interleaved rounds, nq=200")
    ax.invert_yaxis()
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2,
                f"{v:.2f} ms  ({base / v:.1f}×)", va="center", fontsize=8)
    ax.set_xlim(right=max(vals) * 5)
    ax.set_title("Latency per query, one thread, recall@10 = 0.95")
    fig.savefig(os.path.join(FIG, "fig1_variants.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig_threads():
    t = rows("tableL_threads_adapt.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    for name, col, mk in (("SQ8 fixed nprobe=32", C["sq8"], "o"),
                          ("SQ8 + adaptive budget", C["adapt"], "s")):
        r = [x for x in t if x["variant"] == name]
        th = [int(x["threads"]) for x in r]
        qps = [fnum(x["qps"]) for x in r]
        p99 = [fnum(x["p99_ms"]) for x in r]
        axes[0].plot(th, qps, mk + "-", color=col, ms=4, label=name)
        axes[1].plot(th, p99, mk + "-", color=col, ms=4, label=name)
    axes[0].set_xlabel("threads")
    axes[0].set_ylabel("throughput (QPS)")
    axes[0].set_title("throughput vs threads")
    axes[1].set_xlabel("threads")
    axes[1].set_ylabel("p99 latency (ms)")
    axes[1].set_title("tail latency vs threads (SLO 5 ms)")
    axes[1].axhline(5.0, ls="--", lw=1, color="gray")
    for ax in axes:
        ax.set_xticks([1, 2, 4, 10])
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Scaling on 4 performance + 6 efficiency cores", y=1.04)
    fig.savefig(os.path.join(FIG, "fig2_threads.png"), bbox_inches="tight")
    plt.close(fig)
    print("ok fig_threads")


# ---------------------------------------------------------------- fig 3
def fig_recall():
    t = rows("tableC_nprobe.csv")
    series = {}
    for r in t:
        series.setdefault(r.get("variant", "ivf"), []).append(
            (int(r["nprobe"]), fnum(r["recall10"]), fnum(r["p50_ms"]), fnum(r["qps"])))
    for v in series:
        series[v].sort()

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0))
    style = [("ivf", C["ivf"], "IVF, float32 lists", "-o"),
             ("ivf8", C["sq8"], "IVF + SQ8 int8 + rerank", "--s")]
    for name, col, lab, mk in style:
        if name not in series:
            continue
        P = [p[0] for p in series[name]]
        rec = [p[1] for p in series[name]]
        p50 = [p[2] for p in series[name]]
        qps = [p[3] for p in series[name]]
        axes[0].plot(p50, rec, mk, color=col, label=lab, ms=4, lw=1.4)
        axes[1].plot(P, qps, mk, color=col, label=lab, ms=4, lw=1.4)
        if name == "ivf":
            for i, (x, y, p) in enumerate(zip(p50, rec, P)):
                if i % 2 and i < len(P) - 1:
                    continue
                axes[0].annotate(f"p={p}", (x, y), textcoords="offset points",
                                 xytext=(6, -12 if i % 2 else 8), fontsize=7,
                                 color=col)
    axes[0].axhline(0.95, ls="--", lw=1, color="gray")
    axes[0].text(0.03, 0.955, "target recall 0.95", fontsize=7, color="gray",
                 ha="left", va="bottom", transform=axes[0].transAxes)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("p50 latency (ms, log)")
    axes[0].set_ylabel("recall@10")
    axes[0].set_title("recall vs latency: the two curves coincide point by point")
    axes[0].legend(fontsize=7, loc="lower right", framealpha=0.9)

    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("nprobe (probed lists per query)")
    axes[1].set_ylabel("throughput (QPS)")
    axes[1].set_title("throughput vs nprobe")
    axes[1].legend(fontsize=7, loc="upper left", framealpha=0.9)
    fig.suptitle("IVF accuracy / performance trade-off, 1024 lists, 1M×128, T=4", y=1.03)
    fig.savefig(os.path.join(FIG, "fig3_recall.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig_compile():
    t = rows("tableD_compile.csv")
    b = {r["build"]: fnum(r["p50_ms"]) for r in t}
    order = [k for k in ["O0", "O1", "O2", "O3", "O3native", "O3novec", "Ofast"] if k in b]
    vals = [b[k] for k in order]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    bars = ax.bar(order, vals, color=[C["scalar"] if v > min(vals) * 1.5 else C["simd"] for v in vals])
    ax.set_ylabel("scalar kernel p50 (ms)")
    ax.set_xlabel("clang build flags (same C source, -march=native unless noted)")
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v * 1.02, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_title("What the compiler does on its own (scalar reference kernel, 1 thread)")
    ax.set_ylim(0, max(vals) * 1.15)
    fig.savefig(os.path.join(FIG, "fig4_compile.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 5
def fig_summary():
    """waterfall of end-to-end throughput (QPS @ 10 threads)"""
    tB = rows("tableB_threads.csv")
    tC = rows("tableC_nprobe.csv")
    fp = os.path.join(RES, "tableA_headline.csv")
    tA = {r["variant"]: r for r in rows("tableA_headline.csv" if os.path.exists(fp)
                                       else "tableA_latency.csv")}
    qps_batch = max(fnum(r["qps"]) for r in tB if r["variant"] == "V4_c_simd_batch4")
    qps_ivf = max(fnum(r["qps"]) for r in tC
                  if int(r["nprobe"]) == 32 and r.get("variant", "ivf") == "ivf")
    qps_ivf8 = max(fnum(r["qps"]) for r in tC
                   if int(r["nprobe"]) == 32 and r.get("variant") == "ivf8")
    v0 = fnum(tA["V0_numpy_broadcast"]["p50_ms"])
    v1b = fnum(tA["V1b_numpy_gemv_topk"]["p50_ms"])

    stages = ["V0 NumPy\nprototype\n(1 process)", "V1 NumPy\ngemv+top-k",
              "C NEON batch4\n4 threads", "IVF p=32\nrecall .95, 4 threads",
              "+ SQ8 int8\nrecall .95, 4 threads"]
    qps = [1000 / v0, 1000 / v1b, qps_batch, qps_ivf, qps_ivf8]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bars = ax.bar(stages, qps, color=[C["np"], C["np"], C["batch"], C["ivf"], C["sq8"]])
    ax.set_yscale("log")
    ax.set_ylabel("end-to-end throughput (QPS, log)")
    for bb, q in zip(bars, qps):
        ax.text(bb.get_x() + bb.get_width() / 2, q * 1.08, f"{q:,.0f}", ha="center", fontsize=8)
    ax.set_ylim(1, max(qps) * 3)
    ax.set_title(f"End-to-end throughput of the service: {qps[-1]/qps[0]:.0f}× over the NumPy prototype")
    fig.savefig(os.path.join(FIG, "fig5_summary.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_variants, fig_threads, fig_recall, fig_compile, fig_summary):
        fn()
        print("ok", fn.__name__)
    print("figures -> report/figures/")
