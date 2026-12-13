#!/usr/bin/env python3
"""make_tables.py -- render the CSV results as markdown tables for the report."""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def rows(p):
    with open(os.path.join(RES, p)) as f:
        return list(csv.DictReader(f))


def num(x, nd=2):
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def md_table(header, body, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(align) + " |"]
    for r in body:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


NICE = {
    "V0_numpy_broadcast": "V0 NumPy 原型 `((X-q)**2).sum(1)`",
    "V1_numpy_gemv": "V1 NumPy `X@q`（BLAS gemv）",
    "V1b_numpy_gemv_topk": "V1b NumPy `X@q` + argpartition（含 top-k）",
    "V1_numpy_gemv_1thread": "V1′ NumPy `X@q`，BLAS 单线程",
    "V2_c_scalar": "V2 C 标量循环（-O3 -march=native）",
    "V3_c_simd": "V3 C NEON 单查询",
    "V4_c_simd_batch4": "V4 C NEON 查询批 =4（寄存器复用）",
    "V5_c_simd_batch2": "V4′ C NEON 查询批 =2",
    "V6_ivf_p16_reordered": "V5 IVF nprobe=16（链表已重排）",
    "V7_ivf_p32_reordered": "V6 IVF nprobe=32（链表已重排）",
    "V8_ivf_p32_gather_no_reorder": "V6′ IVF nprobe=32（链表未重排，随机 gather）",
}


def main():
    lines = []
    # ---- headline: interleaved round-robin measurement (drift-free)
    H = rows("tableA_headline.csv")
    body = [[NICE.get(r["variant"], r["variant"]), num(r["p50_ms"], 3), r["rounds_ms"],
             r["spread_pct"] + "%", r["speedup_vs_V0"] + "×",
             num(r["dist_comps_per_query"], 0) if r.get("dist_comps_per_query") else "1,000,000",
             num(r["stream_mb_per_query"], 1) if r.get("stream_mb_per_query") else "488.3",
             num(r["bw_gbs"], 1) if r.get("bw_gbs") else "—"] for r in H]
    lines.append("### 表 A 主对比：交错测量的单查询延迟（T=1，nq=200，三轮 round-robin 取中位数）\n")
    lines.append(md_table(["实现", "p50 (ms)", "三轮 p50", "极差", "较 V0 加速",
                           "距离计算/查询", "DRAM 流量/查询 (MiB)", "有效带宽 (GB/s)"], body,
                          ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")

    A = rows("tableA_latency.csv")
    base = float([r for r in A if r["variant"] == "V0_numpy_broadcast"][0]["p50_ms"])
    body = []
    for r in A:
        v = float(r["p50_ms"])
        body.append([NICE.get(r["variant"], r["variant"]), r.get("threads", "1"),
                     num(v), num(r["p95_ms"]), f"{base/v:.1f}×",
                     num(r.get("dist_comps_per_query", ""), 0) if r.get("dist_comps_per_query") else "—",
                     num(r.get("stream_mb_per_query", ""), 1) if r.get("stream_mb_per_query") else "—",
                     num(r.get("bw_gbs", ""), 1) if r.get("bw_gbs") else "—"])
    lines.append("### 表 A 单查询延迟（单线程、nq=200、p50/p95）\n")
    lines.append(md_table(["实现", "线程", "p50 (ms)", "p95 (ms)", "vs V0",
                           "距离计算/查询", "DRAM 流量/查询 (MiB)", "有效带宽 (GB/s)"], body,
                          ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")

    B = rows("tableB_threads.csv")
    for v in dict.fromkeys(r["variant"] for r in B):
        sub = [r for r in B if r["variant"] == v]
        sub.sort(key=lambda r: int(r["threads"]))
        body = [[r["threads"], num(r["qps"], 1), num(r["p50_ms"], 3), num(r["p99_ms"], 3),
                 num(r["bw_gbs"], 1)] for r in sub]
        lines.append(f"### 表 B-{v} 线程扩展（nq=1000）\n")
        lines.append(md_table(["线程数", "QPS", "p50 (ms)", "p99 (ms)", "有效带宽 (GB/s)"], body,
                              ["---:", "---:", "---:", "---:", "---:"]))
        lines.append("")

    C = rows("tableC_nprobe.csv")
    body = [[r["nprobe"], num(r["recall10"], 4), num(r["qps"], 1), num(r["p50_ms"], 3),
             num(r["p95_ms"], 3), num(r["p99_ms"], 3), num(r["dist_comps_per_query"], 0),
             num(r["bw_gbs"], 1)] for r in C]
    lines.append("### 表 C nprobe 扫描：召回率 / 吞吐 / 延迟（T=4）\n")
    lines.append(md_table(["nprobe", "recall@10", "QPS", "p50 (ms)", "p95 (ms)", "p99 (ms)",
                           "距离计算/查询", "有效带宽 (GB/s)"], body,
                          ["---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")

    D = rows("tableD_compile.csv")
    body = [[r["build"], num(r["p50_ms"]), num(r["bw_gbs"], 1)] for r in D]
    lines.append("### 表 D 编译选项扫描（同一份标量 C 源码，单线程、nq=200）\n")
    lines.append(md_table(["编译选项", "p50 (ms)", "有效带宽 (GB/s)"], body,
                          ["---", "---:", "---:"]))
    lines.append("")

    E = rows("tableE_repeatability.csv")
    body = []
    for v in dict.fromkeys(r["variant"] for r in E):
        sub = [float(r["p50_ms"]) for r in E if r["variant"] == v]
        body.append([v, " / ".join(f"{x:.2f}" for x in sub),
                     f"{np.median(sub):.2f}", f"{100*(max(sub)-min(sub))/np.median(sub):.1f}%"])
    lines.append("### 表 E 跨进程重复性（同一配置独立跑 3 次，T=1）\n")
    lines.append(md_table(["实现", "三次 p50 (ms)", "中位数", "极差/中位数"], body,
                          ["---", "---", "---:", "---:"]))
    lines.append("")

    out = os.path.join(ROOT, "report", "tables.md")
    open(out, "w").write("\n".join(lines))
    print("tables -> report/tables.md")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
