#!/usr/bin/env python3
"""bench.py -- one harness for every measurement in the report.

Produces (all under results/):
  raw/*.json        one record per (variant, config) run, emitted by knn_cli
  tableA_latency.csv    single-thread latency (nq=200)
  tableB_threads.csv    throughput / latency vs thread count (nq=1000)
  tableC_nprobe.csv     recall@10 vs nprobe vs latency (nq=1000, T=10)
  tableD_compile.csv    compiler / auto-vectorisation sweep (nq=200, T=1)
  recall.csv            recall@10 deltas against exact ground truth
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "raw")
BIN = os.path.join(ROOT, "bin", "knn_cli")


def run_cli(args, out_name=None):
    cmd = [BIN] + [str(a) for a in args]
    out = os.path.join(RAW, out_name or "tmp.json")
    cmd += ["--out", out]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    rec = json.load(open(out))
    rec["wall_s_incl_io"] = round(time.perf_counter() - t0, 3)
    return rec


def base_args(n, d, nq, k, reps):
    return ["--base", f"{DATA}/base.f32", "--n", n, "--d", d,
            "--query", f"{DATA}/query.f32", "--nq", nq, "--k", k, "--reps", reps]


def ivf_args(n, d, nq, k, reps, nprobe, indirect=0):
    a = base_args(n, d, nq, k, reps) + ["--mode", "ivf",
        "--ids", f"{DATA}/ivf_ids.i32", "--offsets", f"{DATA}/ivf_offsets.i64",
        "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024,
        "--nprobe", nprobe, "--indirect", indirect]
    if not indirect:
        a += ["--list-vec", f"{DATA}/ivf_list_vec.f32"]
    return a


def ivf8_args(n, d, nq, k, reps, nprobe, rerank=64):
    return base_args(n, d, nq, k, reps) + [
        "--mode", "ivf8",
        "--ids", f"{DATA}/ivf_ids.i32", "--offsets", f"{DATA}/ivf_offsets.i64",
        "--centroids", f"{DATA}/ivf_centroids.f32", "--nlists", 1024,
        "--nprobe", nprobe,
        "--list-i8", f"{DATA}/ivf_list_i8.i8",
        "--list-s2", f"{DATA}/ivf_list_s2.f32",
        "--list-scale", f"{DATA}/ivf_list_s.f32",
        "--rerank", rerank]


def recall_of(ids_path, gt_path, nq, k):
    gt = np.fromfile(gt_path, dtype=np.int32).reshape(nq, k)
    got = np.fromfile(ids_path, dtype=np.int32).reshape(nq, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(gt, got)]))


# ---------------------------------------------------------------- numpy part
def numpy_baselines(n, d, nq, k, data_nq):
    """Three prototype implementations, measured exactly as written.

    V0  broadcast + square   : ((X - q)**2).sum(1)
    V1  BLAS gemv only       : X @ q
    V1b gemv + top-k         : X @ q ; argpartition
    """
    X = np.memmap(f"{DATA}/base.f32", dtype=np.float32, mode="r", shape=(n, d))
    Q = np.fromfile(f"{DATA}/query.f32", dtype=np.float32).reshape(data_nq, d)[:nq]
    res = {}
    lat = []
    for i in range(nq):
        t = time.perf_counter()
        diff = X - Q[i]
        dist = (diff * diff).sum(1)
        np.argpartition(dist, k)[:k]
        lat.append((time.perf_counter() - t) * 1e3)
    res["V0_numpy_broadcast"] = np.array(lat)

    lat = []
    for i in range(nq):
        t = time.perf_counter()
        X @ Q[i]
        lat.append((time.perf_counter() - t) * 1e3)
    res["V1_numpy_gemv"] = np.array(lat)

    lat = []
    for i in range(nq):
        t = time.perf_counter()
        s = X @ Q[i]
        np.argpartition(-s, k)[:k]
        lat.append((time.perf_counter() - t) * 1e3)
    res["V1b_numpy_gemv_topk"] = np.array(lat)
    return res


def summarise(lat, name, extra=None):
    rec = {"variant": name, "p50_ms": round(float(np.percentile(lat, 50)), 4),
           "p95_ms": round(float(np.percentile(lat, 95)), 4),
           "p99_ms": round(float(np.percentile(lat, 99)), 4),
           "mean_ms": round(float(np.mean(lat)), 4),
           "qps_serial": round(1000.0 / float(np.percentile(lat, 50)), 1),
           "nq": len(lat)}
    if extra:
        rec.update(extra)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.json"))
    ap.add_argument("--quick", action="store_true", help="fewer reps, skip sweeps")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    ds, bc = cfg["dataset"], cfg["bench"]
    n, d, nk = ds["n"], ds["d"], ds["k"]
    data_nq = ds["nq"]
    reps = 2 if a.quick else bc["reps"]
    os.makedirs(RAW, exist_ok=True)

    nq_lat = 200          # single-thread latency study
    T_MAIN = 4            # 4 = the number of performance cores on this SoC
    nq_tp = data_nq       # throughput study

    # ---------------------------------------------------------- A: latency
    print("== A: single-thread single-query latency (nq=%d) ==" % nq_lat)
    rowsA = []
    npb = numpy_baselines(n, d, nq_lat, nk, data_nq)
    for name, lat in npb.items():
        rowsA.append(summarise(lat, name, {"threads": "BLAS-default"}))
        print("   %-22s p50=%.2f ms" % (name, np.percentile(lat, 50)))

    # numpy with a single BLAS thread, for a like-for-like comparison
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1")
    code = (
        "import numpy as np,time,json;"
        f"n,d,nq,k={n},{d},{nq_lat},{nk};"
        "X=np.memmap('data/base.f32',dtype=np.float32,mode='r',shape=(n,d));"
        "Q=np.fromfile('data/query.f32',dtype=np.float32).reshape(-1,d)[:nq];"
        "lat=[]\n"
        "for i in range(nq):\n"
        "    t=time.perf_counter(); X@Q[i]; lat.append((time.perf_counter()-t)*1e3)\n"
        "print(json.dumps([float(x) for x in lat]))"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                       capture_output=True, text=True, check=True)
    lat1 = np.array(json.loads(p.stdout))
    rowsA.append(summarise(lat1, "V1_numpy_gemv_1thread", {"threads": 1}))
    print("   V1_numpy_gemv_1thread  p50=%.2f ms" % np.percentile(lat1, 50))

    for tag, args in [
        ("V2_c_scalar", base_args(n, d, nq_lat, nk, reps) + ["--mode", "scalar", "--threads", 1]),
        ("V3_c_simd", base_args(n, d, nq_lat, nk, reps) + ["--mode", "simd", "--threads", 1]),
        ("V4_c_simd_batch4", base_args(n, d, nq_lat, nk, reps) + ["--mode", "batch", "--qb", 4, "--threads", 1]),
        ("V5_c_simd_batch2", base_args(n, d, nq_lat, nk, reps) + ["--mode", "batch", "--qb", 2, "--threads", 1]),
        ("V6_ivf_p16_reordered",
         ivf_args(n, d, nq_lat, nk, reps, 16) + ["--threads", 1]),
        ("V7_ivf_p32_reordered", ivf_args(n, d, nq_lat, nk, reps, 32) + ["--threads", 1]),
        ("V8_ivf_p32_gather_no_reorder", ivf_args(n, d, nq_lat, nk, reps, 32, indirect=1) + ["--threads", 1]),
        ("V9_ivf8_p32_r64", ivf8_args(n, d, nq_lat, nk, reps, 32, 64) + ["--threads", 1]),
        ("V10_ivf8_p32_r128", ivf8_args(n, d, nq_lat, nk, reps, 32, 128) + ["--threads", 1]),
        ("V11_ivf8_p64_r64", ivf8_args(n, d, nq_lat, nk, reps, 64, 64) + ["--threads", 1]),
    ]:
        rec = run_cli(args, f"{tag}.json")
        rowsA.append({"variant": tag, "p50_ms": rec["p50_ms"], "p95_ms": rec["p95_ms"],
                      "p99_ms": rec["p99_ms"], "qps_serial": round(1000.0 / rec["p50_ms"], 1),
                      "threads": 1, "dist_comps_per_query": rec["dist_comps_per_query"],
                      "stream_mb_per_query": rec["stream_mb_per_query"],
                      "bw_gbs": rec["effective_bw_gbs"], "nq": nq_lat})
        print("   %-30s p50=%.3f ms  comps/q=%.0f  bw=%.1f GB/s"
              % (tag, rec["p50_ms"], rec["dist_comps_per_query"], rec["effective_bw_gbs"]))

    write_csv("tableA_latency.csv", rowsA)

    # ---------------------------------------------------- B: thread scaling
    print("== B: thread scaling (nq=%d, reps=%d) ==" % (nq_tp, reps))
    rowsB = []
    threads_sweep = [1, 2, 4, 10] if not a.quick else [1, 4]
    variantsB = {
        "V4_c_simd_batch4": lambda T: base_args(n, d, nq_tp, nk, reps) + ["--mode", "batch", "--qb", 4, "--threads", T],
        "V7_ivf_p32_reordered": lambda T: ivf_args(n, d, nq_tp, nk, reps, 32) + ["--threads", T],
        "V9_ivf8_p32_r64": lambda T: ivf8_args(n, d, nq_tp, nk, reps, 32, 64) + ["--threads", T],
        "V8_ivf_p32_gather": lambda T: ivf_args(n, d, nq_tp, nk, reps, 32, indirect=1) + ["--threads", T],
    }
    for name, mk in variantsB.items():
        for T in threads_sweep:
            rec = run_cli(mk(T), f"B_{name}_T{T}.json")
            rowsB.append({"variant": name, "threads": T, "qps": rec["qps_median"],
                          "p50_ms": rec["p50_ms"], "p95_ms": rec["p95_ms"], "p99_ms": rec["p99_ms"],
                          "bw_gbs": rec["effective_bw_gbs"],
                          "dist_comps_per_query": rec["dist_comps_per_query"]})
            print("   %-22s T=%2d  QPS=%8.1f  p50=%.3f  p99=%.3f  bw=%.1f"
                  % (name, T, rec["qps_median"], rec["p50_ms"], rec["p99_ms"], rec["effective_bw_gbs"]))
    write_csv("tableB_threads.csv", rowsB)

    # --------------------------------------------------------- C: recall
    print("== C: nprobe sweep, recall@10 vs latency (nq=%d, T=%d) ==" % (nq_tp, T_MAIN))
    gt = f"{DATA}/gt_ids.i32"
    if not os.path.exists(gt):
        print("   [skip] ground truth missing, run scripts/ground_truth.sh first")
    rowsC = []
    probes = bc["nprobe_sweep"] if not a.quick else [4, 16, 32]
    for series, mk in [("ivf", lambda P: ivf_args(n, d, nq_tp, nk, reps, P)),
                       ("ivf8", lambda P: ivf8_args(n, d, nq_tp, nk, reps, P, 64))]:
        for P in probes:
            tag = f"C_{series}_p{P}"
            rec = run_cli(mk(P) + ["--threads", T_MAIN,
                          "--dump-ids", f"{DATA}/pred_{tag}.i32"], f"{tag}.json")
            r = recall_of(f"{DATA}/pred_{tag}.i32", gt, nq_tp, nk)
            rowsC.append({"variant": series, "nprobe": P, "recall10": round(r, 4),
                          "qps": rec["qps_median"],
                          "p50_ms": rec["p50_ms"], "p95_ms": rec["p95_ms"], "p99_ms": rec["p99_ms"],
                          "dist_comps_per_query": rec["dist_comps_per_query"],
                          "stream_mb_per_query": rec["stream_mb_per_query"],
                          "bw_gbs": rec["effective_bw_gbs"]})
            print("   %-5s nprobe=%2d  recall@10=%.4f  QPS=%7.1f  p50=%.3f  p99=%.3f  bw=%.1f"
                  % (series, P, r, rec["qps_median"], rec["p50_ms"], rec["p99_ms"],
                     rec["effective_bw_gbs"]))
    write_csv("tableC_nprobe.csv", rowsC)

    # ------------------------------------------------- F: rerank width
    print("== F: rerank width (ivf8, p=32, nq=%d, T=%d) ==" % (nq_tp, T_MAIN))
    rowsF = []
    for R in ([16, 32, 64] if a.quick else [16, 32, 64, 128]):
        tag = f"F_r{R}"
        rec = run_cli(ivf8_args(n, d, nq_tp, nk, reps, 32, R) + ["--threads", T_MAIN,
                      "--dump-ids", f"{DATA}/pred_{tag}.i32"], f"{tag}.json")
        r = recall_of(f"{DATA}/pred_{tag}.i32", gt, nq_tp, nk)
        rowsF.append({"rerank": R, "recall10": round(r, 4), "qps": rec["qps_median"],
                      "p50_ms": rec["p50_ms"], "p99_ms": rec["p99_ms"],
                      "rerank_per_query": rec["rerank_per_query"],
                      "stream_mb_per_query": rec["stream_mb_per_query"]})
        print("   rerank=%3d  recall@10=%.4f  QPS=%7.1f  p50=%.3f ms"
              % (R, r, rec["qps_median"], rec["p50_ms"]))
    write_csv("tableF_rerank.csv", rowsF)

    # ------------------------------------------------- D: compiler sweep
    print("== D: compiler / auto-vectorisation sweep (nq=%d, T=1) ==" % nq_lat)
    rowsD = []
    for tag in ["O0", "O1", "O2", "O3", "O3native", "O3novec", "Ofast"]:
        exe = os.path.join(ROOT, "bin", f"knn_cli_{tag}")
        out = os.path.join(RAW, f"D_scalar_{tag}.json")
        subprocess.run([exe] + [str(x) for x in base_args(n, d, nq_lat, nk, reps)
                                + ["--mode", "scalar", "--threads", 1, "--out", out]],
                       check=True, stdout=subprocess.DEVNULL)
        rec = json.load(open(out))
        rowsD.append({"build": tag, "p50_ms": rec["p50_ms"], "bw_gbs": rec["effective_bw_gbs"]})
        print("   %-9s scalar p50=%.2f ms  bw=%.1f GB/s" % (tag, rec["p50_ms"], rec["effective_bw_gbs"]))
    write_csv("tableD_compile.csv", rowsD)

    # ------------------------------------------------------ E: repeatability
    print("== E: repeatability (independent process per repetition, T=1) ==")
    rowsE = []
    for rep in range(3):
        for name, args in [
            ("V4_c_simd_batch4", base_args(n, d, nq_lat, nk, 3) + ["--mode", "batch", "--qb", 4, "--threads", 1]),
            ("V7_ivf_p32_reordered", ivf_args(n, d, nq_lat, nk, 3, 32) + ["--threads", 1]),
        ]:
            rec = run_cli(args, f"E_{name}_r{rep}.json")
            rowsE.append({"variant": name, "repetition": rep + 1,
                          "p50_ms": rec["p50_ms"], "p99_ms": rec["p99_ms"],
                          "qps": rec["qps_median"]})
    write_csv("tableE_repeatability.csv", rowsE)
    for name in ("V4_c_simd_batch4", "V7_ivf_p32_reordered"):
        v = [r["p50_ms"] for r in rowsE if r["variant"] == name]
        import statistics
        print("   %-22s p50 across 3 processes = %s ms, spread=%.1f%%"
              % (name, "/".join(f"{x:.2f}" for x in v),
                 100 * (max(v) - min(v)) / statistics.median(v)))

    # ----------------------------------------------------------- env record
    env = {
        "host": platform.node(),
        "machine": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "macos": subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
        "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "ncpu": int(subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout),
        "nperf": "4 performance + 6 efficiency cores (Apple M5)",
        "mem_gb": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) // 2**30,
        "cacheline_bytes": int(subprocess.run(["sysctl", "-n", "hw.cachelinesize"], capture_output=True, text=True).stdout),
        "pagesize_bytes": int(subprocess.run(["sysctl", "-n", "hw.pagesize"], capture_output=True, text=True).stdout),
        "compiler": subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dataset": ds,
        "ivf": json.load(open(f"{DATA}/ivf_meta.json")),
    }
    json.dump(env, open(os.path.join(ROOT, "configs", "env.json"), "w"), indent=2)
    print("== env written to configs/env.json ==")


def write_csv(path, rows):
    import csv
    p = os.path.join(ROOT, "results", path)
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("   -> results/%s (%d rows)" % (path, len(rows)))


if __name__ == "__main__":
    main()
