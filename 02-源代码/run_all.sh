#!/usr/bin/env bash
# run_all.sh -- one-click reproduction of the whole experiment.
#
#   bash run_all.sh              # full pipeline (build, data, index, GT, verify, bench, figures)
#   SKIP_DATA=1 bash run_all.sh   # reuse data/ + IVF index + ground truth already on disk
#
# Total wall clock on an Apple M5 / 16 GiB: ~8 min with data generation,
# ~6 min with SKIP_DATA=1.  Every number printed is written to results/.
set -euo pipefail
cd "$(dirname "$0")"

echo "=================== 0. environment ==================="
python3 - <<'PY'
import sys, platform, subprocess
import numpy, matplotlib
print("python ", sys.version.split()[0], "| numpy", numpy.__version__, "| matplotlib", matplotlib.__version__)
print("machine", platform.machine(), "| cpus", subprocess.run(["sysctl","-n","hw.ncpu"],capture_output=True,text=True).stdout.strip())
PY
clang --version | head -1

echo "=================== 1. build ==================="
bash build.sh

if [ "${SKIP_DATA:-0}" != "1" ]; then
  echo "=================== 2. dataset ==================="
  python3 bench/gen_data.py

  echo "=================== 3. IVF index ==================="
  python3 bench/build_ivf.py

  echo "=================== 3b. SQ8 side-car tables ==================="
  python3 bench/quantize.py

  echo "=================== 3c. residual PQ codebooks + codes ==================="
  python3 bench/train_pq.py --m 32
fi

echo "=================== 4. exact ground truth ==================="
if [ "${SKIP_DATA:-0}" != "1" ] || [ ! -f data/gt_ids.i32 ]; then
  ./bin/knn_cli --mode simd --base data/base.f32 --n 1000000 --d 128 \
      --query data/query.f32 --nq 1000 --k 10 --threads 4 --reps 1 \
      --dump-ids data/gt_ids.i32 --dump-dist data/gt_dist.f32 \
      --out results/raw/gt_exact.json
  cat results/raw/gt_exact.json
fi

echo "=================== 5. correctness + formal verification ==================="
bash scripts/verify.sh

echo "=================== 6. benchmark ==================="
python3 bench/bench.py

echo "=================== 7. interleaved comparisons (drift-free) ==================="
python3 bench/headline.py      # tableA_headline.csv : all variants, round-robin
python3 bench/levels.py        # tableH_levels.csv   : scalar / SIMD / batch
python3 bench/simd_vs_auto.py  # tableF_simd_vs_auto.csv
python3 bench/prune_analysis.py  # tableI_prune.json : geometric pruning replay

echo "=================== 7a. adaptive budget calibration ==================="
python3 bench/adapt_tune.py    # tableJ_adapt.csv  : (alpha, pmin, pmax) grid on 400 queries
python3 bench/adapt_final.py   # tableK_adapt_final.csv : fixed vs adaptive, 3 rounds

if python3 -c "import faiss" 2>/dev/null; then
  echo "=================== 7b. FAISS cross-check ==================="
  python3 bench/faiss_ref.py   # tableG_faiss.csv
else
  echo "[skip] faiss-cpu not installed -> tableG not regenerated"
fi

echo "=================== 8. figures + tables ==================="
python3 bench/plot.py
python3 bench/make_tables.py

echo "=================== 7b. thread scaling (fixed vs adaptive) ==================="
python3 bench/adapt_threads.py  # tableL_threads_adapt.csv

echo "=================== 9. report rendering ==================="
python3 tools/md2docx.py   # report/报告.md -> report/报告.docx (faithful, no rewriting)

echo "=================== done ==================="
echo "report assets: report/figures/, report/tables.md"
echo "raw data     : results/raw/, results/table*.csv, configs/env.json"
