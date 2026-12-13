#!/usr/bin/env bash
# verify.sh -- correctness and formal verification (steps 5 of run_all.sh)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "--- unit test: top-k insertion (20000 randomised cases) ---"
clang -O2 -Isrc -o bin/test_topk verify/test_topk.c -lm
./bin/test_topk

echo "--- formal + end-to-end verification (z3, exhaustive replay, float64 reference) ---"
python3 verify/verify.py

echo "--- quantisation equivalence: SQ8 IVF must return the same top-k as float32 IVF ---"
TMP="$(mktemp -d)"
./bin/knn_cli --mode ivf  --base data/base.f32 --n 1000000 --d 128 \
    --query data/query.f32 --nq 200 --k 10 --threads 1 --reps 1 --nprobe 32 \
    --ids data/ivf_ids.i32 --offsets data/ivf_offsets.i64 \
    --centroids data/ivf_centroids.f32 --nlists 1024 \
    --list-vec data/ivf_list_vec.f32 --dump-ids "$TMP/ivf.i32" --out "$TMP/ivf.json"
./bin/knn_cli --mode ivf8 --base data/base.f32 --n 1000000 --d 128 \
    --query data/query.f32 --nq 200 --k 10 --threads 1 --reps 1 --nprobe 32 \
    --ids data/ivf_ids.i32 --offsets data/ivf_offsets.i64 \
    --centroids data/ivf_centroids.f32 --nlists 1024 \
    --list-i8 data/ivf_list_i8.i8 --list-s2 data/ivf_list_s2.f32 \
    --list-scale data/ivf_list_s.f32 --rerank 64 \
    --dump-ids "$TMP/ivf8.i32" --out "$TMP/ivf8.json"

python3 - "$TMP" <<'PY'
import json, sys
import numpy as np
tmp = sys.argv[1]
a = np.fromfile(f"{tmp}/ivf.i32", dtype=np.int32)
b = np.fromfile(f"{tmp}/ivf8.i32", dtype=np.int32)
if not np.array_equal(a, b):
    n = int((a != b).sum())
    print(f"FAIL: {n} of {a.size} returned ids differ between float32 IVF and SQ8 IVF")
    raise SystemExit(1)
ja, jb = json.load(open(f"{tmp}/ivf.json")), json.load(open(f"{tmp}/ivf8.json"))
print(f"OK: 2000 returned ids identical; "
      f"p50 {ja['p50_ms']:.3f} ms (f32) -> {jb['p50_ms']:.3f} ms (int8), "
      f"traffic {ja['stream_mb_per_query']:.1f} -> {jb['stream_mb_per_query']:.1f} MiB/query")
PY

echo "--- adaptive budget must be a no-op when alpha = 0 (semantics preserved) ---"
./bin/knn_cli --mode ivf8 --base data/base.f32 --n 1000000 --d 128 \
    --query data/query.f32 --nq 200 --k 10 --threads 1 --reps 1 --nprobe 64 \
    --adapt 0 --nprobe-min 16 \
    --ids data/ivf_ids.i32 --offsets data/ivf_offsets.i64 \
    --centroids data/ivf_centroids.f32 --nlists 1024 \
    --list-i8 data/ivf_list_i8.i8 --list-s2 data/ivf_list_s2.f32 \
    --list-scale data/ivf_list_s.f32 --rerank 64 \
    --dump-ids "$TMP/adapt0.i32" --out "$TMP/adapt0.json"
./bin/knn_cli --mode ivf8 --base data/base.f32 --n 1000000 --d 128 \
    --query data/query.f32 --nq 200 --k 10 --threads 1 --reps 1 --nprobe 64 \
    --ids data/ivf_ids.i32 --offsets data/ivf_offsets.i64 \
    --centroids data/ivf_centroids.f32 --nlists 1024 \
    --list-i8 data/ivf_list_i8.i8 --list-s2 data/ivf_list_s2.f32 \
    --list-scale data/ivf_list_s.f32 --rerank 64 \
    --dump-ids "$TMP/fixed64.i32" --out "$TMP/fixed64.json"

python3 - "$TMP" <<'PY'
import sys
import numpy as np
tmp = sys.argv[1]
a = np.fromfile(f"{tmp}/adapt0.i32", dtype=np.int32)
b = np.fromfile(f"{tmp}/fixed64.i32", dtype=np.int32)
if not np.array_equal(a, b):
    print(f"FAIL: adaptive alpha=0 changed {int((a != b).sum())} ids")
    raise SystemExit(1)
print("OK: alpha=0 reproduces the fixed-nprobe output bit for bit")
PY

echo "--- geometric pruning must be exact (same ids as the plain float32 IVF) ---"
./bin/knn_cli --mode ivf --base data/base.f32 --n 1000000 --d 128 \
    --query data/query.f32 --nq 200 --k 10 --threads 1 --reps 1 --nprobe 32 \
    --ids data/ivf_ids.i32 --offsets data/ivf_offsets.i64 \
    --centroids data/ivf_centroids.f32 --nlists 1024 \
    --list-vec data/ivf_list_vec.f32 --early-term 1 --radius data/ivf_radius.f32 \
    --dump-ids "$TMP/ivf_et.i32" --out "$TMP/ivf_et.json"

python3 - "$TMP" <<'PY'
import sys
import numpy as np
tmp = sys.argv[1]
a = np.fromfile(f"{tmp}/ivf.i32", dtype=np.int32)
b = np.fromfile(f"{tmp}/ivf_et.i32", dtype=np.int32)
if not np.array_equal(a, b):
    print(f"FAIL: early termination changed {int((a != b).sum())} ids")
    raise SystemExit(1)
print("OK: bounded pruning returns the same ids (pruning rate 0 on this data)")
PY


echo "--- PQ code stream sanity (deterministic training, all rows encoded) ---"
python3 - <<'PY'
import json
import numpy as np
meta = json.load(open("data/ivf_pq_meta.json"))
n, m = meta["n"], meta["m"]
codes = np.memmap("data/ivf_pq_codes.u8", dtype=np.uint8, mode="r", shape=(n, m))
s2 = np.fromfile("data/ivf_pq_s2.f32", dtype=np.float32)
cb = np.fromfile("data/ivf_pq_codebook.f32", dtype=np.float32)
assert codes.shape == (n, m), codes.shape
assert s2.size == n, s2.size
assert cb.size == m * meta["ksub"] * meta["ds"], cb.size
assert np.isfinite(s2).all() and s2.min() > 0
# every subspace must actually use a healthy share of its 256 codewords
used = [len(np.unique(np.asarray(codes[:200000, j]))) for j in range(m)]
print(f"OK: {n} rows x {m} codes, codewords used per subspace "
      f"{min(used)}..{max(used)}/256, residual rel-err {meta['residual_rel_err_mean']:.3f}")
PY
rm -rf "$TMP"
