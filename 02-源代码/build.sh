#!/usr/bin/env bash
# build.sh -- build the kNN benchmark binaries (and the compiler-sweep variants)
set -euo pipefail

CC=${CC:-clang}
INC="-Isrc"
WARN="-std=c11 -Wall -Wextra -Wno-unused-function -pthread"
SRC="src/main.c src/kernel.c"
mkdir -p bin

build() { # build <outname> <opt flags...>
  local name=$1; shift
  # shellcheck disable=SC2086
  $CC $WARN $INC "$@" $SRC -o "bin/$name"
}

# primary binary (used by every benchmark script)
build knn_cli -O3 -march=native

# compiler-level study: same scalar C source, different optimisation levels
build knn_cli_O0        -O0
build knn_cli_O1        -O1
build knn_cli_O2        -O2
build knn_cli_O3        -O3
build knn_cli_O3native  -O3 -march=native
build knn_cli_O3novec   -O3 -march=native -fno-vectorize -fno-slp-vectorize -fno-unroll-loops
build knn_cli_Ofast     -Ofast -march=native

echo "backend: $(bin/knn_cli --mode simd --base /dev/null --query /dev/null --n 1 --d 4 --nq 1 --reps 1 2>/dev/null | head -c 0; echo built)"
ls -la bin
