#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
binary="$root/build/mlp_bench"
data="${1:-$root/data/higgs_1m.csv}"
rows="${2:-1000000}"

OMP_NUM_THREADS=1 "$binary" seq "$data" "$rows"
for threads in 1 2 4 8; do
  echo "threads=$threads mode=omp"
  OMP_NUM_THREADS="$threads" "$binary" omp "$data" "$rows"
done
