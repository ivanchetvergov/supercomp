#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
binary="$root/build/mlp_bench"
data="${1:-$root/data/higgs_1m.csv}"
rows="${2:-1000000}"

run() {
  local mode="$1" processes="$2" threads="$3"
  echo "mode=$mode processes=$processes threads_per_process=$threads"
  OMP_NUM_THREADS="$threads" mpirun --oversubscribe -np "$processes" \
    "$binary" "$mode" "$data" "$rows"
}

run mpi 2 1
run mpi 4 1
run mpi 8 1
run hybrid 2 2
run hybrid 2 4
run hybrid 4 2
