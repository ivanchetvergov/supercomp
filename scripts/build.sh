#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$root/build"

case "${1:-mpi}" in
  mpi)
    command -v mpicxx >/dev/null || { echo "mpicxx не найден; установите Open MPI" >&2; exit 1; }
    if [[ "$(uname -s)" == "Darwin" ]]; then
      OMPI_CXX="${CXX_MPI:-g++-16}" mpicxx -std=c++17 -O3 -DNDEBUG \
        -DUSE_MPI -fopenmp "$root/src/mlp_bench.cpp" -o "$root/build/mlp_bench"
    else
      mpicxx -std=c++17 -O3 -DNDEBUG -DUSE_MPI -fopenmp \
        "$root/src/mlp_bench.cpp" -o "$root/build/mlp_bench"
    fi
    ;;
  local)
    compiler="${CXX:-g++}"
    if [[ "$(uname -s)" == "Darwin" && -z "${CXX:-}" ]]; then compiler="clang++"; fi
    if [[ "$(uname -s)" == "Darwin" && "$compiler" == "clang++" ]]; then
      omp_root="$(brew --prefix libomp)"
      "$compiler" -std=c++17 -O3 -DNDEBUG -Xpreprocessor -fopenmp \
        -I"$omp_root/include" -L"$omp_root/lib" -lomp \
        "$root/src/mlp_bench.cpp" -o "$root/build/mlp_bench"
    else
      "$compiler" -std=c++17 -O3 -DNDEBUG -fopenmp \
        "$root/src/mlp_bench.cpp" -o "$root/build/mlp_bench"
    fi
    ;;
  *)
    echo "использование: $0 [local|mpi]" >&2
    exit 2
    ;;
esac
