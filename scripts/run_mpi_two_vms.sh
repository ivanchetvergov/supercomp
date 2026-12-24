#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
node_a=cn01
node_b=cn02
trials="${1:-5}"
[[ "$trials" =~ ^[1-9][0-9]*$ ]] || { echo "укажите положительное число замеров" >&2; exit 1; }

data="$root/data/higgs_1m.csv"
checksum="$(shasum -a 256 "$data" | cut -d ' ' -f 1)"
for node in "$node_a" "$node_b"; do
  ssh -o BatchMode=yes "$node" 'test "$(nproc)" -ge 2 &&
    command -v mpirun >/dev/null && mkdir -p ~/cw/report-bench ~/cw/data' || {
    echo "на $node нужны SSH, Open MPI и как минимум 2 vCPU" >&2
    exit 1
  }
  if ! ssh -o BatchMode=yes "$node" "cd ~/cw/data && printf '%s  higgs_1m.csv\\n' '$checksum' | sha256sum --status -c -"; then
    gzip -c "$data" | ssh -o BatchMode=yes "$node" "cd ~/cw/data &&
      gzip -d > higgs_1m.csv.part &&
      printf '%s  higgs_1m.csv.part\\n' '$checksum' | sha256sum --status -c - &&
      mv higgs_1m.csv.part higgs_1m.csv"
  fi
done

ssh -o BatchMode=yes "$node_a" 'ssh -o BatchMode=yes cn02 true'
ssh -o BatchMode=yes "$node_a" 'cd ~/cw/report-bench &&
  mpicxx -x c++ -std=c++17 -O3 -DNDEBUG -DUSE_MPI -fopenmp - -o mlp_bench &&
  scp mlp_bench cn02:~/cw/report-bench/mlp_bench' < "$root/src/mlp_bench.cpp"

raw="$root/results/two_vm_control_raw.txt"
partial="$(mktemp "${raw}.XXXXXX")"
trap 'if [[ -f "$partial" ]]; then echo "Незавершённый лог: $partial" >&2; fi' EXIT
ssh -o BatchMode=yes "$node_a" bash -s -- "$trials" 2>&1 <<'REMOTE' | tee "$partial"
set -euo pipefail
trials="$1"
cd ~/cw/report-bench
echo "host=$(hostname) cpu=$(nproc) compiler=$(g++ -dumpfullversion)"
mpirun --version
sha256sum mlp_bench ../data/higgs_1m.csv
ssh -n -o BatchMode=yes cn02 'cd ~/cw/report-bench && echo "host=$(hostname) cpu=$(nproc)" &&
  sha256sum mlp_bench ../data/higgs_1m.csv'

export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
data=../data/higgs_1m.csv

run_local() {
  local mode="$1" threads="$2" cores="$3"
  echo "config=$mode nodes=1 ranks=1 threads=$threads"
  OMP_NUM_THREADS="$threads" taskset -c "$cores" ./mlp_bench "$mode" "$data" 1000000 "$trials" </dev/null
}

run_mpi() {
  local mode="$1" hosts="$2" nodes="$3" ranks_per_node="$4" threads="$5"
  local ranks=$((nodes * ranks_per_node))
  echo "config=$mode nodes=$nodes ranks=$ranks threads=$threads"
  OMP_NUM_THREADS="$threads" mpirun --report-bindings --host "$hosts" \
    --map-by "ppr:$ranks_per_node:node:PE=$threads" --bind-to core -np "$ranks" \
    -x OMP_NUM_THREADS -x OMP_DYNAMIC -x OMP_PLACES -x OMP_PROC_BIND \
    ./mlp_bench "$mode" "$data" 1000000 "$trials" </dev/null
}

run_local seq 1 0
run_local omp 1 0
run_local omp 2 0,1
run_mpi mpi cn01 1 1 1
run_mpi mpi cn01,cn02 2 1 1
run_mpi mpi cn01:2,cn02:2 2 2 1
run_mpi hybrid cn01,cn02 2 1 1
run_mpi hybrid cn01:2,cn02:2 2 1 2
REMOTE
if [[ "$(grep -c '^median_seconds=' "$partial")" -ne 8 ]]; then
  echo "получены не все восемь результатов" >&2
  exit 1
fi
chmod 644 "$partial"
mv "$partial" "$raw"
