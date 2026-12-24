#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build

root="$(cd .. && pwd)"
python="${PYTHON_BIN:-python3}"
if [[ -z "${PYTHON_BIN:-}" && -x "$root/.venv/bin/python" ]]; then
  python="$root/.venv/bin/python"
fi
command -v rsvg-convert >/dev/null || {
  echo "rsvg-convert не найден; установите librsvg" >&2
  exit 1
}

"$python" "$root/scripts/plot_results.py"
for name in flowchart-seq flowchart-omp flowchart-mpi flowchart-hybrid mlp-architecture; do
  rsvg-convert -f pdf1.5 \
    -o "$root/results/$name.pdf" "$root/report/visuals/$name.svg"
done

tectonic -X compile --reruns 2 --outdir build main.tex
