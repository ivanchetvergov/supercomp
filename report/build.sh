#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
tectonic -X compile --reruns 2 --outdir build main.tex
