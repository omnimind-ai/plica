#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
"${NVCC:-nvcc}" -O3 --fmad=false --cudart shared -arch=sm_121 -Xcompiler=-fPIC -Xptxas=-v -shared norm_rows.cu -o libnorm_rows.so
