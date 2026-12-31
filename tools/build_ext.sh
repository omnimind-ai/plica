#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
"${NVCC:-nvcc}" -O3 --fmad=true --cudart shared -gencode arch=compute_121a,code=sm_121a -Xcompiler=-fPIC,-pthread -shared fast_ops.cu -o libfast_ops.so
"${NVCC:-nvcc}" -O3 --fmad=true --cudart shared -gencode arch=compute_121a,code=sm_121a -Xcompiler=-fPIC -shared tc_blackwell.cu -o libtc_blackwell.so
