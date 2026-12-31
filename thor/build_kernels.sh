#!/usr/bin/env bash
# Build all Jetson AGX Thor (SM110 / sm_110a) CUDA and CUTLASS kernels into thor/runtime/.
set -euo pipefail

THOR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KERNELS_DIR="$THOR_DIR/kernels"
RUNTIME_DIR="$THOR_DIR/runtime"
TOOLCHAIN_DIR="${THOR_TOOLCHAIN_DIR:-$THOR_DIR/.toolchain}"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$THOR_DIR/../.venv/bin/python" ]]; then
    PYTHON="$THOR_DIR/../.venv/bin/python"
  else
    PYTHON="$(command -v python3)"
  fi
fi

TORCH_DIR=$("$PYTHON" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent)')
SITE_PACKAGES=$(dirname "$TORCH_DIR")
CUDA_PKG="${CUDA_PKG:-$SITE_PACKAGES/nvidia/cu13}"

if [[ -z "${CUTLASS_DIR:-}" ]]; then
  if [[ -d "$TOOLCHAIN_DIR/cutlass/include" ]]; then
    CUTLASS_DIR="$TOOLCHAIN_DIR/cutlass"
  else
    echo "ERROR: CUTLASS_DIR not set and $TOOLCHAIN_DIR/cutlass not found." >&2
    echo "Run 'bash thor/prepare_toolchain.sh' or set CUTLASS_DIR to a CUTLASS checkout (commit $(cat "$KERNELS_DIR/cutlass_revision.txt"))." >&2
    exit 1
  fi
fi

if [[ -d "$TOOLCHAIN_DIR/tool/nvidia/cu13/bin" ]]; then
  export PATH="$TOOLCHAIN_DIR/tool/nvidia/cu13/bin:$PATH"
fi
NVCC="${NVCC:-$(command -v nvcc || true)}"
if ! command -v "$NVCC" >/dev/null 2>&1; then
  echo "ERROR: CUDA 13 nvcc not found. Set NVCC or run thor/prepare_toolchain.sh." >&2
  exit 1
fi
HOST_CXX="${HOST_CXX:-}"
if [[ -z "$HOST_CXX" ]]; then
  if [[ -x "$TOOLCHAIN_DIR/host/usr/bin/host-g++" ]]; then
    HOST_CXX="$TOOLCHAIN_DIR/host/usr/bin/host-g++"
  else
    HOST_CXX="$(command -v g++ || true)"
  fi
fi

if ! command -v "$HOST_CXX" >/dev/null 2>&1; then
  echo "ERROR: no C++ compiler. Set HOST_CXX or run thor/prepare_toolchain.sh." >&2
  exit 1
fi
CUDA_LIB="${CUDA_LIB:-$CUDA_PKG/lib}"
if [[ ! -f "$CUDA_LIB/libcudart.so.13" ]]; then
  CUDA_LIB="/usr/local/cuda/lib64"
fi

BASE_INC=(
  -I"$CUDA_PKG/include"
  -I"$TORCH_DIR/include"
  -I"$CUTLASS_DIR/tools/util/include"
)
if [[ -d "$TOOLCHAIN_DIR/tool/nvidia/cu13/include" ]]; then
  BASE_INC=(-I"$TOOLCHAIN_DIR/tool/nvidia/cu13/include" "${BASE_INC[@]}")
fi
if [[ -d "$TOOLCHAIN_DIR/deps/nvidia/cu13/include/cccl" ]]; then
  BASE_INC=(-I"$TOOLCHAIN_DIR/deps/nvidia/cu13/include/cccl" -I"$TOOLCHAIN_DIR/deps/nvidia/cu13/include" "${BASE_INC[@]}")
fi

# collective_epilogue.hpp uses a quoted relative #include "sm100_epilogue_array_nosmem.hpp",
# so the customized epilogue must overwrite a copy of CUTLASS's include tree in place.
OVERRIDE_DIR=$(mktemp -d)
trap 'rm -rf "$OVERRIDE_DIR"' EXIT
cp -a "$CUTLASS_DIR/include" "$OVERRIDE_DIR/include"
cp "$KERNELS_DIR/sm100_epilogue_array_nosmem.hpp" "$OVERRIDE_DIR/include/cutlass/epilogue/collective/"

COMMON_FLAGS=(
  --expt-relaxed-constexpr
  -ccbin "$HOST_CXX"
  -std=c++17
  -O3
  -gencode arch=compute_110a,code=sm_110a
  --shared
  -Xcompiler=-fPIC
  -L"$CUDA_LIB"
  --cudart=none
  -Xlinker "$CUDA_LIB/libcudart.so.13"
)

mkdir -p "$RUNTIME_DIR/build"

build_one() {
  local name=$1
  local outdir=$2
  local cutlass_inc=$3
  shift 3
  echo "[thor/build_kernels] building ${name}.so -> ${outdir}/${name}.so ..."
  "$NVCC" "$@" "${COMMON_FLAGS[@]}" -I"$cutlass_inc" "${BASE_INC[@]}" \
    -o "$outdir/${name}.so" "$KERNELS_DIR/${name}.cu"
}

build_one cglud "$RUNTIME_DIR" "$OVERRIDE_DIR/include"
build_one tile128k128 "$RUNTIME_DIR" "$OVERRIDE_DIR/include"
build_one splitdc128k128c12s1tma "$RUNTIME_DIR" "$CUTLASS_DIR/include"
build_one lt "$RUNTIME_DIR" "$CUTLASS_DIR/include" -Xlinker "$CUDA_LIB/libcublasLt.so.13"
build_one unpack "$RUNTIME_DIR" "$CUTLASS_DIR/include"
build_one take "$RUNTIME_DIR" "$CUTLASS_DIR/include"
# Keep twin.so and unaligned.so under runtime/build/ so they do not shadow twin.py / unaligned.py.
build_one twin "$RUNTIME_DIR/build" "$CUTLASS_DIR/include"
build_one unaligned "$RUNTIME_DIR/build" "$CUTLASS_DIR/include"

echo "[thor/build_kernels] OK: built 8 sm_110a shared libraries in $RUNTIME_DIR"
