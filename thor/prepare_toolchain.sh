#!/usr/bin/env bash
# Optional user-space toolchain setup on Jetson AGX Thor (no sudo required).
# Downloads CUTLASS at the verified revision and CUDA 13.0 nvcc/cccl + g++-13 headers into thor/.toolchain.
set -euo pipefail

THOR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOOLCHAIN_DIR="${THOR_TOOLCHAIN_DIR:-$THOR_DIR/.toolchain}"
CUTLASS_REV=$(tr -d '[:space:]' < "$THOR_DIR/kernels/cutlass_revision.txt")

PIP_CMD="${PIP_CMD:-$(command -v uv || true)}"
if [[ -z "$PIP_CMD" ]] && ! python3 -m pip --version >/dev/null 2>&1; then
  echo "ERROR: provide uv on PATH, set PIP_CMD to the uv executable or install python3-pip." >&2
  exit 1
fi
if [[ -n "${CUTLASS_DIR:-}" ]]; then
  [[ -f "$CUTLASS_DIR/include/cutlass/cutlass.h" && -d "$CUTLASS_DIR/tools/util/include" ]] || {
    echo "ERROR: invalid CUTLASS_DIR, expected CUTLASS $CUTLASS_REV" >&2
    exit 1
  }
fi
mkdir -p "$TOOLCHAIN_DIR"
cd "$TOOLCHAIN_DIR"

if [[ -z "${CUTLASS_DIR:-}" ]]; then
  if [[ ! -d cutlass/.git ]]; then
    git init -q cutlass
    git -C cutlass remote add origin https://github.com/NVIDIA/cutlass.git
  fi
  if ! git -C cutlass cat-file -e "$CUTLASS_REV^{commit}" 2>/dev/null; then
    git -C cutlass fetch --depth 1 origin "$CUTLASS_REV"
  fi
  git -C cutlass checkout --detach "$CUTLASS_REV"
fi

if ! command -v g++ >/dev/null 2>&1 && [[ ! -x "$TOOLCHAIN_DIR/host/usr/bin/host-g++" ]]; then
  apt-get download g++-13-aarch64-linux-gnu=13.3.0-6ubuntu2~24.04.2 libstdc++-13-dev=13.3.0-6ubuntu2~24.04.2
  for deb in g++-13-aarch64-linux-gnu_*.deb libstdc++-13-dev_*.deb; do
    dpkg-deb -x "$deb" host
  done
  mkdir -p host/usr/lib/aarch64-linux-gnu
  test -e host/usr/lib/aarch64-linux-gnu/libstdc++.so.6 || ln -s /usr/lib/aarch64-linux-gnu/libstdc++.so.6 host/usr/lib/aarch64-linux-gnu/
  test -e host/usr/bin/g++ || ln -s aarch64-linux-gnu-g++-13 host/usr/bin/g++
  cat > host/usr/bin/host-g++ <<'WRAPPER'
#!/usr/bin/env bash
exec "$(dirname "$0")/g++" -B/usr/lib/gcc/aarch64-linux-gnu/13/ "$@"
WRAPPER
  chmod +x host/usr/bin/host-g++
fi

if [[ -n "$PIP_CMD" ]]; then
  "$PIP_CMD" pip install --target "$TOOLCHAIN_DIR/deps" --no-deps nvidia-cuda-cccl==13.0.85
  "$PIP_CMD" pip install --target "$TOOLCHAIN_DIR/tool" --no-deps nvidia-nvvm==13.0.88 nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88
else
  python3 -m pip install --target "$TOOLCHAIN_DIR/deps" --no-deps nvidia-cuda-cccl==13.0.85
  python3 -m pip install --target "$TOOLCHAIN_DIR/tool" --no-deps nvidia-nvvm==13.0.88 nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88
fi

echo "[thor/prepare_toolchain] Ready in $TOOLCHAIN_DIR"
