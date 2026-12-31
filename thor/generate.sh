#!/usr/bin/env bash
# Unified Jetson AGX Thor (T5000 / SM110) MAGI-2 NVFP4 entrypoint.
# Defaults to strict full-compute 16/16 lossless mode (--cache none).
set -euo pipefail

THOR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUNTIME_DIR="$THOR_DIR/runtime"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash thor/generate.sh <run_label> [options]

Options:
  --cache <preset>      none (default, 16/16 lossless)
                        | magcache-quality (12/16, ~9m59s)
                        | teacache-mid (10/16, ~8m24s, recommended <10m)
                        | magcache-sprint (8/16, ~6m48s)
                        | magcache-draft (7/16, ~6m00s)
                        | magcache-preview (6/16, ~5m12s)
  --models-dir <dir>    Directory containing MAGI-2-NVFP4, text_encoder, turbo_vae (default: ~/models)
  --output-dir <dir>    Output directory root (default: thor/runs)
  --prompt <text>       Text prompt
  --seed <int>          Random seed (default: 7)
  --prefix-steps <int>  Optional short smoke run (1..15 steps; 0 = full 16 steps)
EOF
  exit 64
}

[[ $# -ge 1 ]] || usage
LABEL="$1"
shift
[[ "$LABEL" =~ ^[a-z][a-z0-9_]+$ ]] || { echo "ERROR: run_label must match ^[a-z][a-z0-9_]+$" >&2; exit 64; }

CACHE="none"
OUTPUT_DIR="${PLICA_OUTPUT_DIR:-$THOR_DIR/runs}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cache)
      [[ $# -ge 2 ]] || usage
      CACHE="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || usage
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --models-dir|--prompt|--seed|--prefix-steps)
      [[ $# -ge 2 ]] || usage
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "ERROR: unknown option $1" >&2
      usage
      ;;
  esac
done

case "$CACHE" in
  none|magcache-quality|teacache-mid|magcache-sprint|magcache-draft|magcache-preview) ;;
  *) echo "ERROR: unsupported --cache preset '$CACHE'" >&2; usage ;;
esac

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$THOR_DIR/../.venv/bin/python" ]]; then
    PYTHON="$THOR_DIR/../.venv/bin/python"
  else
    PYTHON="$(command -v python3)"
  fi
fi

for file in engine.py finish.py cglud.so lt.so unpack.so tile128k128.so take.so splitdc128k128c12s1tma.so build/twin.so build/unaligned.so; do
  if [[ ! -f "$RUNTIME_DIR/$file" ]]; then
    echo "ERROR: missing $RUNTIME_DIR/$file. Check the source tree and run 'bash thor/build_kernels.sh'." >&2
    exit 1
  fi
done
for file in twin.so unaligned.so; do
  if [[ -e "$RUNTIME_DIR/$file" ]]; then
    echo "ERROR: $RUNTIME_DIR/$file shadows a Python module. Use a clean build directory." >&2
    exit 1
  fi
done

TORCH_PTXAS=$("$PYTHON" -c 'import pathlib, torch; p=pathlib.Path(torch.__file__).resolve().parent/"bin/ptxas"; print(p if p.exists() else "")')
if [[ -z "${TRITON_PTXAS_BLACKWELL_PATH:-}" && -n "$TORCH_PTXAS" ]]; then
  export TRITON_PTXAS_BLACKWELL_PATH="$TORCH_PTXAS"
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RUNTIME_DIR${PYTHONPATH:+:$PYTHONPATH}"

OUTPUT_DIR=$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$OUTPUT_DIR")
mkdir -p "$OUTPUT_DIR"
exec 8>"$THOR_DIR/run.lock"
flock -n 8 || { echo "ERROR: another Thor generation is currently running ($THOR_DIR/run.lock)" >&2; exit 75; }
[[ ! -e "$OUTPUT_DIR/$LABEL" && ! -L "$OUTPUT_DIR/$LABEL" ]] || { echo "ERROR: output directory already exists: $OUTPUT_DIR/$LABEL" >&2; exit 1; }

exec "$PYTHON" -u "$RUNTIME_DIR/engine.py" "$LABEL" --cache "$CACHE" --output-dir "$OUTPUT_DIR" "${EXTRA_ARGS[@]}"
