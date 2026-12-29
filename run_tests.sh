#!/usr/bin/env bash
# Unified test entry point.
# Default: CPU-only reference/unit tests; hides GPUs for this process tree.
# --gpu: run functional GPU correctness checks (requires built kernels + MACA/C550).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU=0
EXTRA=()
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    -h|--help) echo "Usage: $0 [--gpu] [extra args passed to GPU correctness test]"; exit 0 ;;
    *) EXTRA+=("$arg") ;;
  esac
done

if [ "$GPU" = "0" ]; then
  export CUDA_VISIBLE_DEVICES=""
  export MAX_JOBS=1
  export OMP_NUM_THREADS=1
  echo "== CPU static environment check =="
  python3 "$ROOT/environment/check_env.py" || true
  echo "== CPU unit tests =="
  python3 -m unittest discover -s "$ROOT/tests" -p 'test_*.py' -v
  echo "CPU tests complete (GPU was hidden from this process)."
else
  echo "== GPU functional correctness (NOT run by packaging/CPU checks) =="
  PYTHONPATH="$ROOT:${PYTHONPATH:-}" python3 "$ROOT/tests/test_gpu_correctness.py" "${EXTRA[@]}"
fi
