#!/usr/bin/env bash
# Source this file to configure a shell for MACA 3.10.3.5 development.
# It only affects the current shell; it never edits shell profiles or system files.
#
# Usage:
#   source environment/setup_env.sh
# Optional overrides before sourcing:
#   MACA_PATH=/data/opt/maca-3.10.3
#   PYTHON_BIN=/path/to/venv/bin/python
#   KIT_CPU_ONLY=1   # opt-in: hide GPUs for CPU-only sessions/subprocesses

if [ -n "${BASH_SOURCE:-}" ]; then
  _KIT_SRC="${BASH_SOURCE[0]}"
else
  _KIT_SRC="$0"
fi
_KIT_DIR="$(cd "$(dirname "$_KIT_SRC")/.." && pwd)"

export KIT_ROOT="${KIT_ROOT:-$_KIT_DIR}"
export MACA_PATH="${MACA_PATH:-/data/opt/maca-3.10.3}"
export MACA_HOME="${MACA_HOME:-$MACA_PATH}"
export CUDA_HOME="${CUDA_HOME:-$MACA_PATH/tools/cu-bridge}"

# Prepend a path to a colon-separated environment variable without duplicates.
_kit_path_add() {
  _var="$1"; _p="$2"
  eval "_old=\${$_var:-}"
  case ":$_old:" in
    *":$_p:"*) ;;
    *) if [ -n "$_old" ]; then eval "export $_var=\"$_p:$_old\""; else eval "export $_var=\"$_p\""; fi ;;
  esac
}

_kit_path_add LD_LIBRARY_PATH "$MACA_PATH/lib"
_kit_path_add LD_LIBRARY_PATH "$MACA_PATH/ompi/lib"
_kit_path_add LD_LIBRARY_PATH "$MACA_PATH/ucx/lib"
_kit_path_add LD_LIBRARY_PATH "$MACA_PATH/tools/cu-bridge/lib"
_kit_path_add LD_LIBRARY_PATH "/opt/mxdriver/lib"
_kit_path_add PATH "$MACA_PATH/mxgpu_llvm/bin"
_kit_path_add PATH "$MACA_PATH/ompi/bin"
_kit_path_add PATH "$MACA_PATH/ucx/bin"
_kit_path_add PATH "$MACA_PATH/tools/cu-bridge/bin"
_kit_path_add PYTHONPATH "$KIT_ROOT"
_kit_path_add PYTHONPATH "$KIT_ROOT/reference"

unset _var _p _old _kit_path_add _KIT_SRC _KIT_DIR

case "${PYTHON_BIN:-}:${VIRTUAL_ENV:-}" in
  :"") ;;
  :*) _venv_bin="${VIRTUAL_ENV}/bin"; [ -d "$_venv_bin" ] && _kit_path_add PATH "$_venv_bin"; unset _venv_bin ;;
esac
if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
  _pybin_dir="$(dirname "$PYTHON_BIN")"
  _kit_path_add PATH "$_pybin_dir"
  unset _pybin_dir
fi

if [ "${KIT_CPU_ONLY:-0}" = "1" ]; then
  export CUDA_VISIBLE_DEVICES=""
  export MAX_JOBS=1
  export OMP_NUM_THREADS=1
fi

echo "KIT_ROOT=$KIT_ROOT"
echo "MACA_PATH=$MACA_PATH"
echo "CUDA_HOME=$CUDA_HOME"
if [ "${KIT_CPU_ONLY:-0}" = "1" ]; then
  echo "KIT_CPU_ONLY=1 (CUDA_VISIBLE_DEVICES disabled for this shell)"
fi
