#!/usr/bin/env bash
# Compile the current valid L2 kernels with the MACA 3.10.3.5 toolchain.
#
# IMPORTANT: This script only compiles. It does not run any GPU kernel.
# Default target SDK: MACA 3.10.3.5 via MACA_PATH (fallback /data/opt/maca-3.10.3,
# then /opt/maca). Override with MACA_PATH=/path/to/maca-sdk.
#
# Usage:
#   MACA_PATH=/data/opt/maca-3.10.3 ./build.sh
#   ./build.sh --dry-run        # print commands without compiling
#   ./build.sh --with-historical
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${KIT_BUILD_DIR:-$ROOT/build}"
DRY_RUN=0
WITH_HISTORICAL=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --with-historical) WITH_HISTORICAL=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '1,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ -n "${MACA_PATH:-}" ]; then
  SDK="$MACA_PATH"
elif [ -d /data/opt/maca-3.10.3 ]; then
  SDK=/data/opt/maca-3.10.3
elif [ -d /opt/maca ]; then
  SDK=/opt/maca
else
  SDK=""
fi
if [ -n "$SDK" ] && [ -x "$SDK/mxgpu_llvm/bin/mxcc" ]; then
  MXCC="$SDK/mxgpu_llvm/bin/mxcc"
elif [ -n "$SDK" ] && [ -x "$SDK/bin/mxcc" ]; then
  MXCC="$SDK/bin/mxcc"
else
  MXCC="$(command -v mxcc || true)"
fi
if [ -z "$MXCC" ] && [ "$DRY_RUN" = "0" ]; then
  echo "ERROR: mxcc not found. Set MACA_PATH to the MACA 3.10.3.5 SDK root." >&2
  exit 1
fi
if [ -z "$SDK" ] && [ "$DRY_RUN" = "0" ]; then
  echo "ERROR: MACA SDK root not found. Set MACA_PATH." >&2
  exit 1
fi

# Warn when the selected SDK path does not advertise the validated 3.10.3 line.
case "$SDK" in
  *3.10.3*) ;;
  *) echo "WARNING: MACA_PATH='$SDK' does not look like MACA 3.10.3.5; target SDK is 3.10.3.5 (set KIT_ALLOW_ANY_MACA=1 to silence)." >&2 ;;
esac

if [ -n "$MXCC" ]; then
  echo "mxcc: $MXCC"
  "$MXCC" --version 2>&1 | head -4 || true
else
  echo "mxcc: <not found in dry-run mode>"
fi
echo "MACA_PATH: ${SDK:-<unset>}"
echo "build dir: $BUILD_DIR"

mkdir -p "$BUILD_DIR"
COMMON_FLAGS=(-x maca -O3 -std=c++17 -shared -fPIC "-I${SDK}/include" "-I$ROOT/kernels/common")

declare -a NAMES=()
declare -a SRCS=()
# Current valid E7/Issue89 L2 sources
NAMES+=(grouped);      SRCS+=("$ROOT/kernels/common/grouped_moe.cu")
NAMES+=(w13);          SRCS+=("$ROOT/kernels/common/w13.cu")
NAMES+=(grouping);     SRCS+=("$ROOT/kernels/common/grouping.cu")
NAMES+=(moeops);       SRCS+=("$ROOT/kernels/common/moe_ops.cu")

if [ "$WITH_HISTORICAL" = "1" ]; then
  for f in "$ROOT"/kernels/historical/*.cu; do
    [ -f "$f" ] || continue
    base="$(basename "$f" .cu)"
    NAMES+=("hist_${base}"); SRCS+=("$f")
  done
fi

MANIFEST=""
if [ "$DRY_RUN" = "0" ]; then
  MANIFEST="$BUILD_DIR/build_manifest.txt"
  : > "$MANIFEST"
fi

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  src="${SRCS[$i]}"
  src_hash="$(sha256sum "$src" | awk '{print substr($1,1,12)}')"
  out="$BUILD_DIR/libw4a8_${name}_${src_hash}.so"
  legacy="$BUILD_DIR/libw4a8_${name}.so"
  if [ "$DRY_RUN" = "1" ]; then
    printf '+ %q' "${MXCC:-mxcc}"
    printf ' %q' "${COMMON_FLAGS[@]}" "$src" -o "$out"
    printf '\n'
    continue
  fi
  echo "== building $name from $src =="
  tmp="$out.tmp.$$"
  "$MXCC" "${COMMON_FLAGS[@]}" "$src" -o "$tmp"
  mv "$tmp" "$out"
  ln -sf "$(basename "$out")" "$legacy"
  {
    echo "name=$name"
    echo "source=${src#$ROOT/}"
    echo "source_sha256=$(sha256sum "$src" | awk '{print $1}')"
    echo "source_hash12=$src_hash"
    echo "sdk=${SDK}"
    echo "command=$MXCC ${COMMON_FLAGS[*]} ${src#$ROOT/} -o build/$(basename "$out")"
    echo "so=build/$(basename "$out")"
    echo "built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
  } >> "$MANIFEST"
done

if [ "$DRY_RUN" = "0" ]; then
  echo "build manifest: $MANIFEST"
  echo "done. Run ./run_tests.sh (CPU) and GPU correctness separately after review."
else
  echo "dry-run complete; nothing was compiled."
fi
