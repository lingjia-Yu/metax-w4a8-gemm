#!/usr/bin/env bash
# Unified benchmark entry point.
# Default: synthetic mode, M sweep 1..1024, both W13 and Down, all available backends.
# GPU execution is required; this script is NOT part of the CPU-only packaging checks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$ROOT/environment/setup_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/environment/setup_env.sh" >/dev/null
fi
exec python3 "$ROOT/benchmarks/benchmark.py" "$@"
