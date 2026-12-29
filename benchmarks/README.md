# Benchmarks

- `backend.py` — ctypes native bindings, B0–B3 adapters, metadata builders
  (custom `-1` sentinel vs official `R` sentinel), data providers
  (`SyntheticProvider`, `SampleProvider`, `RealProvider`), event timer.
- `benchmark.py` — unified M sweep (`1,2,4,8,16,32,64,128,256,512,1024`),
  projection W13/Down, CSV output, `--dry-run` static validation.

Timing boundary: GPU event kernel-only; metadata/grouping/weight load/input prep
excluded; output buffers reused; W13 includes all GPU launches needed for
Gate+Up; B0 output bfloat16 vs custom float32 recorded explicitly. Fast path is
disabled by default (`KERNVANE_C550_FAST_DECODE_OPS=0`,
`KERNVANE_C550_FAST_MOE_W8A8_W13=0`) before torch import for pure B0 attribution.

These scripts were syntax-checked and dry-run validated in the CPU-only handoff
session; actual GPU execution is pending. See `../docs/development_guide.md` and
`../docs/known_issues.md` before running.
