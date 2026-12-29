# [0.1.0-handoff] — 2026-12-29

Initial independent L2 W4A8/W8A8 GEMM handoff kit for Kernvane Issue #89.

## Added

- Project context and handoff docs (`README.md`, `PROJECT_CONTEXT.md`,
  `HANDOFF.md`, `GITHUB_PREPARATION.md`, `CONTRIBUTING.md`,
  `THIRD_PARTY_NOTICES.md`).
- Technical docs under `docs/`:
  background, quantization spec, kernel interface, baseline results,
  optimization history, known issues, development guide.
- Extracted unmodified kernel sources under `kernels/common/` from E7/Issue89:
  `grouped_moe.cu`, `w13.cu`, `grouping.cu`, `moe_ops.cu`,
  `mixed_encoding.cuh` (+ legacy include copy).
- Historical E4/E5 experimental kernels under `kernels/historical/` (reference
  only, not built by default).
- Pure-Python CPU reference package `reference/`:
  formats, quantization/decode, group-wise GEMM references, metrics.
- Deterministic sample data generator and three data mode configs/manifest.
- Environment setup/check scripts and requirements notes.
- Unified `build.sh` targeting MACA 3.10.3.5 (not executed in handoff),
  `run_tests.sh`, `run_benchmark.sh`.
- GPU benchmark harness (`benchmarks/backend.py`, `benchmarks/benchmark.py`) and
  GPU correctness harness (`tests/test_gpu_correctness.py`) — syntax checked,
  **not GPU-verified**.
- Frozen historical evidence under `results/historical/` including L2 audit
  files, E9A raw/summary data, accuracy summary, build metadata, environment
  JSON, SDK 3.10.3 validation note.

## Verified during handoff

- CPU unit tests: 16/16 PASS with GPU hidden.
- Reference Fixed/Mixed packed bytes match E7 `reference.py` on test matrix.
- Shell syntax checks and Python syntax checks pass.
- `build.sh --dry-run` and `benchmark.py --mode synthetic --dry-run` work
  without compiling or using GPU.

## Not verified / known limitations

- No GPU kernel compilation or execution was performed in the handoff session.
- Kernel sources are old-toolchain extracts; fresh MACA 3.10.3.5 build and
  correctness/perf revalidation are pending.
- B0 M1 W13 fast-path attribution issue, B2/B3 single-op missing, output dtype
  mismatch, metadata ABI difference, old invalid data caveats documented in
  `docs/known_issues.md`.
- G16 grouped kernel not implemented; no hardware profiler/disassembly evidence.
- Project license not selected; internal source sharing needs authorization.
