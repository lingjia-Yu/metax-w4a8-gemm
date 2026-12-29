# Contributing to metax-w4a8-gemm

This repository is a private research handoff project for Kernvane Issue #89
L2 GEMM work. Follow the safety and evidence rules below.

## Before you start

1. Read `PROJECT_CONTEXT.md`, `docs/known_issues.md`,
   `docs/kernel_interface.md`, and `docs/development_guide.md`.
2. Confirm GPU availability and whether another session is using the GPU.
3. Use the validated environment (MACA 3.10.3.5, torch 2.13.0+metax3.10.3.3,
   Kernvane 1c9191ce); do not install/upgrade shared environment packages
   without coordination.
4. Never modify historical evidence under `results/historical/`.

## Development workflow

- Create a branch from `main` for each change.
- Keep changes focused; preserve existing kernel implementations until a new one
  is correctness- and performance-validated.
- Add CPU reference tests for any format/quantization/numeric-stage change.
- Add GPU functional checks before claiming performance results.
- Use `./build.sh` to compile current kernels; do not mix old `.so` builds in
  benchmark claims.
- Run `./run_tests.sh` (CPU) before commits. Run GPU tests/benchmarks separately
  on C550 and save raw results.

## Evidence and reporting standards

Every performance claim must record:
- git commit / source hashes, `.so` hashes, compiler/SDK/torch/vllm versions;
- benchmark boundary (single-op GPU-event kernel-only; excluded prep stages;
  output buffer reuse; W13 launch count);
- M, R, active experts, padded rows, metadata convention;
- output dtype and cast/comparison semantics;
- raw per-round timings, median, P95, CV, correctness status, finite check;
- validity label (`VALID`, `INVALID`, `NOT_MEASURED`, `L3_ONLY`,
  `NOT_COMPARABLE`).

Mandatory constraints:
- Never use invalid old E_ALLOC=128 real-routing rows.
- Never rerun old Down `-1` token padding call; use official
  `moe_align_block_size(..., ignore_invalid_experts=True)`.
- Disable Kernvane C550 fast path when measuring pure B0 M1 W13.
- Do not mix L2 single-op with L3 full pipeline data.
- Do not claim W4A8 speedup over MCTLASS W8A8 unless clean L2 data proves it.
- Do not mark untested code as GPU-validated.

## Code style

- C++/CUDA sources: keep MACA-compatible C++17, preserve existing kernel naming
  and extern "C" launch signatures unless adding a new ABI version.
- Python: standard library-only for `reference/` and CPU tests; torch allowed
  only in GPU benchmark/correctness scripts and lazy real-data loaders.
- No comments unless necessary? Follow existing file style; preserve header
  comments/provenance in extracted files.
- Keep paths configurable via environment (`MACA_PATH`, `KIT_DATA_ROOT`,
  `KIT_BUILD_DIR`); avoid machine-specific absolute paths in new code.
- No secrets, SSH info, tokens, model weights, real activation data, or SDK
  binaries in git. See `.gitignore`.

## Commit conventions

Short imperative subject, e.g.:
- `feat(kernel): add w13 dual-output mma prototype`
- `test(cpu): cover mixed G32 decode edge cases`
- `docs: update known issues for H1 baseline`

Do not commit generated build artifacts (`build/`), generated sample data
(`data/generated/`), or raw GPU result CSVs except curated `results/historical/`
evidence approved for inclusion.

## Licensing / third-party code

Project license is not yet chosen. By contributing you confirm the change is
original or properly attributed and authorized for internal use. Any reused
third-party code must be recorded in `THIRD_PARTY_NOTICES.md` with source and
license. Do not add external binaries.
