# HANDOFF — L2 W4A8 GEMM Kit Preparation Session

Date: 2026-12-29 (new OpenCode Session, CPU-only: `CUDA_VISIBLE_DEVICES=""`,
`MAX_JOBS=1`, `OMP_NUM_THREADS=1` for local checks; no GPU kernel/benchmark,
no compilation, no weight loading, no server/process interruption, no existing
experiment directory modification, no formal Kernvane repo change, no git push).

## 1. What this session completed

1. Recovered project context from the completed L2 audit:
   `issue89_l2_gemm_audit_20261229/` (all 6 files read) plus E9A/E7/E5/E4/E8E
   summaries, source, build metadata, environment audit, L1 inventory, checkpoint
   alignment and historical results.
2. Created independent handoff repository at:
   - server: `/data/experiments/issue89_w4a8_gemm_kit/` (created new; did not overwrite)
   - local sync: `D:\Temp\opencode\issue89_w4a8_gemm_kit\`
3. Extracted unmodified kernel sources from E7/E4 (with source provenance):
   - `kernels/common/{grouped_moe.cu,w13.cu,grouping.cu,moe_ops.cu,mixed_encoding.cuh}`
   - `kernels/common/legacy/common/mixed_encoding.cuh` (exact include path required by grouped_moe.cu)
   - `kernels/historical/` (E4/E5 experimental kernels, reference only)
4. Wrote pure-Python CPU reference implementation:
   - `reference/formats.py`: E4M3FN/E2M1/unified LUT
   - `reference/quantization.py`: activation INT8, W8A8 weight, Fixed INT4 G32,
     Mixed G32 pack/unpack/decode/dequant (cross-checked byte-identical to E7
     `reference.py` on a test matrix)
   - `reference/gemm.py`: W8A8, Fixed, Mixed, generic group-wise GEMM references
   - `reference/metrics.py`: rel L2, cosine, max abs, SNR
5. Wrote environment/config/scripts:
   - `environment/setup_env.sh`, `environment/check_env.py`, `environment/requirements.txt`
   - `build.sh` targeting MACA 3.10.3.5 (not executed; dry-run validated)
   - `run_tests.sh`, `run_benchmark.sh`
6. Wrote data modes/config/manifest/generator:
   - `data/configs/{synthetic.json,sample.json,real.example.json}`
   - `data/manifest.json`, `data/generate_synthetic.py`
7. Wrote unified GPU correctness & benchmark harness (syntax checked; **NOT GPU-run**):
   - `benchmarks/backend.py`, `benchmarks/benchmark.py`
   - `tests/test_gpu_correctness.py` (separates quantization error vs kernel error)
8. Froze historical evidence in `results/historical/` with `provenance.json`:
   - L2 audit 6 files, E9A raw/summary/layer0/correctness/ablation/storage files,
     E7 accuracy summary, capture build JSONs, environment JSON, SDK3.10.3 validation.
9. Wrote full documentation set:
   - `README.md`, `PROJECT_CONTEXT.md`, `HANDOFF.md`, `GITHUB_PREPARATION.md`,
     `CONTRIBUTING.md`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`
   - `docs/{background,quantization_spec,kernel_interface,baseline_results,optimization_history,known_issues,development_guide}.md`
   - READMEs for kernels/data/benchmarks/tests/results.
10. Ran CPU verification (see §4) and initialized a local git repository on branch
    `main` (no remote, no push). See `GITHUB_PREPARATION.md` for commit status.

## 2. Files ready to use directly

- **Validated CPU reference** (`reference/*.py`): used by tests; no third-party deps.
- **Historical evidence** (`results/historical/*`): frozen copies from server;
  treat as read-only evidence, including their validity caveats.
- **Original kernel sources** (`kernels/common/*`): extracted byte-for-byte from
  completed E7/Issue89 experiment; **not yet recompiled under MACA3.10.3.5 in this
  session** and **not GPU-tested here**.
- **Docs** (`docs/*`, `PROJECT_CONTEXT.md`): ready for developer onboarding.
- **Scripts**: `run_tests.sh` CPU mode works; `build.sh --dry-run` works;
  `benchmark.py --dry-run` works; `check_env.py` static mode works.

## 3. Code NOT yet verified on GPU (explicitly unvalidated)

- `build.sh` actual compilation with MACA 3.10.3.5 (only shell syntax + dry-run checked).
- `benchmarks/backend.py` backend adapters (B0 official, B1/B2/B3 ctypes wrappers,
  data providers synthetic/sample/real, metadata builders, timer).
- `benchmarks/benchmark.py` actual GPU benchmark execution/CSV results.
- `tests/test_gpu_correctness.py` actual GPU correctness, including sample fixture
  acceptance by kernels/official op and real-mode torch reference checks.
- Any claim that recompiled sources re-pass 4172/E7 tests under this kit (historical
  overnight evidence says they did in a separate source copy; must be reconfirmed).
- G16 kernels: not implemented/not included.
- Real data config paths/hashes were transcribed from E9A environment audit; not
  re-hashed on this CPU session.

Do not label any of the above as GPU-passed until run on MetaX C550 and reviewed.

## 4. CPU static checks performed (actual results)

- Python syntax compile (`py_compile`) across all 14 Python files: **PASS**
  (`scripts/static_check.py`, run on both local staging and server copy).
- Shell syntax (`bash -n`) for `build.sh`, `run_tests.sh`, `run_benchmark.sh`,
  `environment/setup_env.sh`: **PASS** (4/4 scripts).
- CPU unit tests: `python3 -m unittest discover -s tests -p 'test_*.py' -v`
  → **16 tests PASS** (formats, packing, activation/weight quant, Fixed/Mixed decode,
  group-wise GEMM vs naive dequant, CPU flow; run with GPU hidden via local shell env).
- Reference cross-check vs E7 `reference.py`: Fixed/Mixed packed bytes and amax
  matched exactly on a synthetic test matrix.
- `environment/check_env.py`: static mode run successfully.
- `build.sh --dry-run`: validated command generation; no compilation performed.
- `benchmarks/benchmark.py --mode synthetic --dry-run`: validated plan printing;
  no torch/GPU import performed.
- Git hygiene: no real weights, no SDK binaries, no secrets/passwords in repository.

## 5. Current work progress

Packaging work is complete in staging and will be synced to server + local. The
handoff is ready for developer review and next GPU session, with the explicit
condition that GPU compilation/correctness/benchmark remain to be done.

## 6. Remaining task list (next session order)

1. Read `README.md` → `PROJECT_CONTEXT.md` → `HANDOFF.md` →
   `docs/known_issues.md` → `docs/kernel_interface.md` → `docs/baseline_results.md`.
2. Review/authorize internal source sharing (`GITHUB_PREPARATION.md`,
   `THIRD_PARTY_NOTICES.md`). Decide project license. Do not push remote until
   authorization.
3. Confirm GPU idle and no interference with other Session; source
   `environment/setup_env.sh`, set `MACA_PATH` to MACA 3.10.3.5.
4. Run `./build.sh` to rebuild all four current `.so` under MACA3.10.3.5; record
   `build/build_manifest.txt` and hashes.
5. Implement/execute **H1 clean baseline**: B0 with fast path disabled; B1/B2/B3
   newly built; independent W13/W2 single-op M=1..1024; output dtype clarified;
   metadata/active expert stats unified.
6. Run `tests/test_gpu_correctness.py --mode sample --backends b1,b2,b3` first
   (tiny functional gate), then real correctness checks on M8/M32 (with reference).
7. Run `./run_benchmark.sh --mode real --backends b0,b1,b2,b3 --ms 1,2,...,1024`
   (or synthetic smoke first) with 5+ interleaved rounds; save CSV under results.
8. Continue H2 (Down large-M MMA/padding), H3 (W13 dual-output MMA), H4 (small-M),
   H5 (packed decode/scale) per frozen experiment plan; stop criteria apply.
9. Update `CHANGELOG.md`, `docs/baseline_results.md`, `results/` with new validated
   data; never overwrite historical evidence.

## 7. First files to read next session

1. `PROJECT_CONTEXT.md` (overview + invalidated conclusions)
2. `docs/known_issues.md` (mandatory pitfalls)
3. `docs/kernel_interface.md` (exact W13/Down ABI & metadata difference)
4. `docs/baseline_results.md` (what numbers exist / don't exist)
5. `docs/development_guide.md` (workflow, adding kernels/backends)
6. `results/historical/L2_baseline_audit.md` and `L2_experiment_plan.md` (full audit)

## 8. Commands for next stage

```bash
# 0) CPU-only sanity (no GPU)
CUDA_VISIBLE_DEVICES="" MAX_JOBS=1 OMP_NUM_THREADS=1 ./run_tests.sh
bash -n build.sh run_tests.sh run_benchmark.sh environment/setup_env.sh

# 1) Configure MACA 3.10.3.5
source environment/setup_env.sh
export MACA_PATH=/data/opt/maca-3.10.3

# 2) Compile only (no GPU)
./build.sh

# 3) GPU functional correctness (sample fixture first)
python3 tests/test_gpu_correctness.py --mode sample --backends b1,b2,b3

# 4) Benchmark synthetic smoke (fast path disabled by default for B0)
./run_benchmark.sh --mode synthetic --backends b0,b1,b2,b3 --ms 1,8,32,128

# 5) Real Layer0 baseline (requires KIT_DATA_ROOT and external weights/activations)
export KIT_DATA_ROOT=/data/experiments
./run_benchmark.sh --mode real --backends b0,b1,b2,b3 \
  --ms 1,2,4,8,16,32,64,128,256,512,1024 \
  --output results/benchmark_real_h1.csv
```

## 9. Known blockers / missing dependencies

- No GPU use allowed in this session → all GPU verification deferred.
- Custom kernel `.so` built by old MACA3.9 toolchain historically; fresh 3.10.3.5
  build required before fair performance comparison.
- Real weights/activations are external; not packaged. Paths default to E9A server
  layout via `KIT_DATA_ROOT`; adapt config for other machines.
- B2/B3 single-op W13/Down baseline missing; B0 M1 W13 attribution requires retest.
- No hardware profiler/disassembly; bottleneck causal claims remain hypotheses.
- G16 grouped kernel not implemented.
- Project license not chosen; internal-source authorization pending.
