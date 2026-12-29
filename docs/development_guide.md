# Development Guide — How to Build, Test, Benchmark and Extend L2 Kernels

## 1. Environment setup

Target: MetaX C550 64 GiB, MACA SDK 3.10.3.5, PyTorch 2.13.0+metax3.10.3.3,
Kernvane commit `1c9191ce`. Do not install generic PyPI torch over the team
environment.

```bash
source environment/setup_env.sh
export MACA_PATH=/data/opt/maca-3.10.3   # optional if default exists
python3 environment/check_env.py --require-sdk
```

`setup_env.sh` only modifies the current shell; it never edits profiles.
`KIT_CPU_ONLY=1 source environment/setup_env.sh` opts into hiding GPUs for a
CPU-only shell (this was used by the handoff session).

`check_env.py` default does not import torch/vllm and performs no GPU calls.
Use `--runtime-import` only if you want version imports (still no kernel run).

## 2. CPU reference and tests (no GPU)

```bash
CUDA_VISIBLE_DEVICES="" MAX_JOBS=1 OMP_NUM_THREADS=1 ./run_tests.sh
# or directly:
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 data/generate_synthetic.py --config data/configs/sample.json
python3 benchmarks/benchmark.py --mode synthetic --dry-run
```

CPU tests validate:
- numeric formats (E4M3FN, E2M1, unified INT8 LUT), nibble packing;
- activation INT8 and weight W8A8/Fixed/Mixed quantization;
- packed decode/dequant and group-wise GEMM reference vs naive dequant;
- small CPU workflow; separate quantization reconstruction error vs kernel error.

They do **not** validate any GPU kernel.

## 3. Building current kernels (MACA 3.10.3.5)

```bash
./build.sh --dry-run          # inspect commands only
./build.sh                    # actual compile; CPU-side, no GPU execution
./build.sh --with-historical  # optional E4/E5 experimental sources
```

- Outputs `build/libw4a8_<name>_<hash>.so`, symlink `libw4a8_<name>.so`, and
  `build/build_manifest.txt` with source hashes, SDK path, command, timestamp.
- Current targets: `grouped` (`grouped_moe.cu`), `w13` (`w13.cu`), `grouping`
  (`grouping.cu`), `moeops` (`moe_ops.cu`).
- Compilation uses `mxcc -x maca -O3 -std=c++17 -shared -fPIC -I$MACA_PATH/include
  -Ikernels/common`. Do not mix old `/opt/maca` libraries when claiming 3.10.3.5
  baseline.

## 4. GPU functional correctness

```bash
python3 tests/test_gpu_correctness.py --mode sample --backends b1,b2,b3
python3 tests/test_gpu_correctness.py --mode real --M 8 --backends b0,b1,b2,b3
```

- `sample`: tiny deterministic fixture; pure-Python exact quantized reference.
- `real`: external Layer0 data; torch FP32 quantized reference per active expert
  row. Official B0 may have shape constraints; errors are recorded, not hidden.
- Script separates:
  - quantization algorithm error (weight QDQ reconstruction vs original FP32)
  - kernel implementation error (kernel output vs exact quantized reference).
- Outputs `results/gpu_correctness_<mode>.csv` with `status` PASS/FAIL/ERROR,
  rel L2, cosine, max abs, finite, tolerance. Default tolerance 0.5% rel L2.
- A GPU correctness run is required before marking a new kernel verified.

## 5. Benchmarking

```bash
# Synthetic performance smoke (fast path disabled for B0 by default)
./run_benchmark.sh --mode synthetic --backends b0,b1,b2,b3 --ms 1,8,32,128

# Full target sweep (synthetic):
./run_benchmark.sh --mode synthetic --backends b0,b1,b2,b3 \
  --ms 1,2,4,8,16,32,64,128,256,512,1024

# Real Layer0 data:
export KIT_DATA_ROOT=/data/experiments
./run_benchmark.sh --mode real --config data/configs/real.example.json \
  --backends b0,b1,b2,b3 --ms 1,2,4,8,16,32,64,128,256,512,1024 \
  --output results/benchmark_real_h1.csv

# Sample functional smoke (shapes are small; not performance target):
./run_benchmark.sh --mode sample --backends b1,b2,b3
```

Timing semantics:
- GPU events around the logical projection callable; metadata/grouping/input
  prep/weight load excluded; outputs allocated before and buffers reused.
- W13 logical op = all launches needed for Gate+Up (B0/B1 one call; B2/B3 two
  sequential projection launches on same stream). Down = single GEMM launch.
- Default `fast_path_disabled=true` sets `KERNVANE_C550_FAST_DECODE_OPS=0` and
  `KERNVANE_C550_FAST_MOE_W8A8_W13=0` before torch import. Do not enable
  `--allow-fast-path` for pure B0 comparisons.
- CSV columns include median/mean/std/cv/p95/raw rounds, output dtype, active
  experts, metadata/tile stats, finite, speedup_vs_B0, timing_scope.
- Use at least 5 interleaved rounds for baseline claims; keep raw rounds; report
  median and P95; reject/cause-investigate high CV/outliers.

## 6. Data modes

- **synthetic**: `benchmarks/backend.py::SyntheticProvider` creates valid random
  packed tensors on device with fixed seed (`--seed`, default 20261229) and
  configurable `--synthetic-experts` (default 256). Performance smoke; not model
  accuracy.
- **sample**: deterministic JSON from `data/generate_synthetic.py`; tiny shapes
  (`E=2, M=4, K=64, N_gate/up=8, N_down=16, topk=2`), padded to E_ALLOC=256 with
  zero weights in provider. Functional/reference checks only.
- **real**: `RealProvider` loads external Layer0 packed weights and activation
  store under `KIT_DATA_ROOT` using `data/configs/real.example.json`. No full
  model bundled. Verifies W8A8 file sha256 if configured. Down input derived
  from W8A8 W13 native + SiLU*Up + quant unless supplied; this preprocessing is
  untimed.

## 7. Adding a new kernel / replacing an implementation

1. Start from a copy in a new branch or experimental folder; do not edit
   `results/historical/` evidence.
2. Preserve the ABI contract in `docs/kernel_interface.md`:
   - input `A` int8 contiguous `[rows,K]`, scales fp32 `[rows]`;
   - weight layouts per format (`[E,N,K]`/packed G32 layout, scales, amax);
   - E_ALLOC=256 guards; reject illegal expert ids; explicit metadata convention
     (custom `-1` padding vs official `R` sentinel).
3. Implement in `kernels/` and add compile entry in `build.sh` (keep old kernels
   intact for comparison).
4. Add/extend ctypes binding in `benchmarks/backend.py` with exact argtypes and
   stream handling; add a `BACKEND_CLASSES` entry or config selectable name.
5. Validate numerically:
   - CPU reference extension in `reference/` with unit tests;
   - GPU functional test vs exact quantized reference (`test_gpu_correctness.py`)
     before timing;
   - check finite outputs, illegal/empty/tail expert cases, E=256 expert 255.
6. Benchmark with identical harness, metadata prebuilt, output buffers reused;
   record source `.so` hash, env snapshot, raw rounds, correctness status.
7. Update `docs/baseline_results.md`, `docs/optimization_history.md`,
   `CHANGELOG.md`, and add result CSV under `results/` with clear labels.
8. Never claim speedup over W8A8 from L3 full-pipeline numbers; use independent
   L2 W13/Down single-op data only.

## 8. Adding a new backend / dispatch policy

- Backends must implement `BaseBackend` methods from `benchmarks/backend.py`.
- W13 timed callable must cover complete Gate+Up logical projection; if you add a
  W4A8 dual-output W13 kernel, implement it as one launch in `run_w13` and label
  the change; if using two launches keep both inside timed callable.
- Keep output dtype explicit; if adding bf16 output variant, report both dtype
  and cast semantics.
- Dispatch policy should be shape-based and measured; keep official fallback for
  production-safety until clean baseline proves otherwise.

## 9. Contribution / reporting rules

- Preserve historical validity labels: `VALID`, `INVALID`, `NOT_MEASURED`,
  `L3_ONLY`, `NOT_COMPARABLE`.
- Include toolchain/SDK version, `.so` hashes, metadata builder, active expert
  stats, output dtype, timing boundary, raw rounds for every performance claim.
- Do not commit real model weights, real activation data, SDK binaries, API
  keys/SSH info/tokens, or machine-specific configs/logs. See `.gitignore` and
  `GITHUB_PREPARATION.md`.
- Project license is not yet chosen; do not add a license file without review.
