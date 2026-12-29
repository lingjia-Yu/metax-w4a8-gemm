# metax-w4a8-gemm

Kernvane Issue #89 — L2 GEMM kernel development handoff kit for MetaX C550.

This repository is an **independently runnable handoff package** for the L2 GEMM
work (W8A8 / Fixed INT4 G32 / Mixed INT4+E2M1 G32, W13 Gate+Up and Down/W2).
It preserves the validated kernel sources, historical evidence, a pure-Python
CPU reference, unified call interfaces, data modes, and test/benchmark entry
points needed to continue L2 work without access to prior chat history.

> **Verification status (read first)**
> - CPU reference implementation and 16 CPU unit tests pass in this handoff environment.
> - Kernel sources are extracted unmodified from completed experiments; they have
>   **not** been recompiled or executed on GPU during handoff preparation.
> - The GPU correctness/benchmark scripts are provided for the next GPU session and
>   are **not GPU-verified yet**.
> - No new W4A8 speedup claim is made. Current evidence does **not** prove W4A8
>   GEMM beats MCTLASS W8A8.

## Scope and research route

- L1 — Quantization algorithms, numeric formats, accuracy validation
- **L2 — GEMM kernel design and optimization (this repository)**
- L3 — MoE operator optimization (grouping, fusion, activation quant, reduce)
- L4 — End-to-end inference integration in Kernvane

Target model/hardware: Qwen4-35B-A3B MoE, MetaX C550 64 GB, MACA SDK 3.10.3.5,
Torch 2.13.0+metax3.10.3.3, Kernvane commit `1c9191ce`.

Target logical shapes (E=256 experts, TopK=8):

| Projection | K | N (logical) | TopK | Activation rows |
|---|---:|---:|---:|---|
| W13 (Gate+Up) | 2048 | 1024 (512 gate + 512 up) | 8 | M token rows (`a_div=8`) |
| Down / W2 | 512 | 2048 | 1 | R = M×8 assignment rows (`a_div=1`) |

Benchmark M sweep: `1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024`.

## Baselines

| ID | Backend | Weight format | Status in history |
|---|---|---|---|
| B0 | Official MCTLASS W8A8 `mctlassEx_fused_moe_gemm` | per-channel INT8 | M=1 W13 attribution polluted by Kernvane fast path; pure B0 missing |
| B1 | Self-developed Native W8A8 (E7 sdot4 / MMA) | per-channel INT8 | valid single-op observations; old `.so` toolchain caveat |
| B2 | Self-developed Fixed INT4 G32 W4A8 | packed INT4 + E4M3 G32 | single-op W13/Down NOT MEASURED |
| B3 | Self-developed Mixed INT4/E2M1 G32 W4A8 | per-block tag + E4M3 G32 | single-op W13/Down NOT MEASURED; G32 only |

See [docs/baseline_results.md](docs/baseline_results.md) and
[docs/known_issues.md](docs/known_issues.md) before quoting any number.

## Repository layout

```
docs/                 Technical docs (background, ABI, baseline, history, guide)
environment/          setup_env.sh, check_env.py, requirements.txt
kernels/
  common/             Original E7/Issue89 kernels (grouped_moe.cu, w13.cu,
                      grouping.cu, moe_ops.cu, mixed_encoding.cuh)
  w8a8/               W8A8 kernel index (points to common + historical MMA)
  int4_g32/           Fixed INT4 G32 kernel index
  mixed_g32/          Mixed G32 kernel index
  historical/         Earlier E4/E5 experimental kernels (reference only)
reference/            Pure-Python quantization/decode/GEMM references
data/                 Data mode configs, manifest, deterministic generator
benchmarks/           GPU benchmark harness + backend adapters
tests/                CPU unit tests + GPU correctness harness (not yet run)
results/historical/   Frozen L2 audit and E9A/E7 historical evidence
build.sh              Compile current kernels with MACA 3.10.3.5 (not run yet)
run_tests.sh          CPU tests by default; --gpu for GPU functional checks
run_benchmark.sh      Unified benchmark entry point (GPU)
```

## Quick start (CPU only, no GPU required)

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 environment/check_env.py
python3 data/generate_synthetic.py --config data/configs/sample.json
python3 benchmarks/benchmark.py --mode synthetic --dry-run
```

CPU tests need only the Python standard library. They verify the reference
quantization/decode/GEMM math, not any GPU kernel.

## GPU workflow (next session, after review)

```bash
source environment/setup_env.sh
export MACA_PATH=/data/opt/maca-3.10.3   # MACA 3.10.3.5
./build.sh                                # compile with SDK 3.10.3.5; does not run GPU
python3 environment/check_env.py --require-sdk
tests/test_gpu_correctness.py --mode sample --backends b1,b2,b3
./run_benchmark.sh --mode real --backends b0,b1,b2,b3 \
  --ms 1,2,4,8,16,32,64,128,256,512,1024
```

Notes:
- `run_benchmark.sh` disables the Kernvane C550 W8A8 fast decode path by default
  (`KERNVANE_C550_FAST_DECODE_OPS=0`, `KERNVANE_C550_FAST_MOE_W8A8_W13=0`) before
  importing torch, so B0 measures pure `mctlassEx`. Pass `--allow-fast-path` only
  if you explicitly intend to test the fast path.
- Custom kernels use E7-style metadata padded with sentinel `-1`; official MCTLASS
  metadata pads sorted token IDs with sentinel `R` (never `-1`). Never mix them.
- Benchmark timing is GPU-event kernel-only with metadata/grouping/input preparation
  excluded and output buffers reused; W13 includes all launches needed for Gate+Up.

## Data modes

- `synthetic`: on-the-fly deterministic random valid packed tensors (fixed seed);
  performance smoke, no files.
- `sample`: tiny deterministic JSON fixture generated by `data/generate_synthetic.py`
  for reference/functional checks; not a performance target.
- `real`: external Layer0 256-expert packed weights + heldout prefill activations via
  `KIT_DATA_ROOT` and `data/configs/real.example.json`; no weights/activations bundled.

## Documentation

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — cross-session project context
- [HANDOFF.md](HANDOFF.md) — what was done, what is unverified, next steps
- [docs/background.md](docs/background.md)
- [docs/quantization_spec.md](docs/quantization_spec.md)
- [docs/kernel_interface.md](docs/kernel_interface.md)
- [docs/baseline_results.md](docs/baseline_results.md)
- [docs/optimization_history.md](docs/optimization_history.md)
- [docs/known_issues.md](docs/known_issues.md)
- [docs/development_guide.md](docs/development_guide.md)
- [GITHUB_PREPARATION.md](GITHUB_PREPARATION.md)

## License and provenance

No project-wide open-source license has been chosen. Extracted kernels and
historical results originate from internal Issue #89 experiments and require
authorization review before public distribution. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[GITHUB_PREPARATION.md](GITHUB_PREPARATION.md).
