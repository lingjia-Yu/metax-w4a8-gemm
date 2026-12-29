# Background — Kernvane Issue #89 L2 GEMM

## Project

Kernvane Issue #89 studies hardware-friendly low-bit quantization and kernels for
**Qwen4-35B-A3B** MoE inference on **MetaX C550 64 GB**. The L2 layer covers
independent grouped GEMM operators for expert projections:

- **W13** (Gate+Up): K=2048, logical N=1024 (Gate 512 + Up 512), TopK=8,
  token rows M (`a_div=8`).
- **Down / W2**: K=512, N=2048, TopK=1 at dispatch because input is already
  expanded to R = M×8 assignment rows (`a_div=1`).
- E=256 experts, target MoE TopK=8.

## Validated target environment (E8E/E9A actual audit)

Source: `results/historical/e9a_environment.json`,
`issue89_e8e_team_baseline/reports/environment_audit.md`.

| Item | Value |
|---|---|
| GPU | MetaX C550 64 GiB (1 GPU) |
| Driver | 3.100.1 |
| MACA SDK | 3.10.3.5 (`MACA_PATH=/data/opt/maca-3.10.3`) |
| mxcc | 1.0.0 (a4e493749b), target x86_64 |
| PyTorch | 2.13.0+metax3.10.3.3 |
| Python | 3.12.11 |
| vLLM | 0.33.0+empty.kernvane.g1c9191ce1e21 |
| vllm_metax | 0.33.0+kernvane.g1c9191ce1e21.precompiled |
| mctlassEx | 0.1.1+metax3.10.3.3torch2.13 |
| Kernvane commit | `1c9191ce1e21883ab50cca2f956d778a9678f005` |
| Env prefix | `/data/kernvane-env-e8e` (isolated) |

Historical E4/E5/E6/E7 experiments used MACA 3.9.0.31 / torch
2.13.0+metax3.10.1.3 and old `/data/kernvane-env`; their performance cannot be
directly ranked against E9A numbers.

## Research layers

- **L1 Quantization Algorithm**: offline weight QDQ, formats (W8A8, Fixed INT4 G32,
  Mixed INT4/E2M1 G32/G16), activation-aware quantization, activation replay,
  checkpoint alignment. Main research complete; see `docs/quantization_spec.md`.
- **L2 GEMM Kernel Optimization** (this kit): independent W13/Down GEMM kernels
  B0/B1/B2/B3 and performance analysis.
- **L3 MoE Operator Optimization**: GPU grouping, W13 fusion, activation quant,
  SiLU*Up, weighted reduce, dispatch, graph; full routed MoE prototype exists.
- **L4 End-to-End Inference**: E8E reproduced team INT8 deployment baseline
  (Kernvane 1c9191ce); W4A8 not yet integrated.

## Current L2 baseline matrix (summary)

| ID | Backend | Format | Current L2 evidence state |
|---|---|---|---|
| B0 | Official MCTLASS W8A8 | per-channel INT8 | E9A single-op M1 Down, M8/32/128 valid-path records (M1 W13 invalid attribution, fast path; outlier/variance caveats) |
| B1 | Self-developed Native W8A8 | per-channel INT8 | E9A single-op M1/8/32/128 records; `.so` built by old toolchain; output fp32 |
| B2 | Self-developed Fixed INT4 G32 | INT4, per-G32 E4M3 + matrix amax | **L2 single-op NOT MEASURED**; historical old-env + E9A L3 pipeline only |
| B3 | Self-developed Mixed INT4/E2M1 G32 | per-block format tag + E4M3 G32 | **L2 single-op NOT MEASURED**; G32 only; historical old-env + E9A L3 pipeline only |

No clean B0/B1/B2/B3 same-env, same-toolchain, same-output-dtype single-op table
exists yet. The frozen audit `results/historical/L2_baseline_audit.md` documents
all evidence/validity tags; `results/historical/L2_existing_benchmarks.csv` holds
row-level provenance.

## Core technical lineage

1. **L1** quantizes original BF16 expert weights offline into packed formats.
2. **Runtime** quantizes activations per token/assignment row to INT8.
3. **L2 kernels** read packed weights, decode integer codes (SWAR for INT4/E2M1),
   compute integer dot products (`sdot4` or `__builtin_mxc_mma_16x16x16i8`),
   apply per-channel or per-G32 group scales, and accumulate to FP32 output.
4. **L3** fuses grouping, activation quantization, SiLU*Up, weighted reduction.
5. **L4** integrates into Kernvane.

A key lesson already established: 4-bit storage savings do not automatically yield
GEMM speedup on C550; in all measured pipelines so far, W8A8 remains faster than
Fixed/Mixed W4A8, and official MCTLASS leads at larger M. The L2 goal is to test
whether new kernel structures can change that with clean measurements.

## Data and hardware constraints

- No hardware profiler / device disassembly was available historically; all
  instruction/occupancy claims are source-level unless stated otherwise.
- Only one MetaX C550 64 GiB GPU; avoid concurrent GPU jobs with other sessions.
- Never rerun invalidated calls (`E_ALLOC=128` or old Down `-1` token padding).
- Real weights/activations are external and not redistributed in this kit.
