# PROJECT_CONTEXT — Kernvane Issue #89 Cross-Session Context

Last updated: 2026-12-29 (handoff packaging session, CPU-only).
Primary source of truth: `/data/experiments/issue89_l2_gemm_audit_20261229/`
(frozen copies under `results/historical/`). This file is a recovery map, not a
substitute for source/evidence.

## 1. Overall research goal

Produce hardware-friendly low-bit quantization and kernels for **Qwen4-35B-A3B**
on **MetaX C550 64 GB** (MACA SDK 3.10.3.5, Torch 2.13.0+metax3.10.3.3,
Kernvane commit `1c9191ce`). The work targets expert MoE GEMMs (E=256, TopK=8)
through four layers.

## 2. L1–L4 research route and current status

| Layer | Scope | Status (evidence-backed) |
|---|---|---|
| L1 | Quantization algorithm / formats / accuracy | Core research complete and credible: weight QDQ, INT4 vs E2M1, group-size ablation, Mixed format, activation replay, activation-aware, W4A8 validity, packing/sign-bit reuse, checkpoint alignment. Some reports need errata / version separation. |
| L2 | GEMM kernel design & optimization | Multiple native W8A8/W4A8 kernels and experiments exist (E4/E5/E6/E7/E9A). Audit complete but **no clean B0/B1/B2/B3 single-op W13/W2 matrix** yet; B2/B3 single-op NOT MEASURED; B0 M1 W13 fast-path attribution invalid; toolchain mismatch for custom `.so`. |
| L3 | MoE operator optimization | Complete prototype: GPU grouping, W13 Gate+Up fusion, activation quant, SiLU*Up, weighted reduction, dispatch, graph experiments. E9A Layer0 / 7-layer full pipelines measured; Mixed/Fixed slower than W8A8. |
| L4 | End-to-end inference | Team INT8 deployment baseline reproduced (E8E, commit 1c9191ce, MACA 3.10.3.5) with stability/long-context/steady decode/kvbench; W4A8 not yet integrated; full AutomationBench/score not complete. |

## 3. Core quantization algorithms (L1)

Source: `issue89_weight_quant/src/quantizers.py`,
`quant_algorithm_exploration/`, `issue89_activation_replay/`, and the
encoding ABI in `kernels/common/mixed_encoding.cuh`.

1. **W8A8 baseline format**: per-output-channel symmetric INT8 weight
   `scale = row_amax/127`; per-token symmetric INT8 activation
   `scale = row_amax/127` (RNE, clamp [-127,127], zero-safe).
2. **Fixed Signed INT4 G32** (B2):
   - per expert/projection matrix amax → `gi = amax/(448*7)`;
   - per G32 block: E4M3FN scale code chosen by five-candidate SSE search
     `(1.0, 0.9375, 0.875, 0.8125, 0.75)`; `scale = gi * e4m3(block_code)`;
   - signed INT4 codes (sign-extended, code range maps to -8..7) packed two per byte,
     low nibble = even index; scale byte bit7=0 tag, bits6:0 E4M3 code.
3. **Mixed INT4/E2M1 G32** (B3):
   - matrix amax also gives `gf = amax/(448*6)`;
   - for each G32 block, evaluate both INT4 and E2M1 with the same five-candidate
     E4M3 search and choose the lower-SSE format;
   - scale byte bit7 = tag (0 INT4, 1 E2M1), bits6:0 = E4M3FN scale code;
   - unified INT8 LUT: tag0 sign-extended INT4; tag1 E2M1 magnitude×2 with sign;
     effective E2M1 block scale = `gf * e4m3 * 0.5`.
4. **Mixed G16**: packing/accuracy history only (9 B/block); **no current grouped
   kernel support / latency**. Do not treat G16 accuracy as G16 speed.
5. **Activation quantization**: runtime per-token/per-assignment-row INT8 via
   native `quant_act_i8` / `quant_native` or PyTorch equivalent; for Down input
   `silu_mul_quant` computes SiLU(gate)*up fused with row amax + INT8 quant.
6. **Encoding ABI**: G32 block = 16 data bytes + 1 scale byte = 17 B/block
   ≈ 4.25 bpw + matrix amax; G16 = 8+1 = 9 B/block. Actual `.pt` file bytes
   include container overhead (see `results/historical/mixed_storage_inspect.json`).

Key L1 conclusions (from `issue89_l1_quant_inventory_20261229/inventory_checklist.md`):
- Weight QDQ 960 matrices: Row INT8 mean 0.9514%; INT4 G32 9.1712%,
  E2M1 G32 9.5526%, E2M1 G16 8.8134%; Mixed G32 8.4920% vs Fixed INT4 G32 9.1712%
  (960/960 wins) but Mixed G32 is average worse than Fixed INT4 G16 (8.0421%).
- G64/G128 reverses INT4 vs E2M1 mean advantage; do not generalize G32 result.
- E7 7-layer weighted routed rel L2 vs BF16 gold: W8A8 **2.102%**,
  Mixed G16 5.438%, Mixed G32 5.946%, Fixed INT4 G32 8.884%.
- Activation-aware fixed-data (recollected): G32 Mixed-act W4A16 Full/MoE
  10.5660/5.6976%; W4A8 adds ~+0.1–0.4 pp over W4A16.

## 4. Current baselines (L2)

- **B0** = official MCTLASS W8A8 `torch.ops.vllm.mctlassEx_fused_moe_gemm`
  (installed vllm_metax wrapper → `mctlassEx.FusedMoeGEMM` → binary libmctlassEx).
  Output bfloat16; internal workspace. Fast path `try_fast_w8a8_moe_gemm` intercepts
  M=1 W13 (K2048,N1024, `_W13_MAX_M_BY_KN=1`) unless env disables it.
- **B1** = self-developed E7 Native W8A8 (`w13.cu`, `grouped_moe.cu` sdot4/MMA).
  Output float32; custom grouping metadata; old `.so` built with MACA3.9 mxcc then
  run under 3.10.3.5 runtime.
- **B2** = Fixed INT4 G32 W4A8 (`grouped_mixed_sdot4_reuse<MTILE,0>`). No
  independent E9A single-op data; sdot4 only (no grouped Fixed MMA in E7 path).
- **B3** = Mixed INT4/E2M1 G32 (`grouped_mixed_sdot4_reuse<MTILE,-1>`). G32 hardcoded;
  no E9A single-op data; mixed MMA kernel exists but not used by E7/E9A default.

Only existing clean-ish L2 comparison is E9A B0 vs B1 M1 Down and M8/32/128 W13+Down
with caveats (output dtype, old toolchain, outliers, cross-run variance, M1 W13 B0
attribution invalid). No full B0/B1/B2/B3 same-environment table exists.

## 5. Historical experiment directory index

Server root `/data/experiments/` (read-only history; do not modify):

| Directory | Role / status |
|---|---|
| `issue89_l2_gemm_audit_20261229/` | **Primary recovery entry** (L2 inventory, baseline audit, existing benchmark CSV, optimization history, bottleneck analysis, experiment plan). Frozen copy in `results/historical/`. |
| `quant_algorithm_exploration/` | L1 Mixed/sign-bit/adaptive/outlier/codebook exploration. |
| `issue89_weight_quant/` | L1 weight QDQ reproduction, 960-matrix extended results, robustness. |
| `issue89_activation_replay/` | L1 activation capture/replay, activation-aware, W4A8; reports need errata/version separation. |
| `issue89_checkpoint_alignment/` | Read-only exact checkpoint/INT8/non-expert/MTP alignment evidence. |
| `issue89_c550_native_kernels/` | Early native C550 decode/fused/grouped (historical; superseded speed). |
| `issue89_c550_cooptimization/` | E4 decode/SWAR/layout/codebook/scale cost/fused/MMA proto/real weights/grouped; E_ALLOC=256 fix; old E_ALLOC=128 rows INVALID. |
| `issue89_c550_scale_mma/` | E5 scale ablation, MMA v2, C3, small-M, real routing stage sums. |
| `issue89_c550_moe_fusion/` | E6 quant/SiLU/reduce/grouped/pipeline/graph/accuracy. |
| `issue89_c550_moe_engineering/` | E7 GPU grouping/W13 fusion/dispatch/cross-layer/graph/accuracy/adapter. Main source of B1/B2/B3 kernels. |
| `issue89_overnight_revalidation/` | Report revalidation, MACA3.10.3 independent recompile 14 `.so`, 4172/4172 correctness; old Stage5 failure log. |
| `issue89_e8e_team_baseline/` | E8E team INT8 deployment baseline reproduction (L4). Environment audit reference. |
| `issue89_e9a_mctlass_comparison/` | Old E9A safe validation; old Down `-1` padding failure; do not rerun old call. |
| `issue89_e9a_continued/` | Latest E9A Continued single-op B0/B1, Layer0/7-layer pipeline, graph, ablation (run under MACA3.10.3.5 runtime). |
| `issue89_maca3103/` | SDK 3.10.3 isolated source copies/build env. |
| `issue89_qwen4_baseline_reproduction/`, `issue89_qwen4_kvbench_baseline/`, `issue89_qwen4_optimized_baseline/`, `issue89_e8f_automationbench/` | L4 / service / benchmark context, not L2 evidence. |
| `issue89_l1_quant_inventory_20261229/` | L1 audit checklist (frozen in docs context). |
| `issue89_l2_h1_clean_baseline/`, `issue89_l2_kernel_design/` | Created by another active Session during handoff; **do not modify/depend on/package** until complete. |

## 6. Key source entry points

Kernels (now extracted to `kernels/common/`):
- `/data/experiments/issue89_c550_moe_engineering/kernels/grouped_moe.cu`
  — W8A8 sdot4, Fixed/Mixed sdot4, W8A8 MMA, Mixed MMA, launch wrappers.
- `.../kernels/w13.cu` — W13 dual-accumulator sdot4/MMA, split sdot4.
- `.../kernels/moe_ops.cu` — `quant_act_i8`, `silu_mul`, `silu_mul_quant`,
  `weighted_reduce`, `weighted_reduce_masked`.
- `.../kernels/grouping.cu` — GPU grouping; custom padding sentinel `-1`.
- `/data/experiments/issue89_c550_cooptimization/src/common/mixed_encoding.cuh`
  — encoding ABI, E4M3 decode, unified LUT, SWAR INT4 unpack.
Python wrappers / harnesses (server):
- `issue89_c550_moe_engineering/python/{e7_common.py,e7_pipeline.py,moe_common.py,reference.py,runtime.py,build_exp7.py}`
- `issue89_e9a_continued/scripts/{e9a_core.py,e9a_moe.py,e9a_ablate.py,e9a_load.py}`
- Official wrapper: `/data/kernvane-env-e8e/lib/python3.12/site-packages/vllm_metax/model_executor/layers/quantization/_python_api_ops.py:557`
  and fast path `.../vllm_metax/ops/c550_moe_kda_ops.py:547`.
- Official ABI audit: `issue89_e9a_mctlass_comparison/official_abi_audit.md`.

## 7. Confirmed conclusions

- E9A B0/B1 single-op correctness: rel L2 ~0.165–0.167% W13 and Down,
  cosine ~0.9999986, finite; M=1/8/32/128; 256-expert Layer0 bank.
- E7/E9A Layer0 L3 full pipeline: B1 W8A8 M1/8/32/128 =
  0.1667/0.3013/0.5810/1.0635 ms; B2 Fixed 0.1905/0.3571/0.8250/2.1545 ms;
  B3 Mixed 0.2126/0.4593/1.0714/2.8931 ms. **L3 only**.
- E9A single-op B0 vs B1 GPU-event medians (ms):
  - M1 Down: B0 0.05411 vs B1 0.02265 (B1 2.39x faster, clean-ish).
  - M8 W13: B0 0.06808 (first-round outlier 1.2679) vs B1 0.07991;
    M8 Down: B0 0.05540 vs B1 0.08288.
  - M32 W13: B0 0.10067 vs B1 sdot4 0.12890 (core_mma) / 0.22194 (core);
    Down: B0 0.05911 vs B1 sdot4 0.28302, MMA cfg0 0.17902.
  - M128 W13: B0 0.16312 vs B1 sdot4 0.25910 / MMA cfg0 0.57743;
    Down: B0 0.09795 vs B1 sdot4 1.07538 / MMA cfg0 0.32241.
- Official MCTLASS clearly leads at larger M on existing records; largest gap is
  Down/W2. B2/B3 single-op performance is unmeasured.
- B2/B3 are slower than B1 W8A8 in all E9A L3 pipeline M points; Mixed/Fixed
  currently are storage/accuracy Pareto tracks, not speed wins.
- Existing custom kernels verified correctness 4172/4172 (coopt/E4-E7) and E7
  tests PASS on MACA3.10.3.5 recompilation (correctness only, no perf rerun).
- Checkpoint alignment: self row INT8 matches official checkpoint INT8 codes/scales
  exactly for 36/960 matrices; non-expert 992 tensors exact; MTP 768 exact.

## 8. Invalidated / non-comparable conclusions (do not reuse)

- Old `E_ALLOC=128` real-routing results (32 rows in E4) are **INVALID**; use
  E_ALLOC=256 + guards. Never rerun old 128-bank configs.
- Old E9A Down custom metadata using `-1` token padding + `filter_expert=True`
  caused Xnack/IllegalAddress; **do not rerun**. Use official
  `moe_align_block_size(..., ignore_invalid_experts=True)` sentinel `R`.
- E9A M1 W13 `official` result may hit Kernvane fast path; **not pure B0**.
- MACA 3.9 vs 3.10.3.5 historical performance cannot be directly ranked; old
  `.so` cross-toolchain caveat remains.
- "2.07x" is an E9A L3 W8A8 full-pipeline observation vs official+torch glue at
  M8; it is **not** a W4A8 GEMM speedup and not an official complete fused wrapper
  comparison.
- L2 single-op and L3 full-pipeline data must never be mixed in one conclusion.
- Mixed G32 does not beat Fixed INT4 G16 on average; Oracle Mixed ≠ per-block Mixed.
- G16 accuracy has no G16 kernel latency; do not infer speed.
- No hardware profiler/disasm evidence; all ISA/occupancy claims remain
  source-level or hypotheses.

## 9. Current bottlenecks

- Down/W2 large-M gap (M32/128) between custom and official MCTLASS is largest;
  likely tile/padding/MMA efficiency, short K=512 scale/overhead, not yet proven
  (no profiler counters).
- W13 large-M dual-output/MMA efficiency gap.
- Packed decode + per-G32 scale FP32 accumulation cost in Mixed; old sdot4 scale
  predecode upper bound only ~2.7–4%, so avoid repeating old negative attempts.
- Small-M launch/grouping/metadata overhead; B1 W8A8 leads M1 Down, but W4A8 not yet
  shown faster in L2.
- Clean baseline attribution and same-toolchain rebuild missing.

## 10. Open problems / next directions

1. **H1 clean baseline** (highest priority): disable fast path for B0; rebuild
   B1/B2/B3 with MACA3.10.3.5; measure B0/B1/B2/B3 independent W13/W2 across
   M=1..1024; unify output dtype comparison; fix metadata/active-expert stats.
2. **H2 Down/W2 large-M MMA + padding-aware tiles** (M32..256, BM/BN/KCHUNK/double).
3. **H3 W13 W4A8 fused dual-output/group-scale MMA**.
4. **H4 small-M W4A8 specialization** (M1..8, weight reuse).
5. **H5 Mixed/Fixed G32 packed decode + scale path** new hypotheses only; stop if
   gain <5% as old evidence predicts.
6. Optional: G16 kernel (not started), public checkpoint repack validation,
   M256/512/1024 coverage, profiler/disasm availability.

See `docs/optimization_history.md`, `docs/bottleneck` summaries and the frozen
`results/historical/L2_experiment_plan.md` for full details and stop criteria.
