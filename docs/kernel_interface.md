# Kernel Interface — W13 and Down Unified Contract

This document defines the existing kernel ABI extracted from E7/Issue89 and the
unified operation boundary used by this kit's benchmark/correctness harness.
Source: `kernels/common/{grouped_moe.cu,w13.cu,grouping.cu,moe_ops.cu}`.

## 1. Logical operations

### W13 (Gate + Up)

- Logical shape: `K=2048`, `N_logical=1024` (Gate 512 + Up 512).
- Input activation `A`: int8 `[M, K]` token rows (contiguous); activation scale
  `sx`: float32 `[M]`.
- Inputs are token rows (`M`); each row is reused by `topk=8` assignments.
  Kernel parameter `a_div=8`; assignment id `aid` maps to activation row
  `arow = aid / 8`.
- Output: logically Gate `[R, 512]` and Up `[R, 512]` where `R = M*topk`, or a
  concatenated `[R, 1024]` where columns `0:512` are Gate and `512:1024` Up.
- Custom kernel layout: Gate/Up stored as two separate weight tensors
  `codes [E,512,2048]` int8 + `scale [E,512]` fp32.
- Official MCTLASS layout: fused `B [E,1024,2048]` int8 (concatenated Gate/Up on
  N), `b_scales [E,1024]` fp32; output bfloat16 `[R,1024]`.
- Boundaries: `mode=0` in `w13.cu` writes separate FP32 Gate/Up (pure GEMM).
  `mode=1` computes `silu(gate)*up` into Gate output buffer (fused epilogue).
  L2 pure GEMM contract uses `mode=0`; SiLU*Up and activation quantization are
  L3 boundary operations and can be replaced independently (`moe_ops.cu
  silu_mul_quant`).

### Down / W2

- Logical shape: `K=512`, `N=2048`.
- Input activation `A` = `qd` int8 `[R, 512]` assignment rows where `R=M*topk`
  (already expanded; `topk=1` at Down dispatch), `a_div=1`.
- Activation scale `sd`: float32 `[R]`.
- Weight: int8 `[E,2048,512]` + scale `[E,2048]` fp32 (W8A8) or packed formats.
- Output: FP32 `[R, 2048]` for custom kernels; bfloat16 `[R, 2048]` for B0.
- Pure GEMM only; weighted reduction/routing weight application is L3 (custom
  kernels support `reduce_mode=0` output rows; `reduce_mode=1` atomic fused
  output, `reduce_mode=2` multiply routing weight; L2 benchmark uses mode 0).

## 2. Backend-specific ABI

### B1 Native W8A8 (`w13.cu`, `grouped_moe.cu`)

`launch_grouped_w13_w8a8_sdot4(Bg, sg, Bu, su, A, sx, out_g, out_u, sorted_ids, expert_ids, N, K, E_alloc, num_tiles, mtile, a_div, mode, stream)`

- `Bg/Bu` int8 `[E,N,K]` contiguous; `sg/su` fp32 `[E,N]` contiguous.
- `A` int8 `[M,K]`; `sx` fp32 `[M]`; `out_g/out_u` fp32 `[R,N]`.
- `N=512`, `K=2048`, `E_alloc=256`, `a_div=8`.
- `sorted_ids` length `num_tiles*mtile` (padded `-1`), `expert_ids` length
  `num_tiles`; each tile has `mtile` rows.
- Supports `mtile ∈ {1,2,4,8,16}`; E9A used mtile 1 (M<=1), 2 (M<=8), 4 (M>8).
- MMA variant: `launch_grouped_w13_w8a8_mma(..., config, a_div, mode, stream)`,
  configs 0: BM16 BN64 K128 double, 1: BM16 BN64 K256 double,
  2: BM32 BN32 K128 double, 3: BM32 BN32 K256 double; `K % KCHUNK == 0`.
- Down: `launch_grouped_w8a8_sdot4_reuse(B, bscale, A, sx, out, sorted_ids, expert_ids, N, K, E_alloc, num_tiles, mtile, a_div, reduce_mode, routing_w, final_out, topk, stream)`
  - `N=2048`, `K=512`, `a_div=1`, `reduce_mode=0`.
  - MMA variant `launch_grouped_mma_w8a8(..., config, ...)` same config list;
    E9A single-op used config=0 for Down MMA.

### B2 Fixed INT4 G32 / B3 Mixed G32 (`grouped_moe.cu`)

`launch_grouped_mixed_sdot4_reuse(data, scales, amax_e, A, sx, out, sorted_ids, expert_ids, N, K, E_alloc, num_tiles, mtile, fixed_tag, a_div, reduce_mode, routing_w, final_out, topk, stream)`

- `data` uint8 `[E,N,K/2]` contiguous; `scales` uint8 `[E,N,K/32]` contiguous;
  `amax_e` fp32 `[E]` contiguous.
- Fixed INT4: `fixed_tag=0`; Mixed G32: `fixed_tag=-1`.
- W13 custom B2/B3 currently calls this kernel **twice** (gate then up) with
  `N=512, K=2048, a_div=8`; there is no W4A8 W13 dual-output kernel yet.
  Benchmark treats the two launches on the same stream as one logical W13 op.
- Down: `N=2048, K=512, a_div=1`, `mtile=1` historically in E9A Down single-op.
- Mixed MMA variant `launch_grouped_mma_mixed(..., config, ...)` exists in
  `grouped_moe.cu` but is not used by E7/E9A default; unmeasured in L2 single-op.
- Constraints: K multiple of 32 for sdot; G=32 hardcoded; `E_alloc=256` guard
  (expert ids must be in `[0,256)`).

### B0 Official MCTLASS W8A8

Function (installed wrapper):
`torch.ops.vllm.mctlassEx_fused_moe_gemm(A, B, C, a_scales, b_scales, bias, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, em, top_k, mul_routed_weight, use_fp8)`

- W13 call: `A` int8 `[M,2048]`, `a_scales` `[M,1]` float32, `B` int8
  `[256,1024,2048]`, `b_scales` `[256,1024,1]` (or `[256,1024]` contiguous),
  `C` bfloat16 `[R,1024]`, `em=sorted_ids.numel()`, `top_k=8`,
  `mul_routed_weight=False`, `use_fp8=False`, `bias=None`.
- Down call: `A` int8 `[R,512]`, `a_scales` `[R,1]`, `B` int8
  `[256,2048,512]`, `b_scales` `[256,2048,1]`, `C` bfloat16 `[R,2048]`,
  `top_k=1`, `mul_routed_weight=False` (test harness does explicit reduce).
- Workspace: internal to MCTLASS (not exposed); custom workspace/grouping is
  external and must not be counted as equivalent.
- **Safe path requirement**: always use official metadata from
  `moe_align_block_size(topk_ids_int32, BM=16, 256, ignore_invalid_experts=True)`.
  Never construct `-1` token padding or pass `filter_expert=True`.
- **Attribution guard**: set `KERNVANE_C550_FAST_DECODE_OPS=0` and
  `KERNVANE_C550_FAST_MOE_W8A8_W13=0` before importing torch/vllm when measuring
  pure B0, because installed wrapper may route M=1 W13 to Kernvane fast path.

## 3. Metadata / padding ABI (critical)

Two incompatible metadata conventions exist; never mix them:

| Field | Custom E7 kernels | Official MCTLASS |
|---|---|---|
| `sorted_ids`/`sorted_token_ids` content | flattened assignment ids `r = token*topk + slot` | same semantic assignment ids |
| padded token sentinel | **`-1`** | **`R = num_valid_tokens`** |
| `expert_ids` padding | `-1` for unused tiles beyond active | processed blocks `[0,256)`, tail `-1` beyond `ntp` |
| num tiles | `len(eids)` active tiles | `ceil(max_padded/BM)`; use `ntp`/EM from official |
| validations | guard `e<0 || e>=E` returns; skip `aid<0` | validate valid ids 0..R-1, sentinel R, processed experts range |

Custom grouping builder used by this kit: `benchmarks/backend.py
build_custom_tiles()` produces E7-style `sids/eids` with `-1` padding. Official
metadata built by `build_official_metadata()` using `moe_align_block_size`.

## 4. Shapes, dtypes, strides, outputs, workspace summary

| Item | W13 custom | Down custom | B0 W13/Down |
|---|---|---|---|
| A layout | int8 contiguous `[M,2048]` | int8 contiguous `[R,512]` | same |
| A scale | fp32 contiguous `[M]`/`[R]` | `[R]` | `[M,1]`/`[R,1]` |
| B layout | gate/up int8 `[E,512,2048]` separate, or packed `[E,512,K/2]` | int8 `[E,2048,512]` or packed | int8 `[E,1024,2048]`/`[E,2048,512]` |
| B scale | fp32 `[E,512]` or packed E4M3 bytes `[E,512,K/32]` | fp32 `[E,2048]` or packed | fp32 `[E,1024]`/`[E,2048]` |
| amax | n/a W8; fp32 `[E]` fixed/mixed | same | n/a |
| Output | fp32 `[R,512]` gate + `[R,512]` up | fp32 `[R,2048]` | bf16 `[R,1024]` / `[R,2048]` |
| Workspace | grouping workspace (`GroupingWorkspace`: counts/offsets/eids/sids/meta) + output buffers | same | internal MCTLASS, not exposed |
| Metadata/tile | `eids/sids` custom, mtile configurable | `eids/sids`, mtile=1 baseline | official metadata BM=16 |

All tensors are row-major contiguous; kernels assume contiguous inputs/outputs.
W13 output column order for concatenated comparison: `[gate(0:512), up(512:1024)]`.
`bias` is `None`; routing weights are not applied in pure GEMM benchmark.

## 5. Unified benchmark boundary (this kit)

For `--projection w13`, timed callable computes complete Gate+Up projection using
each backend's native implementation (B0 single call; B1 dual-output W13 single
call; B2/B3 two sequential projection launches). For `--projection down`, timed
callable computes one Down GEMM. Preparation (quantization, SiLU, grouping,
metadata, allocation) and output buffer reuse are excluded from timing. Each CSV
row records `output_dtype`, `timing_scope`, metadata/tile stats, `finite`, and
`fast_path_disabled`.

## 6. Fusion boundaries (L2 vs L3)

- L2 owns pure GEMM W13/Down outputs. Do not bake routing/reduction into L2 core
  benchmark results; `reduce_mode` exists in custom kernels for L3 use but L2
  benchmark uses `reduce_mode=0`.
- W13 `mode=1` fused SiLU*Up exists in `w13.cu`; it is an optional fused epilogue
  and must be labeled separately, not silently substituted for pure GEMM results.
- `moe_ops.cu` (`quant_act_i8`, `silu_mul_quant`, `weighted_reduce*`) is the L3
  boundary; L3 can replace these independently of L2 kernels.
- For Down input in real benchmarks, `derive_down_inputs_native()` uses W8A8 W13 +
  SiLU*Up + per-row quant as untimed preprocessing; it is not part of Down timing.
