# W8A8 Kernels (B1 native / B0 official reference)

Shared sources:
- `../common/w13.cu`:
  - `grouped_w13_w8a8_sdot4_kernel<MTILE, MODE>` — Gate+Up dual accumulator,
    shared activation A; MODE 0 pure separate Gate/Up outputs, MODE 1 fused
    SiLU*Up epilogue.
  - `grouped_w13_split_sdot4_kernel<MTILE>` — split outputs, no shared A reuse.
  - `grouped_w13_w8a8_mma_kernel<BM,BN,KCHUNK,DOUBLE,MODE>` — dual accumulator
    MMA; configs 0–3 in launcher.
- `../common/grouped_moe.cu`:
  - `grouped_w8a8_sdot4_reuse_kernel<MTILE>` (Down/W2 and generic grouped).
  - `grouped_mma_w8a8_kernel<BM,BN,KCHUNK,DOUBLE>` (Down/grouped MMA configs 0–3).
- `../common/moe_ops.cu`:
  - `quant_act_i8_kernel` (activation quant), `silu_mul*`, `weighted_reduce*`
    (L3 boundary operations).
- `../common/grouping.cu`: GPU grouping/tiling metadata (custom sentinel `-1`).

Historical supporting W8A8 experiments:
- `../historical/mma_v2.cu` (E5 standalone MMA v2 exploration)
- `../historical/small_m_opt.cu` (E5 small-M)
- `../historical/scale_opt.cu` (E5 sdot scale ablation)
- `../historical/fused_predec.cu`, `../historical/mma_proto.cu` (E4)

B0 official MCTLASS W8A8 is a binary library API (`mctlassEx`) and has no
readable kernel source; see `docs/kernel_interface.md`.

Warnings: compile with MACA 3.10.3.5 via `../build.sh`. Old `.so` builds from
MACA 3.9 are not a clean performance baseline. Verify metadata sentinel ABI
before calling. No GPU validation is claimed by this packaging session.
