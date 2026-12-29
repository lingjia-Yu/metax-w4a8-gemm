# Optimization History — What Was Tried and What Remains

Summary of completed experiments E4–E9A (full details and raw tables:
`results/historical/L2_optimization_history.md`,
`L2_bottleneck_analysis.md`, `L2_existing_benchmarks.csv`).

**Environment warning:** E4/E5/E6/E7 used MACA 3.9.0.31 / torch
2.13.0+metax3.10.1.3 / old vllm. E9A ran under MACA 3.10.3.5 runtime but custom
so files were old-toolchain builds. Do not directly rank performance across
environments; historical numbers are mechanism/optimization evidence only.

## Optimization method status

| # | Method | Status / key evidence | Reusable lesson |
|---:|---|---|---|
| 1 | Packed weight loading | Tried E4–E7. Fixed INT4 decode near copy bandwidth, Mixed full decode lower (878.8 GB/s). | Storage saving ≠ speed; decode + format select cost matters. |
| 2 | Vectorized load | `uint4` loads in grouped/w13/MMA kernels; no isolated ablation. | Keep vectorized loads; no standalone speedup claim. |
| 3 | Coalesced access / layout | E4 L1 Separate 1072.9 vs L0 1003.3 GB/s; padded L4 no net gain (physical bpw up). | Separate data+scale layout best; avoid padded layout repeat. |
| 4 | SWAR decode | V2 branchless SWAR 1117.6 GB/s vs LDS LUT 1092.9; adopted in E7 Mixed. | Keep branchless SWAR; Mixed still slower than W8. |
| 5 | LUT decode | V0 LDS LUT usable; register LUT V5 33.1 GB/s; constant LUT ~129 GB/s. | Avoid register/constant LUT; LDS LUT not adopted final. |
| 6 | Branchless decode | V2 SWAR branchless > branch V3 997.7 GB/s; E7 uses mask/tag select. | Prefer branchless mask/tag mux. |
| 7 | Fused decode + dot | E4/E5/E6/E7; E4 optimized Mixed ~1.02–1.11x over old Mixed but still slower than self W8A8. | Decode fusion alone did not close W8 gap. |
| 8 | Weight prepacking | Offline Layer0 256-expert packed weights; benchmark excludes pack time. | Prepack offline; actual layout/checkpoint repack needs validation. |
| 9 | INT8 MMA | E5 MMA v2 W13 M128 W8 0.0278 ms; E9A cfg0 slower than sdot4 for W13; MMA helps Down M32/128 but still behind official. | MMA tile/config is shape-dependent; cfg0 double-buffer resource regression. |
| 10 | Scale MMA | **Not found/native API absent**; all scales are FP32 epilogue/group FMA. | Do not claim hardware scale-MMA tried; optimize FP32 scale path if possible. |
| 11 | Group-wise scale fusion | Mixed G32 per-block scale fused in kernel; E4 D12/D13 shows measurable scale/accum cost. E5 sdot scale predecode upper bound ~2.7%. | Scale decode not sole bottleneck in old sdot4; MMA path untested. |
| 12 | Shared memory | W13 shared A dual accumulator F3/F5 improved M128 ~1.4x; MMA uses shared A/B; LDS scale staging negative. | Shared reuse benefits W13; beware resource pressure/LDS staging. |
| 13 | Double buffer | E5 MMA v2 double buffer strong; E7 MMA cfg0 double-buffer regression. | Config/shape-dependent; test controlled ablations. |
| 14 | Register reuse | Persistent all-M / register LUT severe regressions; local dual accumulator positive. | Avoid extreme persistent register residency. |
| 15 | Tile size tuning | Config sweep 48 rows; best depends on M/projection; M32/128 custom best still slower official. | Tune but do not overfit single M; keep dispatch table measured. |
| 16 | Warp-level optimization | 4-wave64 pattern; blockDim.x bug caused ~40% regression; compile-time THREADS fixed. | Keep compile-time constants; no profiler occupancy evidence. |
| 17 | Small-M specialization | E5 small-M 2–6%; E6/E7 MTILE1/2; E9A M1 best sdot4 mt1; W4A8 M1 pipeline still slower W8. | Small-M W4A8 speed over W8 not yet demonstrated. |
| 18 | Weight reuse | W13 shared A across Gate/Up; grouped MTILE reuse B across rows; E6 unique activation reuse. | Reuse opportunities exist but padding/tile limits remain. |
| 19 | Kernel dispatch | E7 projection-aware sdot/MMA thresholds; hybrid expert-load dispatch negative; E9A only config selection. | Dispatch by shape feasible; hybrid dispatch overhead not worth it historically. |

## Known negative / do-not-repeat directions

- Old E_ALLOC=128 real-routing configs (invalid/UB) — never rerun.
- Old Down custom metadata with `-1` token padding — Xnack/IllegalAddress; use
  official metadata.
- Dynamic register LUT arrays / constant LUT; padded layout L4; all-M persistent
  kernels; LDS scale staging (S6) / register scale prefetch (S5) as main fixes;
  all-expert-load hybrid dispatch; single-block grouping; pure sdot4 for large M
  Down/W13; repeated predecode/scale ablations without new hypothesis.
- G16 grouped kernel does not exist; do not label G16 accuracy as speed.
- Mixed/Fixed currently slower than W8A8 in E7/E9A full pipeline; W4A8 has not
  proven > W8A8.

## Existing best custom configurations (E9A ablation, config selection only)

From `results/historical/optimization_ablation.csv` (old-built custom libs):
- M1: W13 sdot4 mt1 0.02790 ms; Down sdot4 mt1 0.02335 ms.
- M8: W13 sdot4 mt2 0.07972 ms; Down sdot4 mt4 0.08727 ms.
- M32: W13 sdot4 mt4 0.22382 ms; Down MMA cfg0 BM16 0.17966 ms.
- M128: W13 MMA cfg2 BM32 0.41613 ms; Down MMA cfg2 BM32 0.32133 ms.
These are config observations, not source-level optimization wins; full
same-toolchain clean re-measurement is required.

## Direction guidance (from frozen plan H1–H5)

1. **H1** Fix baseline attribution/toolchain/output dtype, complete B0–B3
   single-op W13/W2 matrix. This is prerequisite for any speed claim.
2. **H2** Large-M Down/W2 MMA + padding-aware tiles (highest expected ROI;
   largest gap to official).
3. **H3** W13 W4A8 dual-output / group-scale MMA.
4. **H4** Small-M W4A8 specialization / weight reuse.
5. **H5** New packed decode + scale representation path; stop quickly if gain
   <5% as old evidence predicts.

Keep raw per-round CSVs, source hashes, environment snapshots, correctness
gates, and failure logs for every new experiment.
