# Baseline Results — Existing Evidence Only (No New GPU Runs)

All numbers below are **historical/existing measurements**, copied from frozen
evidence in `results/historical/`. No new benchmark was run for this handoff.
Validity caveats are mandatory when quoting.

## 1. Existing B0/B1 single-op observations (E9A Continued)

Hardware/runtime: MetaX C550 64 GiB, MACA 3.10.3.5, torch 2.13.0+metax3.10.3.3,
Kernvane `1c9191ce`. Custom B1 `.so` was compiled earlier by MACA3.9 mxcc and run
under new runtime. Timing: GPU event kernel-only; metadata/grouping/plan excluded;
Layer0 256-expert bank, real heldout prefill routes; 3–5 rounds median shown.

| M | Projection | B0 official MCTLASS | B1 sdot4 (core_mma run) | B1 sdot4 (core run) | B1 MMA cfg0 | Validity notes |
|---:|---|---:|---:|---:|---:|---|
| 1 | W13 | 39.40 µs* | 27.20 µs | — | — | *B0 M1 W13 contaminated by fast path; NOT pure B0 |
| 1 | Down | 54.11 µs | 22.65 µs | — | — | B1 2.39x faster; clean-ish (old `.so`, dtype diff) |
| 8 | W13 | 68.08 µs** | 79.91 µs | — | — | **B0 raw rounds [1.2679 ms, 68.08, 58.04] first-round outlier; p95 1.2679 ms |
| 8 | Down | 55.40 µs | 82.88 µs | — | — | |
| 32 | W13 | 100.67 µs | 128.90 µs | 221.94 µs | 320.59 µs | B1 cross-run variance for sdot4 |
| 32 | Down | 59.11 µs | 283.02 µs | 283.03 µs | 179.02 µs | B1 MMA cfg0 faster than sdot4, still official leads |
| 128 | W13 | 163.12 µs | 259.10 µs | 722.89 µs | 577.43 µs | |
| 128 | Down | 97.95 µs | 1075.38 µs | 1075.10 µs | 322.41 µs | Largest gap; official ~3.3x faster than best custom |

Raw files: `results/historical/e9a_smoke_core_raw.csv`,
`e9a_core_raw.csv`, `e9a_core_mma_raw.csv`.

### B2 / B3 single-op

**NOT MEASURED in E9A.** No independent W13/Down single-op latency exists for
Fixed INT4 G32 or Mixed G32. E9A has only L3 full-pipeline rows (below) and old
E4/E5/E6/E7 environment data (not directly comparable).

## 2. E9A Layer0 full MoE pipeline (L3 ONLY — not L2 single-op)

Source: `results/historical/e9a_layer0_perf.csv`. Boundary: official =
MCTLASS W13/Down + PyTorch glue; custom = E7 pipeline (quant + grouping + W13 +
SiLU quant + Down + reduce). Latency median ms, M=1/8/32/128, active experts
8/36/69/107.

| M | B0 official+torch glue | B1 W8A8 custom | B2 Fixed INT4 G32 | B3 Mixed G32 |
|---:|---:|---:|---:|---:|
| 1 | 0.6271 | 0.1667 | 0.1905 | 0.2126 |
| 8 | 0.6243 | 0.3013 | 0.3571 | 0.4593 |
| 32 | 0.6728 | 0.5810 | 0.8250 | 1.0714 |
| 128 | 0.6767 | 1.0635 | 2.1545 | 2.8931 |

Relative observations:
- B0 vs B1 speedup: M1 3.76x, M8 **2.07x**, M32 1.16x, M128 0.64x (official faster).
- B2/B1 slowdown: 1.14x / 1.19x / 1.42x / 2.03x.
- B3/B1 slowdown: 1.28x / 1.52x / 1.84x / 2.72x.
- **2.07x is W8A8 L3 full-pipeline vs official+torch glue at M8, not W4A8 GEMM
  speedup and not official complete fused wrapper comparison.**

Correctness for these pipeline rows: custom W8 vs official pipeline rel L2
0.445–0.664%; Mixed G32 vs official W8 7.64–7.89%; Fixed 8.13–8.53% (relative to
official W8, not BF16 gold).

## 3. Accuracy evidence (algorithm, historical E7 7-layer replay)

Source: `results/historical/aggregate_accuracy_summary.csv`; weighted routed rel
L2 vs BF16 gold; 7 layers (0,7,14,23,25,31,39), independent replay not full model
error propagation.

| Format | weighted routed rel L2 | macro routed rel L2 | worst layer | worst expert |
|---|---:|---:|---:|---:|
| W8A8 | 2.102% | 2.742% | 3.722% (L7) | 5.466% |
| Mixed G16 | 5.438% | 7.928% | 10.611% | 15.119% |
| Mixed G32 | 5.946% | 8.913% | 12.039% | 18.295% |
| Fixed INT4 G32 | 8.884% | 10.308% | 12.885% | 21.444% |

Note: G16 accuracy exists only as historical accuracy/packing; no G16 grouped
kernel latency.

## 4. Kernel correctness evidence

- E9A official vs E7 W8A8 single-op: M1/8/32/128; rel L2 W13 0.1649–0.1667%,
  Down 0.1654–0.1674%; cosine ~0.9999985–0.9999987; max abs W13 ≤0.00778,
  Down ≤0.00390; all finite, no Xnack/Illegal. Source:
  `results/historical/correctness_summary.csv`, `numerical_error.csv`.
- Overnight MACA3.10.3.5 recompile of E7/coopt sources: 14 `.so` rc=0;
  coopt `correctness_full` 4172/4172 PASS; E7 grouping/w13/pipeline/verify PASS.
  This verified correctness after recompilation, not performance.
- Old E_ALLOC=128 real-routing rows INVALID; old Down `-1` padding call triggered
  Xnack and must not be rerun.

## 5. Roofline / bottleneck evidence (existing only)

`results/historical/roofline_analysis.csv` theoretical effective GB/s are ideal
minimum-traffic estimates based on reading each active expert weight once, not
measured HBM counters. Existing E9A observations:
- Small M: weight-read dominated; custom B1 wins M1 Down clean-ish.
- Large M: B0 official effective bandwidth/throughput leads strongly especially
  Down M32/128; custom sdot4 Down degrades steeply (283 µs M32 → 1075 µs M128).
- Mixed/Fixed decode microbenchmarks (old environment): Fixed INT4 decode
  1181.3 GB/s vs copy 1468.9 GB/s; Mixed full decode 878.8 GB/s; SWAR V2
  1117.6 GB/s. These are decode microbenchmarks, not grouped GEMM.
- E4 decode cost decomposition: decode+int dot 470.1 GB/s → +group scale 448.8 →
  cross-group FP32 accum 341.4; scale/accum has measurable cost.
- E5 sdot4 scale predecode upper bound on real Mixed Layer0 only ~2.7% (M128),
  predecode variants ~1–4%; not a main bottleneck for old sdot4.

## 6. Missing for a clean L2 baseline (must be filled first)

1. B0 M1 W13 retest with fast path disabled.
2. B1/B2/B3 same-toolchain MACA3.10.3.5 rebuild + hash/snapshot, then same-clock
   interleaved measurements.
3. B2/B3 independent W13/Down single-op rows (currently NOT MEASURED).
4. Unified output dtype comparison (B0 bf16 vs custom fp32; report both or cast
   explicitly with labels).
5. M=2/4/16/64/256/512/1024 rows (target sweep in this kit; historical only up to
   M128, M256+ missing).
6. Unified active-expert/load/padding stats (M8 active 36 in raw vs 37 in
   expert_load_analysis.csv).
