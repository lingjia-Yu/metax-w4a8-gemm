# Known Issues and Mandatory Pitfalls

Read this before running or reporting any L2 experiment.

## Invalidated / dangerous historical paths

1. **Old E_ALLOC=128 real-routing results are INVALID.**
   - 32 rows in E4 `invalidated_results.csv` used bank size 128 while real expert
     IDs reach 255 without guard (out-of-bounds).
   - Fix: always `E_ALLOC=256` plus host/device bounds guards. Never rerun old
     128-bank configs or quote their latency/breakdown.

2. **Old Down custom metadata `-1` token padding caused Xnack/IllegalAddress.**
   - `issue89_e9a_mctlass_comparison/logs/old_stage5_single.py` +
     `filter_expert=True` is invalid; **do not rerun**.
   - Official ABI: `moe_align_block_size(topk_ids_int32, BM=16, num_experts=256,
     ignore_invalid_experts=True)`; token padding sentinel is **num_valid_tokens
     `R`**, not `-1`; tail expert_ids `-1` only beyond `ntp`; use
     `filter_expert=False`.
   - Custom E7 kernels use `-1` padding in their own `sorted_ids`; never pass
     official `sorted_ids` (sentinel `R` is a valid index for custom kernels and
     would be read as out-of-range assignment!) directly to custom kernels.
     `benchmarks/backend.py` builds separate metadata per backend.

3. **M1 W13 official result may hit Kernvane fast path.**
   - Installed wrapper `_python_api_ops.py:557` calls `try_fast_w8a8_moe_gemm`
     (`c550_moe_kda_ops.py:547`) before MCTLASS. For W13 K=2048,N=1024,
     `_W13_MAX_M_BY_KN[(2048,1024)] = 1`; default
     `KERNVANE_C550_FAST_DECODE_OPS=1` / `KERNVANE_C550_FAST_MOE_W8A8_W13=1`.
   - Existing E9A M1 W13 official 39.40 µs is **not pure B0**.
     Set both env vars to 0 before importing torch/vllm and record env snapshot.
   - M1 Down K=512 and M>=8 W13/Down do not satisfy fast guard per audit, but
     verify each run.

4. **MCTLASS call must reuse verified safe path.** Do not invent custom metadata,
   do not pass `-1` token padding, do not pass `topk=8` for Down expanded rows
   (Down topk=1, batch_size = R = M*8).

5. **Pure B0 requires independent verification.** The official complete fused MoE
   wrapper was not readily callable in historical env; B0 single-op + torch glue
   is not equivalent to a complete official fused wrapper. Check actual call path
   and fast path flags in every new run.

## Comparability / reporting traps

6. **MACA 3.9 vs 3.10.3.5 historical performance cannot be directly ranked.**
   E4/E5/E6/E7 performance is old environment; E9A B1/B2/B3 `.so` were compiled
   by old `/opt/maca` mxcc and run under new runtime. Correctness was revalidated
   after MACA3.10.3.5 rebuild (4172/4172), but performance was not re-measured.
   New kit `build.sh` targets 3.10.3.5; rebuild and hash before ranking.

7. **"2.07x" is an L3 W8A8 full-pipeline observation (M8, official+torch glue),
   not W4A8 GEMM acceleration.** Never quote it as L2 result.

8. **Current W4A8 has NOT been shown to beat MCTLASS W8A8.** Existing single-op
   B2/B3 data is missing; L3 B2/B3 are slower than B1. Do not claim W4A8 speed
   advantage without new clean data.

9. **Do not mix L2 single-op and L3 full-pipeline data.** L3 includes quant,
   grouping, SiLU, reduce, torch glue; single-op excludes all of that. Also do
   not mix synthetic/random routing with real heldout routes.

10. **Output dtype mismatch:** B0 official output is bfloat16; custom B1/B2/B3
    output is float32. Always report dtype and compare explicitly (e.g., both
    values, or cast with label). `max_abs` across dtypes can be dominated by
    rounding; rel L2 ~0.165% historical was B0 bf16 vs B1 fp32.

## Data / measurement data-quality issues

11. **M8 active expert stat inconsistency:** raw E9A `e9a_smoke_core_raw.csv`
    has 36 active experts; `expert_load_analysis.csv` has 37. Regenerate stats
    from the same routing tensor; do not mix.
12. **M8 W13 B0 outlier:** raw rounds `[1.2679ms, 68.08µs, 58.04µs]`; median/mean
    distorted, p95 1.2679ms. Use more rounds/warmup and report raw rounds; do not
    cherry-pick fastest.
13. **B1 cross-run variance M32/M128 sdot4:** W13 0.1289 vs 0.2219 ms (M32),
    0.2591 vs 0.7229 ms (M128) between core_mma and core runs. Treat as
    measurement inconsistency needing controlled interleaved rerun.
14. **Old activation dataset lost / already replaced:** original 256 activation
    files are gone; current data is `RECOLLECTED_NEW_DATA_NOT_ORIGINAL`. Old
    activation-aware/W4A8 published numbers must be separated from revised values.
    Long prompts truncated to 315 tokens due historical GDN Triton issue.
15. **Checkpoint weight equivalence:** Layer0 packed weights used in E7/E9A came
    from offline BF16→INT8/packing, not extracted from public model checkpoint;
    separate checkpoint alignment evidence shows exact match for tested INT8
    matrices, but public checkpoint full extraction/repack validation remains a gap.

## Missing implementation / evidence

16. **B2/B3 single-op W13/Down not measured**; no G16 grouped kernel; no
    Mixed G16 latency; Mixed MMA kernel exists but unused/unmeasured in L2.
17. **M256/512/1024 not measured historically**; full pipeline Graph not tested;
    no hardware profiler counters or device disassembly. All occupancy/ISA
    bottleneck causal claims are hypotheses unless independently proven.
18. **W4A8 grouping/G32 hardcode:** `constexpr int G=32` in `grouped_moe.cu`;
    G16 requests cannot silently use this kernel.
19. **W4A8 W13 is two launches** (Gate then Up) in current baseline; do not
    describe it as dual-output fused kernel. Timing boundary includes both
    launches on same stream.
20. **Old Down Stage5 failure** may leave GPU error state? Historical records
    show E8E/E9A later healthy; always check `mx-smi`/health before runs and stop
    on Xnack/IllegalAddress/NaN.

## Kit-specific untested status

21. This handoff package's GPU scripts (`build.sh` actual compile,
    `benchmarks/*`, `tests/test_gpu_correctness.py`) were **not executed on GPU**
    during preparation. Do not mark them verified until run and reviewed.
22. Sample fixture shapes are intentionally small (not performance targets) and
    B0/official MCTLASS may reject non-standard tiny shapes; record errors as
    SKIP/ERROR, do not fabricate pass.
23. Real data requires `KIT_DATA_ROOT` external paths and authorized access; no
    weights or real activations are in the repo. W8 file sha256 checks are optional
    but enabled by the example config; adjust only with explicit provenance note.
