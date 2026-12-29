# L2 Inventory — Issue #89 GEMM Kernel Optimization Baseline Audit

- 阶段：L2.0 Baseline Audit / L2.1 Existing Performance Analysis
- 日期：2026-12-29（UTC 约 07:00 之后；本轮仅 CPU 轻量只读分析）
- 输出目录：本地 `D:\Temp\opencode\issue89_l2_gemm_audit_20261229\`；服务器独立目录 `/data/experiments/issue89_l2_gemm_audit_20261229/`
- 约束执行：**未使用 GPU、未重新运行 benchmark、未编译内核、未修改任何已有代码/数据/环境、未停止其他进程**；仅读取 `summary/report/failed_attempts/CSV/JSON/kernel source`。
- 重要：本轮没有启动新的 GPU 实验；所有数值均为既有实验的历史/现有实测记录，不是本轮新测量。

## 1. 盘点范围

已检查目录：

1. `/data/experiments/issue89_c550_native_kernels` — 第一阶段原生 C550 decode/fused/grouped（历史基础；部分速度已被 E4/E5 取代；120/120 correctness；旧 E_ALLOC=128 real-routing 行 INVALID）
2. `/data/experiments/issue89_c550_cooptimization` — E4 Co-optimization（decode/layout/codebook/scale cost/fused/MMA proto/真实权重/grouped；E_ALLOC=256 修复与 4172/4172）
3. `/data/experiments/issue89_c550_scale_mma` — E5 Scale/MMA v2/C3/small-M/真实路由阶段和
4. `/data/experiments/issue89_c550_moe_fusion` — E6 quant/SiLU/reduce/grouped/pipeline/Graph/accuracy
5. `/data/experiments/issue89_c550_moe_engineering` — E7 GPU grouping/W13/dispatch/cross-layer/Graph/accuracy/adapter
6. `/data/experiments/issue89_overnight_revalidation` — 报告复验、SDK3.10.3 独立重编译/4172 correctness、旧 Stage5 失败记录、修正草案
7. `/data/experiments/issue89_e9a_mctlass_comparison` — 旧 E9A（仅安全最小验证；旧 Down -1 padding Xnack 禁止重跑）
8. `/data/experiments/issue89_e9a_continued` — E9A Continued（最新 B0/B1 single-op、Layer0 full pipeline、7层、Graph、config ablation）
9. `/data/experiments/issue89_checkpoint_alignment` — 最新 checkpoint/INT8/非专家/MTP 对齐证据（只读引用；无汇总报告）
10. 参考环境/材料：`/data/kernvane-env-e8e`（最新 installed vllm_metax/mctlassEx 源码路径仅用于审计）、`/data/kernvane-e8e-src`、`/opt/maca`（旧）与 `/data/opt/maca-3.10.3`（新）。

未作为 L2 性能证据：`issue89_e8e_team_baseline` / `issue89_e8f_automationbench` / `issue89_maca3103`（服务基线与评测环境，非 L2 GEMM）；`issue89_qwen4_*` / kvbench（整模型服务性能）。

## 2. 文件与产物盘点

### 2.1 最新关键实验（E9A Continued；新环境 MACA 3.10.3.5）

- `scripts/e9a_core.py`：P0 B0 official wrapper vs E7 custom W8A8 single-op W13/Down。
- `scripts/e9a_moe.py`：P1 Layer0 full routed MoE（B0=official W13/Down+torch glue；B1/B2/B3=E7 pipeline）。
- `scripts/e9a_ablate.py` + `results/optimization_ablation.csv`：48 行 config ablation（仅配置选择，无 C++ 源码优化）。
- `scripts/e9a_graph.py` + `results/cuda_graph_comparison.csv`：M8 单算子 Graph（非完整 pipeline）。
- `results/e9a_smoke_core_raw.csv`（M1/M8）、`e9a_core_raw.csv`（M32/M128 core run）、`e9a_core_mma_raw.csv`（M32/M128 include MMA cfg0）— **原始逐轮数据**。
- `results/e9a_layer0_perf.csv`（Layer0 B0/B1/B2/B3 full pipeline）、`e9a_seven_layer.csv`（7层 B0 vs B1）。
- `results/expert_load_analysis.csv`、`roofline_analysis.csv`、`numerical_error.csv`、`optimization_summary.json`、`dispatch_policy.json`。
- `results/e9a_safe_*` 与 `metadata_validation.json` 在旧 `issue89_e9a_mctlass_comparison` 和 overnight；E9A continued 使用官方 `moe_align_block_size(..., BM=16, E=256, ignore_invalid_experts=True)`；metadata sentinel/ntp/tail 检查通过。
- 报告：`reports/first_performance_report.md`、`profiling_report.md`、`correctness_report.md`、`grouped_moe_report.md`、`mixed_precision_report.md`、`integration_recommendation.md`、`failure_log.md`、`results/failed_attempts.md`。

### 2.2 较早优化实验（旧环境 MACA3.9.0.31/torch2.13.0+metax3.10.1.3；性能不可与 E9A 直接混比）

- E4：`summary.md`, `report.md`, `failed_attempts.md`, `results/final/table1..table8`, `results/audit/invalidated_results.csv`, `results/audit/correctness_full.csv`, `src/{decode,dot,common}/*`, `results/kernels/*`, `results/layout/*`, `results/routing/*`。
- E5：`summary.md`, `report.md`, `failed_attempts.md`, `next_steps.md`, `kernels/{mma_v2.cu,scale_opt.cu,small_m_opt.cu,c3_opt.cu}`, `results/{mma,scale_opt,small_m,c3,routing,baseline,profiling}/*`。
- E6：`summary.md`, `report.md`, `failed_attempts.md`, `kernels/{grouped_moe.cu,moe_ops.cu}`, `results/{pipeline,grouped,quant,silu,reduce,accuracy,baseline}/*`。
- E7：`summary.md`, `report.md`, `failed_attempts.md`, `README.md`, `kernels/{grouping.cu,w13.cu,moe_ops.cu,grouped_moe.cu}`, `python/{e7_common.py,e7_pipeline.py,moe_common.py,moe_pipeline.py}`, `results/{w13,grouping,dispatch,cross_layer,graph_dynamic,accuracy,integration}/*`。
- Native kernels：`summary.md`, `report.md`, `results/correctness/correctness.csv`, `results/final/table1..table6`；其早期速度已被 E4/E5/E6/E7 大幅改进/取代。

### 2.3 正确性/修复/排除证据

- E4/E5/E6/E7：`correctness_full`、`correctness.csv`、`audit/correctness_summary.json`、`results/verification_restore/full/correctness_summary.json`。
- Overnight：`results/stage4/correctness_summary.json`（MACA3.10.3.5 独立重编译 14 个 so，4172/4172 PASS；E7 tests PASS）；`failure_log.md`（旧 Stage5 Xnack）。
- 旧 E_ALLOC=128 真实路由：`issue89_c550_cooptimization/results/audit/invalidated_results.csv`（32 行 INVALID）与 `failed_attempts.md` #1；不得用于 L2。
- 旧 Down 错误 metadata：`issue89_e9a_mctlass_comparison/down_failure_analysis.md`、`logs/old_stage5_single.py`；不得重跑；E9A Continued 修复验证通过。
- Checkpoint 对齐：`issue89_checkpoint_alignment/{dequant_36_summary.json,dequant_960_summary.json,unquantized_summary_small.json,dequant_mtp_all_summary.json,activation_comparison_summary.json,active_expert_mismatch_check.json}`（INT8 codes/scales exact；仅用于 B0/B1 权重来源核对，不改变 L2 计时结论）。

## 3. 关键审计发现（先看）

1. **B0 的 M=1 W13 数据存在归因污染风险（新发现）**：
   - E9A `e9a_core.py` 调用 `torch.ops.vllm.mctlassEx_fused_moe_gemm`；installed `_python_api_ops.py:557` 在进入 `mctlassEx.FusedMoeGEMM` 前先调用 `try_fast_w8a8_moe_gemm`（`c550_moe_kda_ops.py:547`）。
   - 该 fast path 对 W13 条件（K=2048,N=1024）`_W13_MAX_M_BY_KN[(2048,1024)] = 1`，默认开关 `KERNVANE_C550_FAST_DECODE_OPS=1` / `KERNVANE_C550_FAST_MOE_W8A8_W13=1`；M=1 W13 满足条件（BM=16，topk=8，a_scales M）。
   - `/root/.cache/kernvane/c550_moe_kda/libkernvane_c550_moe_kda_910161bc5672.so` 存在（mtime 2026-12-28 10:53），且 `.lock` mtime 2026-12-29 14:13:41 +0800 与 E9A 运行时间吻合；E9A 日志没有记录 fast-path 命中（该路径静默返回 True）。
   - 因此 `E9A smoke M1 W13 official`（39.40µs）和 M1 full pipeline 的 official W13 路径**不能当作纯 B0 MCTLASS W8A8 FusedMoeGEMM**；需用 `KERNVANE_C550_FAST_DECODE_OPS=0`（或 `KERNVANE_C550_FAST_MOE_W8A8_W13=0`）重测。M1 Down（K=512，W2 fast path 要求 K==256）及 M≥8 W13/Down 不满足该 fast guard，属于 mctlassEx 路径。
   - 本审计将 M1 W13 official 标为 `INVALID_FOR_B0_ATTRIBUTION / NOT_COMPARABLE_AS_PURE_B0`；没有把它作为 B0 最终性能。
2. **E9A custom B1/B2/B3 使用旧编译 `.so`**：E9A Continued `src/c550_3103/build/build_grouped_087e3c847b7a.json`、`build_w13_c2643750b6fa.json` 显示来源是 E7 `kernels/`，构建命令为旧 `/opt/maca/mxgpu_llvm/bin/mxcc`（MACA3.9 路径/头文件）；E9A 在新环境 runtime 3.10.3.5 下运行这些 `.so`。Overnight 只用 3.10.3.5 重新编译并验证 4172/E7 correctness，**没有重测性能**。跨工具链/旧头文件编译的 B1/B2/B3 与 B0（新运行时官方库）性能对比仍需同工具链复核。
3. **E9A P0 只测了 B0 vs B1 W8A8 单算子**：B2 Fixed INT4 W4A8、B3 Mixed G32 W4A8 没有 E9A 单算子 W13/Down 独立数据（仅有 L3 full pipeline 和旧 E4/E5/E6/E7 数据）；L2 需要的 B0/B1/B2/B3 同表 W13/W2 尚未建立。
4. **跨运行/口径差异必须保留**：E9A M32/M128 custom sdot4 W13 在 `core` run 为 0.2219/0.7229ms，在 `core_mma` run 为 0.1289/0.2591ms（Down sdot4 两组一致 ~0.283/1.075ms）；M8 official W13 首轮 1.268ms outlier（其余 0.058–0.068ms）；这些是现有原始数据中的方差/计划状态问题，不能只取最快值或隐藏。
5. **旧 E4/E5/E6/E7 性能是旧环境/旧 harness**：MACA 3.9.0.31、torch 2.13.0+metax3.10.1.3、旧 vllm/source；E9A 是 MACA 3.10.3.5、torch 2.13.0+metax3.10.3.3、Kernvane 1c9191ce。数值只作机制/历史参考，不直接与 E9A B0 排名混比。
6. **完整 MoE pipeline 是 L3，不是 L2**：E9A Layer0 M1..128 B0=official MCTLASS+torch glue 与 E7 full pipeline 的 3.76x/2.07x/1.16x/0.64x 等不能作为 L2 单算子加速结论；此前“2.07x”只能作为 L3 观察，且 official comparator 不是 official complete fused wrapper。
7. **B3 G32 hardcode**：E7 `grouped_moe.cu` mixed kernel `constexpr int G = 32`；G16 仅历史 accuracy（E7 aggregate Mixed G16）或 E4/E5 synthetic accuracy，无 G16 grouped kernel latency；不得把 G16 accuracy 当性能数据。

## 4. 数据可信度/有效性状态汇总

| 数据/结论 | 状态 | 处理 |
|---|---|---|
| E9A M1 Down B0 vs B1 single-op | VALID（注意 output dtype / B1 old-built .so 边界） | 可作 B0/B1 单算子对照，但需标注 dtype 与工具链限制 |
| E9A M8/32/128 W13、M8/32/128 Down B0 vs B1 | VALID（M8 official W13 outlier 标注；B1 跨 run 方差标注） | 可作 L2 B0/B1 现有证据，不当作最终 clean baseline |
| E9A M1 W13 official（单算子/ pipeline） | **INVALID_FOR_B0_ATTRIBUTION / 需重测** | 不用于 B0 性能结论；需禁用 fast path 重测 |
| E9A B2/B3 single-op W13/Down | **NOT_MEASURED** | L2 必须补测（或明确无数据） |
| E9A Layer0 M1..128 B0/B1/B2/B3 full pipeline | VALID_L3_ONLY | 只作 L3/瓶颈趋势，不作 L2 加速结论；official 非完整 fused wrapper |
| E9A 7层 B0 vs B1 full pipeline | VALID_L3_ONLY（official torch glue；recollected data） | 只作 L3 参考，不用于 L2 单算子 |
| E4/E5/E6/E7 old-env 单算子/grouped/pipeline | VALID_IN_OLD_ENV / NOT_COMPARABLE_TO_E9A | 历史机制与优化证据；不直接排名 B0 vs B1/B2/B3 新环境 |
| E4 E_ALLOC=128 real-routing 32 行 | **INVALID** | 完全排除；不引用 latency/breakdown |
| 旧 E9A Down -1 padding 调用 | **INVALID/禁止重跑** | 仅保留 failure evidence；用官方 metadata 的新路径 |
| E4/E5/E6/E7 correctness（4172/E7 tests） | VALID（overnight 新 SDK 复核） | 可作为已有正确性证据，但非新环境性能 |
| Checkpoint alignment 对齐 | VALID（仅只读证据；无正式汇总报告） | 支持权重语义一致性审计，不改变性能 baseline |
| E9A Graph M8 单算子 | VALID_SINGLE_OP_GRAPH_ONLY | 不是 full pipeline Graph；Graph 结果只作 L2 补充，不作 full MoE |

## 5. 审计方法/限制

- 性能表只记录既有原始文件中的 median/P95/逐轮；CSV `L2_existing_benchmarks.csv` 对每条记录标注 `validity`、`comparability`、`metric_boundary`、`evidence_path`。
- 理论带宽/TOPS（`roofline_analysis.csv`）是理想最小流量估算，不是 HBM 实测；无硬件 profiler/计数器、无反汇编；所有指令/occupancy/瓶颈因果均需标为“来源级证据”或“假设”。
- 未进行任何新的 GPU/编译/权重加载；未修改既有目录；下一步计划见 `L2_experiment_plan.md`，等待审核后才可实施。
