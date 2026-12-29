# L2 Baseline Audit — B0 / B1 / B2 / B3

> 审计范围：仅 L2 independent W13 / W2 GEMM（单算子）与已有相邻层次证据；不对 GPU 做任何复跑。
> 所有性能来自既有 CSV/JSON；没有 profiler/反汇编，因此“底层 ISA 已确认”一律保持未确认。
> 证据目录前缀：`/data/experiments/`。详细逐条数据见 `L2_existing_benchmarks.csv`。

## 0. 结论摘要

- **B0** = official MCTLASS W8A8 FusedMoeGEMM 路径，源码入口为 `torch.ops.vllm.mctlassEx_fused_moe_gemm`；但 **M=1 W13** 会被 installed wrapper 的 `try_fast_w8a8_moe_gemm` 提前分流到 Kernvane C550 `fast_w8a8_moe_w13_v2`，故现有 `official` M1 W13 数据不是纯 B0；**B0 M1 W13 干净数据缺失（NOT MEASURED）**。M1 Down（K=512）和 M≥8 W13/Down 静态条件不满足 fast guard，属于 mctlassEx 路径。
- **B1** = 自研 E7 Native W8A8（grouped sdot4 / W13 sdot4，以及 MMA cfg0/cfg2 变体）；现有 B0 vs B1 单算子数据为 E9A Continued（M1/M8/M32/M128，256专家真实 Layer0 路由）；B1 输出 FP32、B0 输出 BF16；B1 使用的 `.so` 由旧 MACA3.9 工具链编译后在 3.10.3.5 runtime 上运行（新 SDK 仅 overnight 编译验证 correctness）。
- **B2** = 自研 Fixed INT4 G32 W4A8（E7 `grouped_mixed_sdot4_reuse_kernel<...,0>`）；**B3** = 自研 Mixed INT4/E2M1 G32 W4A8（同 kernel `FIXED_TAG=-1`）。**E9A 没有 B2/B3 的独立 W13/W2 single-op 数据（NOT MEASURED）**；只有 E9A L3 full routed pipeline、E4/E5/E6/E7 old-env 数据与 E7 7-layer accuracy。B2/B3 与 B0/B1 目前不能做正式 L2 单算子公平排名。
- **当前不存在干净的 B0/B1/B2/B3 四套同环境、同工具链、同输出dtype、同计时边界的 L2 W13/W2 完整矩阵。**

## B0 — Official MCTLASS W8A8 FusedMoeGEMM

1. **实际源代码文件及函数**
   - 入口：`/data/kernvane-env-e8e/lib/python3.12/site-packages/vllm_metax/model_executor/layers/quantization/_python_api_ops.py:557` `mctlassEx_fused_moe_gemm()`；对应源码 `/data/kernvane-e8e-src/vllm_metax/model_executor/layers/quantization/_python_api_ops.py`。
   - Python API：`/data/kernvane-env-e8e/lib/python3.12/site-packages/mctlassEx/FusedMoeGEMM.py:7` `class FusedMoeGEMM`，`:79` `__call__`，调用 `mctlassExInternalHandleWrapper.mctlass_fuse_moe_gemm_basic(...)`（二进制 `.so`，无可用内核源码）。
   - 先决 fast-path：`/data/kernvane-env-e8e/lib/python3.12/site-packages/vllm_metax/ops/c550_moe_kda_ops.py:547` `try_fast_w8a8_moe_gemm()`；W13 条件见 `:521-544`（`_W13_MAX_M_BY_KN[(2048,1024)] = 1`），W2 条件见 `:481-518`（K==256 才支持，本 L2 Down K=512 不命中）。
   - 动态库/头文件：`/data/opt/maca-3.10.3/lib/libmctlassEx.so`、`/data/opt/maca-3.10.3/include/mctlass/frontend_op/mctlass_moe_gemm.h`。真正的 C++ kernel 实现不可读。
2. **底层计算指令/API**
   - 已确认的是上层 API：`torch.ops.vllm.mctlassEx_fused_moe_gemm` → `FusedMoeGEMM` → `mctlass_fuse_moe_gemm_basic`；未命中 fast path 时走 mctlassEx 库。
   - **未确认**具体底层指令（无 device disasm / hardware profiler）；不得由二进制/名称推断内部 ISA。M1 W13 若命中 `try_fast_w8a8_moe_gemm`，则实际走 `launch_fast_w8a8_moe_w13_v2`（Kernvane C550 fast path），不是 mctlassEx。
3. **权重存储布局**
   - `b` int8 contiguous `[E,N,K]`：W13 `[256,1024,2048]`（Gate/Up 在 N 拼接，E9A `w13_codes = cat([gate_b,up_b], dim=1)`）；Down/W2 `[256,2048,512]`。
   - `b_scales` float32 contiguous：Gate/Up `[256,512]` 拼接/reshape 成 `[256,1024,1]`；Down `[256,2048,1]`。per-expert/per-output-channel scale（per-channel）。
   - 权重来源：E7/E5 离线 packed `layer0_full`（不是 public checkpoint 直接抽取；checkpoint 对齐另有 exact dequant 证据，但本性能测试未从 public checkpoint 重新提取）。
4. **Activation 布局及量化方式**
   - `a` int8：W13 `[M,K=2048]`（token rows；`a_scales` `[M,1]` float32，`sx.reshape(M,1)`）；Down `[R=M*8,K=512]`（assignment rows；`a_scales` `[R,1]`）。
   - E9A single-op `e9a_core.py` 使用 `mc.quant_native(X)`（per-token symmetric INT8，scale=amax/127；对 Down 使用 `mc.silu_mul_quant(c_gate,c_up)` 输出 `qd/sd`，每 assignment row 量化）。
   - 官方 full pipeline (`e9a_moe.py`) 使用 PyTorch 量化 `quant_torch`（scale=amax/127，round clamp int8）以及 PyTorch SiLU/quant/index_add。
5. **Scale 表示与应用方式**
   - per-token/row activation scale float32 + per-output-channel weight scale float32；通过 API 传入 `a_scales`、`b_scales`；`bias=None`、`topk_weights=ones(R)`、`mul_routed_weight=False`（在 `e9a_core.py`）。
   - `FusedMoeGEMM` 默认可配置 `scale_a_layout/scale_b_layout = k-major`、`is_blockwise=False`、`use_fp8=False`；E9A 实际传入的是上述 reshape 的 4D/2D float 张量，未使用 blockwise scale。
6. **M/N/K 及专家负载定义**
   - W13: `[K=2048, N=1024]`, `topk=8`, token 数 M，assignment R=M*8；Down/W2: `[K=512, N=2048]`, `topk=1`，但输入行数是 R（因此本 L2 的 W2 是 assignment-row GEMM，不是整 token M 行 GEMM）。
   - E=256 experts（`all 256-expert bank`）；Layer0 real heldout prefill 前 M tokens；真实 topk IDs：
     - M1: R=8, active 8；M8: R=64, active 36（Layer0 CSV 实际值 36，报告表格亦用 36；`expert_load_analysis.csv` 中 M8 active_experts=37，注意存在统计口径差，按 raw `e9a_core` active=36；需视为现有数据不一致点）
     - M32: R=256, active 69；M128: R=1024, active 107。
   - metadata：`moe_align_block_size(topk_ids int32, BM=16, 256, ignore_invalid_experts=True)`；`sids/eids/ntp` 经校验：M1 ntp=128 pad=[8]；M8 ntp=576 pad=[8]；M32 ntp=1120 pad=[256]；M128 ntp=2208 pad=[1024]（pad sentinel=R=num_valid_tokens）；processed blocks expert_ids∈[0,256)，tail -1 仅超出 ntp；`filter_expert=False`。
7. **硬件和软件环境**
   - 最新 E9A：MetaX C550 64GiB（`mx-smi` 1 GPU，Driver 3.100.1，MACA 3.10.3.5），torch 2.13.0+metax3.10.3.3，Python 3.12.11，mxcc 1.0.0 (a4e493749b)，vllm 0.33.0+empty.kernvane.g1c9191ce1e21，vllm_metax precompiled g1c9191ce1e21，mctlassex 0.1.1+metax3.10.3.3torch2.13；`/data/kernvane-env-e8e`；Kernvane commit `1c9191ce`；Kernvane fast-path cache 存在。
   - E4/E5/E6/E7 历史环境：MACA 3.9.0.31、torch 2.13.0+metax3.10.1.3、旧 `/data/kernvane-env`、E7 源码 `0f80501`；跟 E9A 不同。
8. **已有正确性验证**
   - E9A P0：official W13/Down vs E7 W8A8 (same int8 codes/scales/activation/metadata) rel L2 **0.1649~0.1674%**，cosine≈0.9999985–0.9999987，finite；W13 max_abs 0.0039/0.0078，Down max_abs 0.0031/0.0039；四档 M、全256专家bank；无 Xnack/Illegal。
   - 旧 E9A safe validation：W13/Down M1/M8 rel 0.1616~0.1668%，PASS；官方 metadata sentinel/tail 检查通过。
   - 注意：上述是与 B1 的数值一致性；不是与 BF16 真值的精度评估（B1/E7 7层 W8 vs BF16 gold 2.102% 见 E7）。
9. **已有性能数据**
   - E9A single-op（GPU event kernel-only，metadata/grouping/plan 预构建并排除；official bf16 output）：
     - M1 W13 39.40µs（**INVALID_FOR_B0_ATTRIBUTION**，疑似 C550 fast path）；M1 Down 54.11µs（纯 B0，custom/off=0.42x，即 custom更快2.39x）。
     - M8 W13 median 68.08µs（raw rounds [1.2679ms, 68.08µs, 58.04µs]；首轮异常outlier，p95 1.2679ms）；Down 55.40µs。
     - M32 W13 100.67µs；Down 59.11µs（core_mma / core 重复一致；至 100.8/59.1µs）。
     - M128 W13 163.12µs（core_mma；core 164.92µs）；Down 97.95µs（core_mma；core 98.33µs）。
   - Layer0 full pipeline official+torch glue 为 L3，不可当 B0 单算子。
10. **是否能够直接公平比较**
   - B0 vs B1 single-op：**有条件可比较**（同权重 codes/scales/同量化激活/同 metadata、同 GPU event kernel-only）；但：(a) output dtype B0 bf16 vs B1 fp32；(b) B1 `.so` 旧工具链编译；(c) M1 W13 B0 attribution 被 fast path 污染；(d) M8 W13 official 首轮 outlier；(e) B1 跨 run M32/M128 sdot4 方差大；(f) B0 无完整 fused MoE wrapper 对照。结论：仅可用于“现有 B0/B1 单算子观察”，不能称 clean final baseline。
   - B0 vs B2/B3：**NOT_COMPARABLE**（E9A 没有 B2/B3 single-op）。
   - B0 与旧 E4/E5/E6/E7：**NOT_COMPARABLE**（旧环境/旧 harness/不同权重/计时口径）。

## B1 — 自研 Native W8A8

1. **实际源代码文件及函数**
   - E7 原始源码（E9A 复制到 `issue89_e9a_continued/src/c550_3103/`；`.so` 指向 E7 build）：
     - `/data/experiments/issue89_c550_moe_engineering/kernels/grouped_moe.cu`
       - `grouped_w8a8_sdot4_reuse_kernel<MTILE>`（lines 93–166；BN=16，线程256；shared A；`sdot16_u4`；qmax per-channel scale after K reduction）
       - `grouped_mma_w8a8_kernel<BM,BN,KCHUNK,DOUBLE>`（lines 260–363；4×wave64；shared A/B；`mma_i8`；double buffer）
     - `/data/experiments/issue89_c550_moe_engineering/kernels/w13.cu`
       - `grouped_w13_w8a8_sdot4_kernel<MTILE,MODE>`（lines 33–115；Gate+Up dual accumulator，shared activation A；MODE 0 双输出，MODE 1 fused SiLU×Up）
       - `grouped_w13_split_sdot4_kernel`（lines 118–185；F2）
       - `grouped_w13_w8a8_mma_kernel<BM,BN,KCHUNK,DOUBLE,MODE>`（lines 188–307；dual accumulator，cfg 0:16x64x128, cfg1:16x64x256, cfg2:32x32x128, cfg3:32x32x256）
     - `/data/experiments/issue89_c550_moe_engineering/kernels/moe_ops.cu`（`quant_act_i8_kernel`, `silu_mul_quant_kernel`, `weighted_reduce_masked_kernel`）
     - `/data/experiments/issue89_c550_moe_engineering/kernels/grouping.cu`（GPU histogram/prefix/compact/tiles/plan；E7 `e7_common.py` `GroupingWorkspace`）
     - Python：`issue89_c550_moe_engineering/python/e7_common.py`（`w13_sdot4`, `w13_mma`, `GroupingWorkspace`, `weighted_reduce_masked`）、`e7_pipeline.py`（`run_w8a8_e7`；W13/Up/Down dispatch）。
   - E9A 实际调用：`issue89_e9a_continued/scripts/e9a_core.py`
     - W13：`ec.w13_sdot4(..., mtile = 1 if M<=1 else 2 if M<=8 else 4, a_div=8)`；MMA 变体 `ec.w13_mma(..., mma_cfg=0, a_div=8)`（cfg0 为 BM16；E9A core_mma 只测 cfg0；ablation 另测 cfg2）。
     - Down：`mc.grouped_w8_sdot4_reuse(qd, sd, ..., eids_d, sids_d, nt_d, mtile=1, a_div=1, N=2048,K=512)`；MMA `mc.grouped_mma_w8a8(..., cfg0, a_div=1)`；E9A `e9a_moe.py` full pipeline 用 `ep.run_w8a8_e7(..., w13=True, reduce='native', group_mode='fast')`。
2. **底层计算指令/API**
   - 源码级：sdot4 路径 `sdot4_i32()` 调用 `MC_KERN_FUNC(sdot4)(char4,char4,int,false)`，`sdot16_u4()` 4次拼接；MMA 路径 `mma_i8()` 在 `#if defined(__MACA_ARCH__)` 调用 `__builtin_mxc_mma_16x16x16i8(a,b,acc)` 返回 `i32x4`。
   - 已确认这些是**源码调用/编译通过**且 4172/4172 + E7 tests PASS；**未确认**最终 ISA 助记符/真实指令发射（无 disasm/profiler）。不可宣称“已验证 sdot4/MMA 硬件指令路径”。
   - E7/E9A build：`issue89_e9a_continued/src/c550_3103/build/build_grouped_087e3c847b7a.json` 等显示旧 `/opt/maca/mxgpu_llvm/bin/mxcc` 命令（旧 MACA3.9 路径/头文件）；E9A 在新 runtime 3.10.3.5 下加载这些 `.so`。Overnight 用 3.10.3.5 mxcc 重新编译 14 so 并验证 correctness（不是性能复测）。
3. **权重存储布局**
   - `codes` int8 contiguous `[E,N,K]`：Gate/Up 各 `[256,512,2048]`，Down `[256,2048,512]`；`scale` float32 `[E,N]` contiguous；W13 两套独立 Gate/Up codes+scale（不是官方 W13 concat 的单 tensor），E9A 把 `.pt` 同一份 codes/scale 同时给 official（concat）和 E7。
   - E9A `weight_layout_audit.md`：实测 `layer0_full` 256 experts 全存在；shape/dtype/hash 在 `environment.json`；W8A8 codes/scales 无 lossy conversion；weights 来源为 E5/E7 离线打包，不是 public checkpoint 直接抽取。
4. **Activation 布局及量化方式**
   - `quant_native(X)`：per-token symmetric INT8，`scale = max|x|/127`（`inv127 = 1.0f/127.0f`；round-to-even via `rintf`；clamp [-127,127]；zero-safe）；`qx` int8 `[M,K=2048]`，`sx` float32 `[M]`；W13 用 token row `qx` 复用（assignment→token via `a_div=8`），不物化 `[R,K]` 激活。
   - Down 输入：`mc.silu_mul_quant(G,U)` 融合 native SiLU×Up + row amax + INT8 quant，输出 `qd` int8 `[R,512]`、`sd` float32 `[R]`；assignment rows（`a_div=1`）。
   - Full pipeline `e7_pipeline.run_w8a8_e7` 用 `mc.quant_native(X)` + `silu_mul_quant` + GPU grouping。
5. **Scale 表示与应用方式**
   - per-output-channel weight scale float32：`ws = bscale[e*N+n]`；W13 Gate/Up 各自 `sg/su`；在整数点积累加完成后 epilogue 乘 `static_cast<float>(acc) * ws * sx[arow]`（sdot 每个 `K/32` chunk 乘 `ws*sx` 后 FP32 acc；MMA 在整 K 后乘 `ws*sx`）。activation scale per token/row 在 epilogue 应用；无 block scale（W8A8 per-channel）。
   - `bscale` 不是 E4M3；无 bias；输出 FP32（single-op）；TopK routing weight 在 `weighted_reduce_masked` 或 `fuse_reduce` atomic 中加入（single-op 不乘 routing weight）。
6. **M/N/K 及专家负载定义**
   - W13: K=2048,N=1024 (Gate+Up 512+512), topk=8, input A logically `[M,2048]` token rows with `a_div=8`；R=M*8 assignment rows；256 experts。
   - Down/W2: K=512,N=2048, topk=1，但 A 是 `[R,512]` assignment rows（`a_div=1`）；R=M*8；256 experts。
   - 真实 Layer0 heldout prefill 前 M tokens（M1/8/32/128）；active experts 同 E9A 表；metadata 由 E7 GPU grouping `GroupingWorkspace.run(tids, mtile, bm=16, ...)` 产生（不直接使用官方 `moe_align_block_size`；E9A metadata/qd 与官方对应同一 tids）。
7. **硬件和软件环境**
   - E9A 运行环境同 B0（MACA3.10.3.5/torch2.13.0+metax3.10.3.3/vllm1c9191ce）；但 B1 `.so` 由旧 `/opt/maca` 3.9 工具链编译（见上），运行时加载。
   - E7 原实验环境：MACA3.9.0.31/torch2.13.0+metax3.10.1.3/旧 vllm `0f80501`；E7/E6 性能与 E9A 跨环境。
   - C550 64GiB；无硬件 profiler；E9A 无 Xnack/Illegal。
8. **已有正确性验证**
   - E9A P0：vs official B0 W13/Down M1/8/32/128 rel L2 0.165~0.167%，cosine≈0.9999985–0.9999987，finite；单算子 output fp32；`numerical_error.csv` 给出逐项 max_abs。
   - E9A full pipeline vs official+torch glue rel L2 0.445~0.664%（Layer0 M1/8/32/128）；7层 custom vs official torch glue rel L2 0.333~1.152%（旧/重采数据中实际为 RECOLLECTED 数据，`e9a_seven_layer.csv`）。
   - Overnight：E7/coopt 源独立重编译 on MACA3.10.3.5 → `correctness_full` **4172/4172 PASS**，E7 grouping/w13/pipeline/stage_verify 全 PASS；`test_adapter`（E7）全 PASS；E7 7层 W8A8 vs BF16 gold weighted routed rel L2 **2.102%**（layer 1.890–3.722%，worst L7；`issue89_c550_moe_engineering/results/accuracy/aggregate_accuracy_summary.csv`）。
   - E4/E5/E6/E7 旧 correctness 120/120、4172/4172 等；注意旧 E_ALLOC=128 real-routing 32 行 INVALID，不可引用。
9. **已有性能数据**
   - E9A single-op（B1 sdot4 / MMA cfg0），单位 ms（GPU event kernel-only；raw 见 `e9a_smoke_core_raw.csv`, `e9a_core_raw.csv`, `e9a_core_mma_raw.csv`）：
     - M1：W13 sdot4 **0.02720**；Down sdot4 **0.02265**（vs B0：W13 attribution invalid；Down B1 2.39x faster）。
     - M8：W13 sdot4 0.07991；Down sdot4 0.08288（vs B0 W13 0.06808 median 但首轮 outlier；B0 Down 0.05540）。
     - M32：W13 sdot4 **0.12890**（core_mma） / 0.22194（core run，跨 run 方差）；MMA cfg0 0.32059；Down sdot4 **0.28302**；MMA cfg0 0.17902。
     - M128：W13 sdot4 **0.25910**（core_mma） / 0.72289（core run）；MMA cfg0 0.57743；Down sdot4 **1.07538**；MMA cfg0 0.32241。
     - `optimization_ablation.csv` 最佳 custom：M1 W13 sdot4 mt1 0.02790 / Down sdot4 mt1 0.02335；M8 W13 sdot4 mt2 0.07972 / Down sdot4 mt4 0.08727；M32 W13 sdot4 mt4 0.22382 / Down MMA cfg0 BM16 0.17966；M128 W13 MMA cfg2 BM32 0.41613 / Down MMA cfg2 BM32 0.32133。
   - E9A full pipeline（L3，不可作 L2）：B1 W8A8 M1/8/32/128 = 0.1667/0.3013/0.5810/1.0635ms；7层 W8 custom 见 `e9a_seven_layer.csv`。
   - 旧 E7 W13 fusion（F0/F3/F5）与 E7 pipeline 结果见 `L2_optimization_history.md`；旧环境，不可直接与 E9A B0 混比。
10. **是否能够直接公平比较**
   - B1 vs B0 single-op：**有条件（非完全公平）**：同 W8A8 codes/scales/同量化激活/同 metadata 语义（E9A official 官方 metadata；B1 E7 grouping plan 对应同 tids）；同 GPU event kernel-only 边界；但输出 dtype（B1 fp32 vs B0 bf16）、B1 旧工具链编译 `.so`、M8 outlier、B1 M32/M128 跨 run 方差、M1 W13 B0 fast-path 污染均限制公平性；不能把 E9A single-op 结果直接称为“最终 L2 加速结论”。
   - B1 vs B2/B3：E9A L3 full pipeline 同运行内可比（B1/B2/B3 都 E7 pipeline）但属于 L3；single-op B1 vs B2/B3 **NOT MEASURED**。
   - B1 vs 旧 E4/E5/E6/E7：**NOT COMPARABLE**（env/harness/weights/边界）。
   - **L2 单算子结论待补**：B1 的 M1 Down 领先是 clean(ish) 证据；M32/128 明显落后于 B0；B2/B3 尚未在 E9A 单算子中出现。

## B2 — 自研 Fixed INT4 G32 W4A8

1. **实际源代码文件及函数**
   - `/data/experiments/issue89_c550_moe_engineering/kernels/grouped_moe.cu` `grouped_mixed_sdot4_reuse_kernel<MTILE, FIXED_TAG>`（lines 168–257）；Fixed 由 `FIXED_TAG=0` 实例化（模板条件 `if constexpr (FIXED_TAG == 0)`，使用 `decode_chunk32_int4` + `e4m3_decode`）。
   - Python 调用：`issue89_c550_moe_engineering/python/moe_common.py:110` `grouped_mixed_sdot4_reuse(... fixed_tag=0)`；`e7_pipeline.py:65` `launch_quant(... fmt='fixed_int4_g32')` / `run_quant_e7`；E9A `results/e9a_layer0_perf.csv` 的 `custom_E7_fixed_int4_g32_full_pipeline`。
   - 同源 `.so`：E7 `build/libexp6_grouped_087e3c847b7a.so`，E9A copy 运行；旧工具链编译。
2. **底层计算指令/API**
   - 源码级 `sdot4_i32` / `sdot16_u4`（`MC_KERN_FUNC(sdot4)`）；无 MMA fixed-int4 grouped kernel（`moe_pipeline` `use_mma = gemm_mode == 'mma' and fmt == 'mixed_g32'`；E7 `run_quant_e7` 固定走 `grouped_mixed_sdot4_reuse`）。
   - 未确认底层硬件指令（无 disasm/profiler）。
3. **权重存储布局**
   - `data` uint8 packed `[E,N,K/2]`（每字节2个4bit编码；G32=16字节/块）；`scales` uint8 `[E,N,K/32]`（每块1字节 E4M3 scale；bit7为tag，Fixed=0）；`amax` float32 `[E]`（每个 expert/projection 的 matrix amax）；`G=32` hardcoded（`constexpr int G=32`）。
   - 编码约定见 `issue89_c550_cooptimization/src/common/mixed_encoding.cuh`：data byte low nibble=even weight code、high nibble=odd；scale byte bit7 format tag，bits6:0 E4M3 code；Fixed INT4 qmax=7，scale `gi = amax/(448*7)`；有效 block scale `gi * e4m3_decode(sb & 0x7F)`；权重 code 符号扩展 INT4（`decode_chunk32_int4` / `unpack_int4x8_swar`）。
   - E9A weight audit：`layer0_full` 的 fixed 文件实际磁盘 bytes（三投影合计）`427,836,117` bytes（`.pt` 含容器开销；`mixed_storage_inspect.json`），属于离线打包。
4. **Activation 布局及量化方式**
   - 同 B1 的 `quant_native(X)` per-token INT8（W13 input `[M,2048]`，assignment token reuse `a_div=8`；Down `silu_mul_quant` 输出 assignment rows `[R,512]` INT8 + per-row scale）；`sx` float32 per token/row。
   - `run_quant_e7` 在 Layer0 full pipeline 中先 quant_native，W13 输出（FP32）→ silu_mul_quant → qd/sd；E9A single-op 无 B2 数据。
5. **Scale 表示与应用方式**
   - matrix amax → `gi=amax/(448*7)`；per-G32-block E4M3 7-bit scale；每32权重 chunk 做一次 `sdot16_u4×2` 得到 int32 dot；`acc[r] += float(d) * eff * sx[arow]`，其中 `eff=gi*e4m3_decode(sb)`（FP32）；输出 FP32。
   - 无独立 scale MMA/硬件 scale 指令；scale decode + FP32 multiply 在 kernel 内每 G32 chunk 执行；metadata 17B/block（G32 Fixed 逻辑约4.25bpw；实际 `.pt` container 约53.13 bytes/element by file bytes，非严格bpw）。
6. **M/N/K 及专家负载定义**
   - 与 B1 相同：W13 K=2048,N=1024,topk=8；Down K=512,N=2048,topk=1（A=assignment rows）；层0 real heldout prefill，256 experts；E9A full pipeline M1/8/32/128，active experts 8/36/69/107；E7 7层 M1/8/32 等。
   - 旧 E4/E5/E6 的 fixed 数据 load definitions 不同（E4 8-expert real-weight microbench；E5 sample 11 stage-sum；E6 prefill_multi），不可与 E9A topk8 混。
7. **硬件和软件环境**
   - E7/E4/E5/E6 旧环境 MACA3.9.0.31 / torch2.13.0+metax3.10.1.3 / old vllm；E9A 在 MACA3.10.3.5/torch2.13.0+metax3.10.3.3 runtime 下运行旧 `.so`；无 profiler；底层 ISA 未验证。
8. **已有正确性验证**
   - E4/E5/E6/E7：coopt/E7 correctness 4172/4172（含 Fixed INT4 G16/G32、MTILE/BM/BN、非法/空/边界专家等）；E7 accuracy 7层 vs BF16 gold：Fixed INT4 G32 weighted routed rel L2 **8.884%**（macro 10.308%，worst L25 12.88%）；E7 7层 Mixed G32 5.946% 优于 Fixed。
   - E9A full pipeline：E9A 没有相对 BF16 新精度复验；仅相对 official W8 pipeline `rel_l2_vs_official_percent` 7.64–8.53%（M1..128；不是 BF16 真值），finite；E9A `mixed_precision_report.md` 明确“historical E7 accuracy not rerun in E9A”。
   - E9A mixed/Fixed single-op vs official？**NO DATA**；不得把 L3 rel 7.6~8.5% 当 single-op correctness。
9. **已有性能数据**
   - E9A single-op W13/Down：**NOT MEASURED**。
   - E9A Layer0 full pipeline（L3 only；ms）：M1 0.1905；M8 0.3571；M32 0.8250；M128 2.1545（flat raw: 0.19046/0.35715/0.82504/2.15455）；全部慢于 B1 W8 0.1667/0.3013/0.5810/1.0635（约 1.14x/1.19x/1.42x/2.03x slower）。
   - 旧环境参考：E4 table4 Gate/Down M1/8/128 Fixed 0.01559/0.01728/0.06331（gate）、0.01709/0.01713/0.07299（down）；E5 Stage6 stage-sum M1/M8/M128 total 0.4099/0.5458/2.0320ms；E6 P6 given_topk prefill_multi M1/M8/M32/M128 0.1421/0.2700/0.7545/2.1247ms；均旧环境且与 E9A 不可直接比。
10. **是否能够直接公平比较**
    - 与 B0/B1 L2 single-op：**NOT COMPARABLE / MISSING**（无 E9A single-op、旧环境/harness差异、Fixed 无独立官方对照，W4A8 vs W8A8 数值精度与 BF16 真值也需重新对齐）。
    - 与 B1 在 E9A L3 full pipeline：同运行/同 Layer0 数据下可比较相对速度，但属于 L3，不可作为 L2 结论；且 B2 比 B1 慢。
    - B2 vs B3：E9A L3 同运行可比；E7 同 pipeline 也可比；但当前都非 L2 独立 W13/W2。

## B3 — 自研 Mixed INT4/E2M1 G32 W4A8

1. **实际源代码文件及函数**
   - `/data/experiments/issue89_c550_moe_engineering/kernels/grouped_moe.cu` `grouped_mixed_sdot4_reuse_kernel<MTILE, FIXED_TAG>`（lines 168–257）；Mixed 由 `FIXED_TAG=-1` 实例化（run-time tag `sb>>7`，`decode_chunk32_swar` 双解码/mux，`block_scale_mixed`）。
   - `grouped_mma_mixed_kernel<BM,BN,KCHUNK,DOUBLE>`（lines 366–500）存在但 E7 `run_quant_e7` 不使用（`use_mma = gemm_mode == 'mma' and fmt == 'mixed_g32'` 仅 E6/E5-style `run_quant_moe_new` 路径；E9A `run_quant_e7` 固定 sdot4）；E9A混合单算子未测。
   - Python：`moe_common.py:110` `grouped_mixed_sdot4_reuse(... fixed_tag=-1)`；`e7_pipeline.py:65` `launch_quant` / `run_quant_e7(fmt='mixed_g32')`；`mixed_encoding.cuh`；`e4_table5` C3/C5 可选码本（不是 B3 默认）。
2. **底层计算指令/API**
   - 源码级 `sdot4_i32` / `sdot16_u4`（`MC_KERN_FUNC(sdot4)`）；Mixed 解码 SWAR（`unpack_int4x8_swar`、`fp4_swar8`、`decode_word_swar`）；G32 hardcoded。
   - MMA mixed kernel源码用 `__builtin_mxc_mma_16x16x16i8`，但非 E9A 默认 B3 路径；无 disasm/profiler，不确认硬件指令发射。
3. **权重存储布局**
   - `data` uint8 packed `[E,N,K/2]`（G32块16B）；`scales` uint8 `[E,N,K/32]`（每块1B，bit7=format tag 0=INT4/1=E2M1，bits6:0=E4M3FN scale code）；`amax` float32 `[E]`；`G=32` hardcoded。
   - `gi=amax/(448*7)`（INT4 qmax=7）；`gf=amax/(448*6)`（E2M1 qmax=6）；`block_scale_mixed`：tag0→`gi*e4`；tag1→`gf*e4*0.5`（因为统一INT8码本把 E2M1 magnitude×2，E2M1 [0,0.5,1,1.5,2,3,4,6]→[0,1,2,3,4,6,8,12] 再×0.5）；无普通独立tag byte；G32=17B/block，理论 bpw约4.25+matrix amax；G16仅历史精度/旧编码（9B/block），**E7/E9A grouped kernel不支持G16**。
   - E9A storage：mixed G32 `.pt` 三投影合计 `427,835,982` bytes；Mixed G16 `.pt` 453,001,806 bytes（历史打包文件存在但无 E9A/E7 G16 kernel latency）；W8A8 808,457,935 bytes（均为文件字节含容器开销）。
4. **Activation 布局及量化方式**
   - 同 B2/B1：`quant_native` per-token INT8 `[M,2048]` for W13；Down `silu_mul_quant` INT8 `[R,512]` + per-row float scale；assignment rows via `a_div=8/1`；输出 FP32。
5. **Scale 表示与应用方式**
   - 每 G32块 scale E4M3（7bit）+ per-block tag；每32 chunk sdot 后乘 `eff*sx[arow]` 加 FP32；MMA mixed（若使用）每32 group 做两拍 `mma_i8` 得 `i32x4 accg`，乘 `eff` 后加到 FP32 `outacc`；无 scale MMA 硬件指令；scale/format 解码开销见 `L2_optimization_history.md`。
6. **M/N/K 及专家负载定义**
   - 同 B1/B2：W13 K=2048,N=1024,topk=8；Down K=512,N=2048,topk=1 (A rows R)；E=256；Layer0 real heldout prefill M1/8/32/128；E9A Layer0 full pipeline active 8/36/69/107；E7 seven-layer 0/7/14/23/25/31/39；E7 7层 accuracy 是 7个采集层的独立回放，不是整模型。
   - G32 only in kernel；G16 只在历史 accuracy/打包（Mixed G16 5.438% 7层）和 E4/E5 旧 synthetic/存储；不能把 E5 C3（不同码本）当 B3。
7. **硬件和软件环境**
   - E7/E4/E5/E6 旧环境 MACA3.9.0.31/torch2.13.0+metax3.10.1.3/vllm0f80501；E9A MACA3.10.3.5/torch2.13.0+metax3.10.3.3/vllm1c9191ce，但 `.so` 旧工具链编译；无 profiler；无新 BF16 gold rerun。
8. **已有正确性验证**
   - E9A full pipeline Layer0 vs official W8 pipeline rel L2 **7.64~7.89%**，cosine 0.9971~0.9973，finite（不是 BF16 accuracy）；Fixed 8.13~8.53%。
   - E7 7层 accuracy vs BF16 gold（weighted routed rel L2）：**Mixed G32 5.946%**，Mixed G16 **5.438%**，Fixed INT4 G32 **8.884%**，W8A8 **2.102%**；worst layer Mixed G32 L25 12.04%，worst expert 15–21% (`issue89_c550_moe_engineering/results/accuracy/aggregate_accuracy_summary.csv`)。
   - E4/E5/E6：混合权重 pack/unpack、LUT、4172/4172、W4A8 integer/LUT 验证；E4/E5/E6/E7 旧数据版本/recollected 注意（E7 用 recollected；E5/E6 也标 RECOLLECTED 或旧原激活差异，不用于 BF16 新最终值）。
   - E9A `mixed_precision_report.md` 明确：Mixed G16 latency 未测；activation-aware/sensitive-expert/hybrid未实现/未测；不虚构 Pareto。
9. **已有性能数据**
   - E9A single-op W13/Down：**NOT MEASURED**。
   - E9A Layer0 full pipeline（L3 only；ms）：M1 0.2126；M8 0.4593；M32 1.0714；M128 2.8931（raw 0.21263/0.45926/1.07141/2.89306）；比 B1 W8A8 0.1667/0.3013/0.5810/1.0635 慢约 1.28x/1.52x/1.84x/2.72x；比 B2 Fixed 同形状也更慢（1.12x/1.29x/1.30x/1.34x）。
   - 旧环境：E4 table4 Gate/Down M1/8/128 `opt_mixed_g32_predec_bf16`: Gate 0.01517/0.01883/0.07329，Down 0.01673/0.01714/0.08156（旧 8专家 harness）；E5 Stage6 M1/M8/M128 Mixed total 0.4335/0.6344/2.4622ms（stage sum）；E6 P6 given_topk prefill_multi M1/8/32/128 mixed 0.1430/0.4011/1.2940/2.1045ms；均 NOT_COMPARABLE to E9A L2/L3 official。
   - G16 latency：**NOT MEASURED**；E5/E6/E7 只有 Mixed G16 accuracy/少量 E4 old synthetic decode，不是当前 grouped kernel。
10. **是否能够直接公平比较**
    - 与 B0/B1 L2 single-op：**NOT COMPARABLE / MISSING**（E9A 无 B3 single-op；旧环境/harness差异；官方只有 W8A8 没有 W4A8/W4A16 直接 counterpart；Mixed 输出 FP32 vs B0 BF16；精度需 BF16 gold 新测）。
    - 与 B1/B2 在 E9A L3 full pipeline：同运行同数据可比，但属 L3；Mixed 不是速度方案；不能用于 L2“W4A8 超过 W8A8”的结论。
    - B3 vs B2：同 E9A L3/E7 pipeline 可比；当前 B3 比 B2 更慢（M128 2.893 vs 2.155）但精度优于 B2；B3 G16 无 kernel latency。
    - B3 vs 旧 E4/E5/E6：不可直接比；仅作机制/历史参考。

## 对比公平性矩阵（L2 重点）

| 对比 | 同环境/同SDK | 同权重/激活/量化 | 同output dtype | 同计时边界 | 同工具链/源码 | 结论 |
|---|---|---|---|---|---|---|
| B0 vs B1 single-op M1 Down, M8/32/128 W13/Down | 运行环境同；B1 `.so` 旧编译 | 是（E9A P0 同 codes/scales/act） | **否**（B0 bf16 vs B1 fp32） | 是（GPU event kernel-only，metadata/plan排除） | 否（旧/新编译） | 有条件，非最终 clean |
| B0 vs B1 M1 W13 | 是 | 是 | 否 | 是 | 否 | **B0 attribution INVALID**（fast path），需重测 |
| B0/B1 vs B2/B3 independent W13/W2 | 是（E9A runtime） | 无 E9A B2/B3 single-op | N/A | N/A | N/A | **NOT MEASURED / NOT COMPARABLE** |
| B0 vs B1 vs B2 vs B3 L3 full pipeline | 是（E9A 同 run） | 是（同 weights/act per format） | official bf16 vs custom fp32；B1/B2/B3 internal fp32 | **否**（official torch glue vs custom fused pipeline；official 非完整 fused wrapper） | B1/B2/B3 旧编译 | **仅 L3，不作 L2 结论** |
| E4/E5/E6/E7 任何数据 | 否（旧 env） | 否/不同 harness | 部分不同 | 边界不一 | 旧工具链 | **历史参考，NOT COMPARABLE to E9A** |
| B2 vs B3 E9A L3 | 是 | 是（同 E7 pipeline） | 同样 fp32 | 是（同 boundary） | 同 | L3 内可比较；不能外推 L2 |

## 待审事项/尚未确认

- B0 M1 W13 需在禁用 fast path 条件下重测；B1/B2/B3 是否需用 MACA3.10.3.5 重新编译 `.so` 后再做性能基线（本审计不执行）。
- B2/B3 独立 W13/W2 single-op 需新增测量；G16 latency 无数据；M256/512/1024 无数据。
- `expert_load_analysis.csv` M8 active_experts=37 vs `e9a_smoke_core_raw.csv` active_experts=36（Layer0 M8）；报告/raw 存在一处口径差，后续重测需从同一 routing stats 统一生成 active/load/padding。
- 官方 output bf16 与自定义 fp32 的公平输出 dtype 对照需在下一阶段固定（建议双方都输出 bf16 或同时报告；注意 MCTLASS 接口只写 bf16 C，不能静默改变）。
- 无硬件 profiler/反汇编；本文所有 ISA/occupancy 结论仅是源码/资源报告层证据，不是已验证硬件事实。
