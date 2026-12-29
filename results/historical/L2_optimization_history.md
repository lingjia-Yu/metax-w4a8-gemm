# L2 Optimization History — 已有优化方法盘点

> 范围：以现有的 L2 GEMM / W13 / W2 相关及 decode/encoding 优化为主；E4/E5/E6/E7 为旧环境（MACA3.9.0.31 / torch 2.13.0+metax3.10.1.3），E9A 为新 runtime（MACA3.10.3.5 / torch 2.13.0+metax3.10.3.3）但 B1/B2/B3 `.so` 仍为旧工具链编译。性能数字不得跨环境直接排名。
> 所有“源码级指令”均未通过 device disasm/profiler 独立确认；详见 `L2_baseline_audit.md`。

## 总览表

| # | 优化方法 | 状态 | 主要结果/失败原因 | 适用 Shape | 源码位置 | 原始证据 |
|---:|---|---|---|---|---|---|
| 1 | Packed Weight Loading | 已尝试（E4/E5/E6/E7） | Fixed INT4 decode 接近 copy 带宽；Mixed full decode 因选择/scale 降到 878.8 GB/s；未超 W8 | Decode 256MiB；W13/W2 packed | `issue89_c550_cooptimization/src/decode/decode_opt.cu`; `issue89_c550_moe_engineering/kernels/grouped_moe.cu` | E4 `results/final/table1_decoder.csv`；E5/E6/E7 summary |
| 2 | Vectorized Load | 部分尝试/未单独消融 | `uint4` 向量加载已在 W13/grouped/MMA 中使用；无独立 speedup 对照；E4 L5 未测 | W13/W2/grouped | `grouped_moe.cu` load_chunk/load loops；`w13.cu` | E4 `results/final/table2_layout.csv` 的 L5 行空白；源码 |
| 3 | Coalesced Access | 已尝试（布局级） | L1 Separate 256MiB G32 1072.9 vs L0 1003.3 GB/s；L4 padded 物理 5/6bpw 无净收益 | Decode/布局 | `issue89_c550_cooptimization/src/decode/layout_opt.cu`; `python/layouts.py` | E4 `table2_layout.csv`；E4 summary |
| 4 | SWAR Decode | 已尝试（成功机制） | V2 branchless SWAR 1117.6 GB/s vs LDS LUT 1092.9；但仍慢于 Fixed INT4 1181.3/拷贝1468.9 | Decode/Mixed G32 | `decode_opt.cu`；`mixed_encoding.cuh`；`grouped_moe.cu` `decode_chunk32_swar` | E4 `table1_decoder.csv`；E5 summary |
| 5 | LUT Decode | 已尝试（部分负结果） | V0 LDS LUT 1092.9 GB/s 可用；V5 register LUT 仅33.1；旧 constant LUT129；未进入最终 grouped mixed | Decode | `issue89_c550_cooptimization/src/decode/decode_kernels.cu`；`decode_opt.cu` | E4 `table1_decoder.csv`；E4 `failed_attempts.md` #2/#4 |
| 6 | Branchless Decode | 已尝试 | V2 branchless SWAR 1117.6 vs branch V3 997.7 GB/s；E7 Mixed用 mask/tag branchless | Decode/Mixed G32 | `decode_opt.cu`；`grouped_moe.cu` `decode_word_swar` | E4 `table1_decoder.csv`；`mixed_encoding.cuh` |
| 7 | Fused Decode + Dot | 已尝试（E4→E7） | E4 opt mixed predec vs old mixed：Gate M8 0.02098→0.01883ms（~1.11x），M128 0.07736→0.07329（~1.06x）；仍慢于 W8（0.01614/0.05944） | W13/W2 小中 M | `issue89_c550_cooptimization/src/dot/{fused_dot_kernels.cu,fused_predec.cu,fused_opt.cu}`；`scale_opt.cu`；`grouped_moe.cu` | E4 `table4_optimized_retest.csv`；E5/E6/E7 summary |
| 8 | Weight Prepacking | 已尝试（离线） | E5/E6/E7 离线 `layer0_full`/7层 packed；packed G32 .pt ~427.8MB/3投影；避免热路径 pack；但旧 packed 工具链/旧 bank 限制 | Layer0全256/7层 | `issue89_c550_scale_mma/python/real_pack.py`；`build_real_weights.py`；E7 `results/weights/` | E5/E6/E7 `build_manifest`；E9A `results/mixed_storage_inspect.json` |
| 9 | INT8 MMA | 已尝试（成功+条件负） | E4 proto W13 M128 W8 0.1256 vs sdot4 0.059ms；E5 MMA v2 W13 M128 0.0278、W2 M128 0.0156；E9A MMA cfg0 W13 M32/M128 0.3206/0.5774 vs sdot4 0.1289/0.2591（cfg0慢）；cfg2 ablation best M128 W13 0.4161/Down0.3213但仍慢 official | 大 M W13/W2；cfg/形状相关 | `issue89_c550_cooptimization/src/dot/mma_proto.cu`；`issue89_c550_scale_mma/kernels/mma_v2.cu`；`grouped_moe.cu`；`w13.cu` | E4 `table7_mma_proto.csv`；E5 `results/mma/mma_v2_*`；E9A `e9a_core_mma_raw.csv`/`optimization_ablation.csv` |
| 10 | Scale MMA | **未尝试/未找到原生API** | 未发现硬件 scale-MMA 指令/API；所有 scale 仍为 FP32 乘加（sdot/MMA epilogue）；E5 仅做 scale decode/predecode 消融（固定 scale上界~2.7% sdot4） | N/A | `grouped_moe.cu` `block_scale_mixed`/每G32 FP32 acc；`mma_v2.cu`；`mixed_encoding.cuh` | E4 `table1_decoder.csv`；E5 `summary.md` Stage1；无 scale-MMA 证据 |
| 11 | Group-wise Scale Fusion | 已尝试（kernel内融合，非硬件scale MMA） | Mixed每G32组 `eff=block_scale_mixed` 乘加 FP32；E4 D12/D13 增加 scale/跨组累加成本；E5 scale decode不是sdot4主瓶颈 | Mixed G32 | `grouped_moe.cu` mixed kernel lines 168–257/366–500；`mixed_encoding.cuh` | E4 `table1_decoder.csv` D11–D13；E5 `scale_ablation_real.csv`/summary |
| 12 | Shared Memory | 已尝试（成功+部分负） | W13共享A dual accumulator F3/F5比F0 1.3–1.6x；E5/E6/E7 shared A/B；E5 S6 LDS scale staging负优化 | W13/grouped | `w13.cu`；`grouped_moe.cu`；`grouping.cu` | E7 `w13_benchmark.csv`；E5 `summary.md`；E4 `table1_decoder.csv` |
| 13 | Double Buffer | 已尝试（成功+cfg0负） | E5 MMA v2 `DOUBLE` KCHUNK128/256：W13 M128 W8 0.0278ms（BM64 BN32 K256 double）；E7 MMA cfg0 双 buffer资源压力回退 | W13/W2 MMA | `issue89_c550_scale_mma/kernels/mma_v2.cu`；`grouped_moe.cu`；`w13.cu` | E5 `mma_v2_benchmark.csv`/summary；E7 `failed_attempts.md` #4 |
| 14 | Register Reuse | 已尝试（主要负） | V5 register LUT 33.1 GB/s；all-M persistent `fused_opt` W13 M128 Mixed 0.269 vs old0.135ms（~2x慢）；W13 dual accumulator有局部寄存器复用 | W13/Decode | `fused_opt.cu`；`decode_opt.cu`；`w13.cu` | E4 `failed_attempts.md` #2/#5；E5 `summary.md` Stage1 S5 |
| 15 | Tile Size Tuning | 已尝试（成功但局部） | E5 small-M/MMA cfg；E9A ablation 48行；M1 W13 sdot4 mt1 0.02790 vs worst0.06182；M128 W13 MMA cfg2 0.41613 vs worst1.023；但最优随shap变化/跨run方差 | M1..256 W13/W2 | `issue89_c550_scale_mma/kernels/small_m_opt.cu`；`mma_v2.cu`；`issue89_c550_moe_engineering/python/e7_pipeline.py`；`e9a_ablate.py` | E5 `small_m_benchmark.csv`；E7 `dispatch_benchmark.csv`；E9A `optimization_ablation.csv` |
| 16 | Warp-level Optimization | 部分尝试 | E5 MMA v2 4/8 wave64（256线程、16-lane组、shuffle）；修复用 `blockDim.x` 导致4-wave回退（0.0283→0.0408ms）；无profiler/occupancy | W13/W2 MMA | `mma_v2.cu`；`grouped_moe.cu`；`w13.cu` | E5 `failed_attempts.md` #9；E5 summary；E5 `profiling/` |
| 17 | Small-M Specialization | 已尝试（有限收益） | E5 small_m R8/R4 tile 对 Gate M2–32 +2–6%；Down全M1–32仍W8最快；E6/E7 MTILE1/2；E9A M1 best sdot4 mt1；但 Mixed/Fixed M1仍慢于W8 full pipeline | M1–32 | `small_m_opt.cu`；`grouped_moe.cu`；`e7_pipeline.py` | E5 summary Stage3；E6/E7 summary；E9A ablation |
| 18 | Weight Reuse | 已尝试（有收益） | W13共享A减少读；grouped MTILE复用B跨多行；E6 unique activation复用；all-M persistent失败；受tile/padding限制 | W13/W2 small-mid | `w13.cu`；`grouped_moe.cu`；`moe_ops.cu`；E6 `stage6_pipeline.py` | E7 `w13_benchmark.csv`；E6 `pipeline_benchmark.csv`；E4 `failed_attempts.md` #5 |
| 19 | Kernel Dispatch | 已尝试（配置级） | E7 projection-aware：Gate/Up M<64 sdot、>=64 MMA；Down M<32 sdot、>=32 MMA；prefill_single M128 D1 vs D0 1.83x；expert-load hybrid为负；E9A仅配置消融 | M0..256 | `e7_pipeline.py` `run_w8a8_e7`；`stage3_dispatch_bench.py`；`e9a_ablate.py` | E7 `dispatch_benchmark.csv`/summary；E9A `optimization_history.csv`（R2/R3未运行） |

## 逐项说明（实现、收益、失败、shape、证据）

### 1. Packed Weight Loading
- 实现：E4 decode/fused 使用 packed uint8 weight（G32 16B data +1B scale，G16 8B+1B）；E4 D1 `packed_load`、D10 `full_mixed_decode`；E5/E6/E7 grouped kernel 直接读 packed weight（G32 hardcode）。
- 结果：E4 256MiB copy D0 0.73097ms/1468.9GB/s；packed load D1 0.68181ms/1181.1GB/s；Mixed full D10 1.01188ms/878.8GB/s。Packed loading 本身接近 Fixed INT4 带宽（Fixed INT4 D3 1181.3GB/s），但 Mixed format select+scale 使有效带宽明显下降。
- 失败/限制：Mixed 数据量减半不足以抵消解码/选择/scale 指令；E4/E5/E6/E7 packed G32 only，G16没有当前 grouped kernel；旧 packed `.so`/权重跨环境。
- 证据：`/data/experiments/issue89_c550_cooptimization/results/final/table1_decoder.csv`；`issue89_c550_cooptimization/summary.md`；`issue89_e9a_continued/results/mixed_storage_inspect.json`。

### 2. Vectorized Load
- 实现：`grouped_moe.cu` `load_chunk` 对 A/B 用 `uint4` 读取（每16个int8/16B），`w13.cu`/`moe_ops.cu` 使用 `uint4`/向量 load；`mixed_encoding.cuh` SWAR 按 uint32/uint4。
- 结果：作为内核基础实现存在，但没有独立“vectorized vs scalar”的同 shape 消融；E4 `table2_layout.csv` 的 `L5_vectorized_128b(=L1)` 没有 latency/带宽数据（只有逻辑布局标注）。不能给出独立收益，只能作为组合优化的一部分。
- 适用：W13/W2/grouped；证据：`issue89_c550_moe_engineering/kernels/grouped_moe.cu`, `w13.cu`；`issue89_c550_cooptimization/results/final/table2_layout.csv`（空白 L5）。

### 3. Coalesced Access
- 实现：E4 layout 研究比较 L0 interleaved、L1 separate、L4 4B aligned padded；L1 用独立 data+scale 连续布局；E4 `layout_opt.cu`/`python/layouts.py`。
- 结果：256MiB G32：L0 1003.3GB/s，L1 **1072.9GB/s**；G16 L0 1019.9、L1 **1090.6GB/s**；L4 padded G32 1093.7/G16 1155.5，但物理存储变 5.0/6.0bpw（G32 +17.6%/G16 +33.3%），逻辑延迟并未同步改善（G32 0.7508 vs L1 0.7212ms；G16 0.7228 vs 0.6837ms），所以无净收益。L2/L3/L5–L8 仅 storage/N/A。
- 适用：decode/packed layout；证据：`issue89_c550_cooptimization/results/final/table2_layout.csv`、`failed_attempts.md` #6/#12、`summary.md`。

### 4. SWAR Decode
- 实现：`mixed_encoding.cuh` `unpack_int4x8_swar`（INT4 sign-extend + byte_perm）；`grouped_moe.cu` `decode_chunk32_swar`（FP4 SWAR + tag mux）；E4 decoder V2 branchless SWAR。
- 结果：E4 V2 **1117.6GB/s**（256MiB，G32）优于 V0 LDS LUT 1092.9、V3 branch SWAR 997.7、V1 675.7、V5 33.1；Fixed INT4 decode D3 1181.3GB/s / Fixed FP4 1086.1；但 Mixed full D10 878.8 仍受 format select/scale 限制。E7/E9A Mixed 采用该 SWAR 路径。
- 失败/限制：Mixed SWAR 本身不是相对 W8 的速度解；G16 grouped kernel未实现；无 profiler 指令计数。
- 证据：E4 `table1_decoder.csv`；`issue89_c550_cooptimization/src/common/mixed_encoding.cuh`；`issue89_c550_moe_engineering/kernels/grouped_moe.cu`。

### 5. LUT Decode
- 实现：E4 V0 shared-LDS LUT decode（`decode_kernels.cu`/`decode_opt.cu`）；旧 native constant LUT；V5 register LUT array。
- 结果：V0 LDS LUT 1092.9GB/s 可用；V5 register LUT 33.1GB/s 严重退化（local memory/spill）；旧 constant LUT ~129GB/s 严重负优化；E4/E5/E6/E7 最终 grouped mixed 选 SWAR 而非 LUT，E5/E6仍保留 LDS LUT作为可能小M候选但未胜 V2。
- 失败原因：动态索引寄存器数组退化/constant LUT 慢；LDS LUT 对 G32 Mixed 竞争不过 V2；无 G16 现代 kernel。
- 证据：E4 `table1_decoder.csv`；`failed_attempts.md` #2/#4；`issue89_c550_native_kernels/summary.md`；源码 `decode_opt.cu`。

### 6. Branchless Decode
- 实现：V2 packed SWAR branchless mask；E7 `decode_word_swar` 对 INT4/FP4 同时解码后按 tag mask 选择；Fixed 用 template 分支（编译期 `if constexpr`）。
- 结果：V2 1117.6 vs V3 branch SWAR 997.7GB/s；E7 Mixed G32 使用 branchless tag select；但整体 Mixed 仍比 W8 慢（E9A L3 M128 2.893 vs B1 1.063ms）。
- 适用：Mixed/Decode；证据：E4 `table1_decoder.csv`；`mixed_encoding.cuh`；`grouped_moe.cu` `decode_word_swar`/`decode_chunk32_swar`。

### 7. Fused Decode + Dot
- 实现：E4 `fused_dot_kernels.cu`、`fused_predec.cu`、`fused_swar`、`fused_opt.cu`；E5 `scale_opt.cu`（sdot fused）；E6/E7 `grouped_moe.cu`（Mixed decode + sdot4；W13 fused）；E9A B1/B2/B3 都使用 fused kernel（single-op）。
- 结果：E4 table4 `opt_mixed_g32_predec_bf16` 相对 `old_mixed_g32_shared_lut`：Gate M1 0.01517 vs 0.01541（约1.02x）、M8 0.01883 vs 0.02098（约1.11x）、M128 0.07296?/0.07329 vs 0.07736（约1.05–1.06x）；但同表 self W8 Gate 0.01487/0.01614/0.05944 仍更快，Mixed M128 慢约18–23%。E5 real W13 Mixed MMA 0.0481 vs W8 0.0277；Down Mixed 0.0258 vs W8 0.0158；E9A L3 Fixed/Mixed M128比 W8 慢约2.0–2.7x。
- 失败原因：解码/scale/FP32转换指令与内存节省不平衡；大 M 计算/累加开销更显著；E4 `fused_opt` all-M persistent并行度不足（0.269 vs0.135ms）。
- 证据：E4 `table4_optimized_retest.csv`、`table3_real_baselines.csv`、`failed_attempts.md` #5；E5/E6/E7 summary；E9A `e9a_layer0_perf.csv`。

### 8. Weight Prepacking
- 实现：`real_pack.py`/`build_real_weights.py` 离线将真实 BF16/激活-aware 权重打包为 W8A8/Fixed/Mixed G32/G16 `.pt`；E5/E6/E7 `layer0_full`/7层；E9A 复用 layer0_full W8A8/Fixed/Mixed（hash/shape审计）。
- 结果：E9A layer0 三投影 packed `.pt` bytes：W8A8 808,457,935；Mixed G32 427,835,982；Fixed G32 427,836,117；Mixed G16 453,001,806（含容器开销；非严格硬件布局）。Prepack 令 timed benchmark 不包含权重重排/打包成本；E7/E6 分别对 Layer0 全256+其余6层256进行打包；E9A单算子仅 Layer0。
- 限制：完整40层+MTP尚未全量打包；packed `.pt` 的实际GPU layout与官方 checkpoint顺序/scale轴需转换验证；E7/E9A custom `.pt`不是直接从 public checkpoint 抽取（checkpoint alignment另证）；prepack成本不体现在L2单算子时间。
- 证据：`issue89_c550_scale_mma/python/{real_pack.py,build_real_weights.py}`；`issue89_c550_moe_engineering/results/weights/`；`issue89_e9a_continued/results/{mixed_storage_inspect.json,environment.json}`；`issue89_checkpoint_alignment/*`。

### 9. INT8 MMA
- 实现：E4 `mma_proto.cu`（单wave原型）；E5 `mma_v2.cu`（4/8 wave64, BM/BN/KCHUNK/DOUBLE configs, shared A/B, group scale for Mixed）；E6/E7 `grouped_moe.cu` grouped MMA + W13 dual-accumulator MMA；E9A core_mma 只测 cfg0（BM16），E9A ablation 含 cfg0/cfg2。
- 结果：E4 proto correctness 60/60但慢（W13 M128 W8 0.1256 vs sdot4 0.059）；E5 MMA v2 W13 M128 W8 **0.0278ms**、W2 M128 0.0156ms、Mixed W130.0502/W2 0.0258；E5 real Gate M128 W8 0.0277、Down 0.0158；E9A core_mma MMA cfg0 W13 M32 0.3206/M1280.5774 慢于 sdot4（0.1289/0.2591），Down M32 MMA0.1790 快于 sdot4 0.2830，但 M128 MMA0.3224 仍远慢于 official0.098；E9A ablation best MMA cfg2 M128 W13 0.4161/Down0.3213，仍慢于 official（163/98µs）。
- 限制/失败：config/shape相关（cfg0双buffer/资源回退）；无 device disasm 确认 `__builtin_mxc_mma_16x16x16i8` ISA；G16/Mixed G16 MMA未实现；大 M custom MMA 缺 MCTLASS级tile/流水。
- 证据：E4 `table7_mma_proto.csv`；E5 `results/mma/mma_v2_benchmark.csv`、`mma_v2_real_benchmark.csv`、summary；E9A `e9a_core_mma_raw.csv`、`optimization_ablation.csv`；源码 `mma_v2.cu`、`grouped_moe.cu`、`w13.cu`。

### 10. Scale MMA
- 状态：**未找到/未尝试硬件 scale-MMA**。源码中所有 scale 都是 integer dot/MMA 后的 FP32 multiply：sdot `acc[r] += float(d)*ws*sx[arow]`；Mixed 每G32 `eff` 后 FP32 acc；MMA W8 `static_cast<float>(acc[i])*ws*sx`；Mixed MMA 每G32 `accg` 后 `outacc += float(accg[i])*eff`。
- E5 Stage1只做了 scale 表示/解码/预取消融（S0 raw、S1 fixed scale诊断上界~2.7%、S2 FP16 predec、S3 BF16 predec、S4 FP32 predec、S5 register prefetch、S6 LDS staging、S7 collaborative layout、S8 hoist、S9组合）；不是 scale-MMA硬件指令。
- 适用/下一步：若硬件/库无 scale-MMA API，短期应按 FP32 scale epilogue优化；不得把“Scale MMA”写成已尝试成功。
- 证据：`issue89_c550_scale_mma/kernels/scale_opt.cu`、`mma_v2.cu`；`issue89_c550_scale_mma/summary.md` Stage1；`grouped_moe.cu` lines 449–461。

### 11. Group-wise Scale Fusion
- 实现：Mixed G32 sdot每个 32-weight chunk：`sdot16×2`→int32 dot→`eff*sx`乘加 FP32；Mixed G32 MMA每个G32组两次`mma_i8`→`i32x4 accg`→乘`eff`→FP32 outacc（避免跨组未缩放累加）；W8A8不使用group scale而是per-channel `ws`。
- 结果：E4 decode cost decomposition：D11 decode+dot 0.7494ms/470.1GB/s → D12 +group scale 0.7850ms/448.8 → D13 full cross-group accum 0.8384ms/341.4（说明组scale/FP32跨组累加有可测成本）；E5 Stage1 S1 fixed scale（仅诊断）相对S0最多~2.7%（M128）说明在sdot4中scale decode不是唯一主瓶颈；E5/E6/E7 Mixed整体仍慢于W8；Mixed MMA每G32组scale乘加与shared展开是主要开销假设（无profiler）。
- 证据：E4 `table1_decoder.csv`；E5 `scale_ablation_real.csv`/summary；`issue89_c550_moe_engineering/kernels/grouped_moe.cu`；`mixed_encoding.cuh`。

### 12. Shared Memory
- 实现：sdot grouped按MTILE将A加载`extern __shared__ sA`；W13 dual accumulator共享A并在寄存器/共享中复用；MMA v2使用`__shared__ sA/sB`（stride=KCHUNK+16）；Mixed MMA解码B到shared int8+shared scale；grouping用workspace GPU buffer；E5/E6/E7均使用。
- 结果：E7 W13 sdot F0→F3（shared A dual accumulator）M128 1.1054→0.7913ms（约1.4x），F5 0.8315；M1/M8 F0→F5 1.29–1.59x（E7 summary）；E4 V0 LDS LUT 1092.9 vs V2 1117.6；E5 S6 LDS scale staging负优化（M8 0.02467 vs 0.02382；M128 0.08457 vs 0.08096）；E5/E6 shared buffer资源在MMA上限制occupancy（无profiler）。
- 证据：E7 `w13_benchmark.csv`/summary；E5 `failed_attempts.md` #3/#6；E6/E7 kernels；E4 `table1_decoder.csv`。

### 13. Double Buffer
- 实现：E5 `mma_v2.cu` `DOUBLE`模板与KCHUNK128/256；E6/E7 `grouped_mma_*` / `grouped_w13_w8a8_mma_kernel` `NBUF=DOUBLE?2:1`，load next chunk 与 compute 当前 chunk 重叠。
- 结果：E5 W13 M128 W8A8最佳 `BM64_BN32_K256_double` 0.0278ms（相对prototype 4.5x）；W2 M128 `BM32_BN64_K128_double` 0.0156；E7 MMA cfg0（BM16_BN64_K128_double）在W13 M32/M128回退（summary/failed #4：双buffer/资源压力），E9A MMA cfg0 W13慢；E9A最佳custom配置随M变化（M128 W13 MMA cfg2 0.416 vs cfg0 0.577，仍慢official）。
- 证据：E5 `summary.md` Stage4、`mma_v2_benchmark.csv`；E7 `failed_attempts.md` #4；E9A `optimization_ablation.csv`。

### 14. Register Reuse
- 实现：E4 V5 register LUT（32项本地数组）；E4 `fused_opt.cu` 全M persistent权重驻留寄存器；E5 S5 raw scale register prefetch；W13 dual accumulator在寄存器缓存 `accg/accu`；MMA v2 `i32x4` accumulator。
- 结果：V5 33.1GB/s（严重退化）；all-M persistent W13 M128 Mixed 0.269 vs旧0.135ms（~2x慢，因grid64 block并行度不足）；E5 S5 M8 0.02476 vs S0 0.02382、M128 0.08257 vs0.08096；W13 dual accumulator是正向但属局部复用，不是全权重register reuse。
- 证据：E4 `failed_attempts.md` #2/#5、`table1_decoder.csv`；E5 `summary.md` Stage1；`w13.cu`。

### 15. Tile Size Tuning
- 实现：E5 `small_m_opt.cu`（R8_L32/R4_L16等）；E5 `mma_v2.cu` BM16/32/64、BN16/32/64、KCHUNK128/256、double/single；E6/E7 `MTILE`1/2/4/8/16、MMA cfg0–3（BM16/32,BN32/64）；E9A `e9a_ablate.py` 48行（sdot4 mtile1/2/4/8 + MMA cfg0/cfg2 BM16/BM32）只做配置选择。
- 结果：E5 Stage3 Gate M2/4/16/32最佳 R8_L32_t256_predec_bf16 比原 R16_L16 快约2–6%；Down M1–32仍W8最快；E9A ablation：M1 W13 sdot4 mt1 0.02790（worst 0.06182）、M8 mt2 0.07972（worst0.17092）、Down M8 mt4 0.08727；M32 Down MMA cfg0 0.17966 vs sdot4 worst0.37939；M128 W13 MMA cfg2 0.41613（worst1.02316）、Down MMA cfg2 0.32133（worst1.16808）。最佳配置显著但大 M 仍慢 official。
- 限制：E5/E6/E7旧环境；E9A不同M/投影最佳不同；跨run方差（见baseline audit）；无 profiler。
- 证据：E5 `results/small_m/small_m_benchmark.csv`；E9A `optimization_ablation.csv`；E7 `dispatch_benchmark.csv`；源码 `small_m_opt.cu`/`mma_v2.cu`。

### 16. Warp-level Optimization
- 实现：E5 MMA v2 4/8 wave64 block（256/512 threads）；wave=tid>>6，16-lane row groups，lane_g用于int32x4广播；sdot用16-lane group+shuffle `__shfl_xor_sync`归约；W13/Gate+Up双累加器；E7 `grouped_moe.cu`同样4 wave64/256 threads。
- 结果：E5 MMA v2实现从proto 0.1256→0.0278ms（但含多波/tile/double整体，不是单一warp优化）；E5 failed #9：8-wave最初误用`blockDim.x`作步长，4-wave回退40%（0.0283→0.0408ms），改编译期`THREADS`恢复；无 profiler/sass确认warp stall/occupancy。
- 证据：E5 `summary.md` Stage4、`failed_attempts.md` #9；`mma_v2.cu`；E6/E7 `grouped_moe.cu`。

### 17. Small-M Specialization
- 实现：E5 `small_m_opt.cu`/Stage3；E6/E7 `MTILE`/`G0` sdot小M；E9A sdot4 mtile1 for M1、mtile2 for M8；E5/E6/E7 W13/grouped。
- 结果：E5 Gate M2/4/16/32 R8_L32 2–6%收益；Down全M1–32仍W8最快；E9A M1 W13 sdot4 0.02720/Down0.02265（都比旧small_m候选快，因不同harness）；E9A M1 official W13 attribution invalid；B2/B3 M1 full pipeline比B1 W8慢（0.1905/0.2126 vs0.1667ms），所以small-M W4A8尚未超过W8。
- 证据：E5 `summary.md` Stage3；E9A `e9a_smoke_core_raw.csv`、`e9a_layer0_perf.csv`；`small_m_opt.cu`。

### 18. Weight Reuse
- 实现：grouped sdot/MMA每个tile加载B一次，对MTILE/BM多行复用；W13共享A跨Gate/Up；E6 unique token activation reuse（Top8只量化一次）；E6 Q4 native quant unique tokens；E7/E6 `moe_pipeline`；E4 all-M persistent是失败的极端权重驻留尝试。
- 结果：W13 F3/F5 dual accumulator M128 1.4x vs F0（含共享A/双输出）；E6 pipeline M8 W8 P0→P6 0.471→0.248ms（含quant/silu/reduce，L3）；P6 M1 0.140ms given-topk；all-M persistent失败；E9A Layer0 B1 M128仍慢 official（1.06 vs0.677ms，L3）说明复用不足/布局问题。
- 证据：E7 `w13_benchmark.csv`；E6 `pipeline_benchmark.csv`/summary；E5 `failed_attempts.md` #5；源码 `w13.cu`/`grouped_moe.cu`。

### 19. Kernel Dispatch
- 实现：E7 `e7_pipeline.py`：`gate/up_mode=auto` M>=64 MMA否则sdot；`down_mode=auto` M>=32 MMA否则sdot；`w13` 模式统一 Gate/Up；expert-load hybrid D3–D5存在但负结果；E9A `e9a_ablate.py`只做配置选择（V1_config_dispatch_selection，无C++修改），`optimization_history.csv`明确R2/R3未运行。
- 结果：E7 dispatch best prefill_multi：M1 D2 0.20275ms、M8 D2 0.35277、M32 D0 0.76698、M64 D0 1.11002、M128 D1 1.58566（D0=all_sdot）；prefill_single M128 D1 0.93030 vs D0 1.835x；decode_real 小 M D2 1.01x；hybrid未胜；E9A ablation最佳配置显著优于最差但无源码优化收益；E9A没有R2/R3 kernel优化。
- 证据：E7 `dispatch_benchmark.csv`、`summary.md`/`failed_attempts.md` #3；E9A `optimization_history.csv`、`optimization_ablation.csv`、`dispatch_policy.json`。

## 已知失败/不建议原样重复的方向

- 旧 E_ALLOC=128 real-routing（UB/INVALID）：不要重跑旧 kernel 配置；必须 E_ALLOC=256+guard。
- 旧 Stage5 Down -1 padding 自定义 metadata：Xnack；不要重跑；使用官方 `moe_align_block_size`。
- 寄存器动态 LUT数组 V5（33.1GB/s）、constant LUT（129GB/s）、L1/L4 padded layout（物理bpw上升且无净快）、all-M persistent（并行度不足）、S5/S6/S9 register/LDS scale staging（负/小）、all-expert hybrid dispatch（metadata/双launch开销）、G6 single-block grouping（旧 E7 summary 115us vs G5 92us）、纯 sdot4 大 M（对 official 明显落后，尤其 Down）、G16 grouped kernel（不存在）、无新假设的重复 predecode/scale ablation（E5已说明sdot4 scale decode upper bound ~2.7%）。
