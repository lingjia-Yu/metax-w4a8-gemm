# L2 Bottleneck Analysis — 基于已有证据的初步分析

> 约束：无 GPU profiler（`mxprof/msprof/mcuobjdump` 不可用）、无 device disasm、无 HBM/cache/stall/occupancy counter。以下严格区分 **MEASURED（既有实测）**、**SOURCE_EVIDENCE（源码/编译资源报告）** 与 **HYPOTHESIS（推断，需新实验验证）**。
> 所有 E9A 数值为既有实验记录；E4/E5/E6/E7 为旧环境，仅用于机制/方向佐证。

## 1. 权重访存是否构成瓶颈？

**MEASURED**
- E4 Decode 256MiB：copy D0 **1468.9 GB/s**（0.7310ms）；Fixed INT4 D3 **1181.3 GB/s**（0.682ms）；Fixed FP4 D6 1086.1；Mixed full D10 **878.8 GB/s**（1.012ms）。Mixed decode 有效带宽约为 copy 的 60%、Fixed INT4 的 74%。
- E5 新环境 Decode 256MiB：torch copy 1326.1GB/s；Fixed INT4 D3 1181.3；V2 SWAR Mixed **1117.6GB/s**；Mixed full（E4 口径）878.8；L1 layout 1072.9GB/s。
- E9A `roofline_analysis.csv`：**theoretical_effective_GBps** 是按“每个活跃 expert 权重读一次”的理想最小流量估算，不是实测 HBM 带宽：
  - M1 W13：official 427 GB/s，custom sdot4 619 GB/s（但 official M1 W13 attribution 有 fast-path 污染，不能作干净 B0）；M1 Down：official 157，custom 376 GB/s。
  - M8 W13：official 1113，custom 950；Down official 692，custom 466 GB/s。
  - M32 W13：official 1446，custom sdot4 1133，custom MMA cfg0 456；Down official 1254，custom sdot4 266，MMA 420 GB/s。
  - M128 W13：official 1393，custom sdot4 885，MMA cfg0 397；Down official 1203，sdot4 113，MMA 378 GB/s。
- E9A single-op（GPU event kernel-only；单位µs，详表见 `L2_baseline_audit.md`）：
  - M1 Down：B0 54.11 vs B1 22.65（B1 2.39x faster；clean-ish）。
  - M8 Down：B0 55.40 vs B1 82.88；M32 59.11 vs 283.02；M128 97.95 vs 1075.38。
  - M8 W13：B0 68.08（首轮1.2679ms outlier）vs B1 79.91；M32 100.67 vs128.90（core_mma）/221.94（core）；M128 163.12 vs259.10（core_mma）/722.89（core）。
- Layer0 L3趋势（E9A `e9a_layer0_perf.csv`；不是 L2 单算子结论）：M128 B1 W8 1.0635ms，B2 Fixed 2.1545ms，B3 Mixed 2.8931ms；decode/权重开销在高 M 下没有换成相对收益（见 §8）。

**判断（证据支持但非 profiler 因果）**
- 小 M/Decode 权重读占明显主导：Decode 有效带宽接近 copy 的 60–80%；Small-M W13/Down 中自定义 kernel 可因减少 overhead/复用胜出（M1 Down clean-ish）。
- 大 M 时 custom kernel 的理想有效带宽仍显著低于 official MCTLASS（尤其 Down M32/M128），说明**要么实际流量/多次读取/padding 大于理想模型，要么解码/scale/累加指令不能与访存重叠**；仅凭 roofline 不能定因。
- **HYPOTHESIS（未验证）**：custom grouped Down 的 padding/tile 多读、未装箱的 M 维度、FP32 累加/scale 序列化、以及 MMA cfg0 低效导致实际有效带宽远低于理论值；需要 profiler/受控消融验证。

## 2. INT4 解码的额外开销

**MEASURED**
- E4 Decode：Fixed INT4 D3 1181.3GB/s vs copy 1468.9（约19.6%带宽损失）；Mixed full D10 878.8（比 Fixed INT4 再低约25%）。
- E4 fused real-weight 结果（8专家 harness，旧环境）：
  - Gate M8：self W8A8 0.01614ms；Fixed INT4 0.01728；old Mixed 0.02098；opt Mixed predec 0.01883。
  - Gate M128：self W8A8 0.05944；Fixed INT4 0.06331；old Mixed 0.07736；opt Mixed predec 0.07329。
  - Down M128：W8A8 0.06835；Fixed INT4 0.07299；old Mixed 0.08525；opt Mixed predec 0.08156。
- E5 真实权重（旧环境）：Mixed predecBF16 sdot4 Gate M8 0.02326 / M128 0.0790 左右；W8A8 MMA M8 0.02037 / M128 0.02767（E5 summary Stage4）。Mixed MMA Gate M128 0.0481 vs W8A8 0.0277；Down Mixed 0.0258 vs W8 0.0158。
- E9A B2/B3 无 single-op；L3 Layer0 M128 Fixed 2.1545 / Mixed 2.8931 vs B1 W8 1.0635ms。
- 源码层面：`grouped_moe.cu` 的 Fixed 路径每个32权重做 `decode_chunk32_int4`（2次 `sdot16_u4`）→ int32 dot → FP32 scale/sx；Mixed 还要同时解 INT4/E2M1、按 tag 选择、E4M3 decode 与 `*0.5` 校正。**SOURCE_EVIDENCE**；未有指令计数。

**判断**
- INT4 解码本身给 Decode 带来约20%级别带宽成本；加上 format select + E4M3 scale 后 Mixed 总成本接近 40% 带宽损失（Decode microbench）。Fixed INT4 相对 Mixed 更快（E4/E5/E6/E9A L3均同向），但仍未超过 W8A8 的 GEMM 性能。
- **HYPOTHESIS**：Grouped 场景下解码开销并未被 MTILE/BM 权重复用充分摊薄，且 Mixed 的 `decode_word_swar` 对每 chunk 的 bit 操作 + scale 换算使大 M 的指令/带宽比更差；需按阶段/加载-计算重叠实验确认。

## 3. Mixed 格式选择的额外开销

**MEASURED**
- E4 Decode cost decomposition（256MiB，G32）：固定 FP4 decode D6 1086.1GB/s；format select D7 929.1；E4M3 scale decode D8 878.4；FP4 scale correction D9 879.0；full mixed D10 878.8GB/s。即 format select + scale decode/校正相对 fixed FP4 使有效带宽下降约19%。
- E4 optimized real-weight：Mixed predecBF16 仍慢于 Fixed INT4（Gate M8 0.01883 vs0.01728；M128 0.07329 vs0.06331；Down M128 0.08156 vs0.07299），而 W8A8 更快。
- E9A L3 M128：B2 Fixed 2.1545ms vs B3 Mixed 2.8931ms（Mixed/Fixed≈1.34x slower）；B3 Mixed 相对 B1 W8 2.72x slower。B3 G32 hardcoded；G16无当前 kernel latency。

**判断**
- 额外开销主要由 bit7 tag 的格式选择/双解码分支、E4M3 scale decode、FP4 factor 校正以及每 G32 group 的 FP32 scale 累加组成；E4 源码 `decode_word_swar`/`block_scale_mixed` 与之对应。
- **HYPOTHESIS**：在 grouped W13/Down 中 Mixed 的 `sB` 共享内存展开（MMA mixed kernel）与 scale 处理成为主要成本；但 E9A B3 实际走 sdot4，不能把 MMA mixed 的问题套到当前 B3；需要先在 same harness 测量 Mixed vs Fixed vs W8 的逐阶段 cost。

## 4. Group-wise Scale 计算成本

**MEASURED**
- E4 decode microbench：D11 decode+int dot 0.7494ms / 470.1GB/s → D12 +group scale 0.7850ms / 448.8GB/s → D13 full cross-group accum 0.8384ms / 341.4GB/s（同一 G32 mixed random 口径；说明 group scale/FP32→FP32 cross-group accumulation 叠加有可测成本）。
- E5 Stage1 scale ablation（真实 Mixed G32 Layer0，sdot4，旧环境：`scale_opt/scale_ablation_real.csv`，summary）：
  - S0 raw SWAR M1/M8/M128 = 0.01656/0.02382/0.08096ms；
  - S1 fixed scale（仅诊断上界，非可部署）M1/M8/M128=0.01644/0.02318/0.07876，相对收益最大约2.7%（M128）；
  - S2 predec FP16（+1B/block）M1/M8/M128=0.01633/0.02295/0.07868；S4 predec FP32（诊断5bpw）0.01632/0.02285/0.07855；
  - 结论：在 sdot4 中 scale decode 本身不是主瓶颈（上界仅~2.7%），预解码/预取收益仅~1–4%；S5/S6/S7负优化/S9局部。
- 源码：Mixed MMA（`grouped_moe.cu` 449–461）每 G32 group 做 `mma_i8`×2→`accg`→`float(accg)*eff`→FP32 `outacc`；Mixed sdot 每个 32 chunk `float(d)*eff*sx[arow]`。

**判断**
- **MEASURED**：scale decode在旧 sdot4 中不是最大瓶颈（~2.7%上界）；但 group-wise scale 的 FP32 乘加/转换是每32权重固定成本，且 E4 D12/D13 显示可测成本。
- **HYPOTHESIS**：在 Mixed MMA 路径下，每group FP32 转换/scale FMA 与共享内存展开的交互可能成为瓶颈；未测（E9A B3 不是 MMA mixed）。不能将 sdot4 的2.7%上界直接外推 MMA。

## 5. INT32 到 FP32 转换及累加开销

**MEASURED/SOURCE**
- 源码：sdot4/MMA 输出是 int32（或 i32x4）；`static_cast<float>(d) * ws * sx[arow]`（sdot/MMA W8）与 `float(accg[i]) * eff`（Mixed MMA）均为 FP32 转换/乘加；W8A8 MMA 在完整 K 后一次/通道乘 scale；Mixed 每 G32 group 一次（每 G32 进行2次 mma_i8）。
- E4 D11/D12/D13：decode+int dot 0.7494ms，加 group scale 0.7850ms，加 cross-group FP32 accum 0.8384ms；相对 D11 总变化约 +12%。
- E5 MMA v2 W8A8 Down M128 0.0158ms（与 BF16 0.0160/0.0158 持平）；Mixed Down M128 MMA 0.0258ms（仍比W8慢63%），W13 Mixed 0.0481 vs W8 0.0277；说明 W8A8 下转换/scale在 MMA 后处理中被摊销，Mixed每group转换/scale更重。

**判断**
- **MEASURED**：group-wise scale/FP32 accumulation 在微基准有 ~12%量级成本，且 Mixed 比 Fixed/W8 多每群转换。
- **HYPOTHESIS**：分组越多（G16>G32）转换/scale频率越高，可能是 G16 kernel 慢/未实现的重要原因；需测 G16/32相同kernel；当前无 G16 grouped kernel数据，不能断言。

## 6. 寄存器与 Occupancy 问题

**MEASURED/SOURCE（mxcc -resource-usage；无 profiler counters）**
- E5 Stage5：MMA v2 kernel 约 `MTregisters 30–54`、`STregisters 31–44`、stack frame 0（无 spill），shared 9–43KB，staticMaxWarps/PEU 2–8；Mixed MMA 54 regs vs W8A8 30–48；Mixed MMA 因 packed B decode→shared int8 与 per-group scale FMA 压力更大。
- E4 V5 register LUT 33.1GB/s（动态索引导致局部内存/spill）；E4 all-M persistent `fused_opt` 0.269 vs0.135ms（grid仅N/16 block，并行度不足，不是occupancy改进）。
- E5 failed #9：8-wave最初用`blockDim.x`导致4-wave性能回退约40%（0.0283→0.0408ms）；改compile-time THREADS恢复。

**判断/HYPOTHESIS**
- 有源码/资源报告证据表明 Mixed/MMA 的寄存器和共享内存压力高于 W8A8；但**没有真实 occupancy/stall/LDS bank conflict 计数器**，不能说“已证明 occupancy 是主瓶颈”。下一阶段应在相同 shape 做寄存器上限/shared/双缓冲/occupancy 受控实验。

## 7. 自研 GEMM 与 MCTLASS 的基础性能差距

**MEASURED（E9A Continued，M1/M8/M32/M128；GPU event kernel-only，单位µs；B0=official，B1=custom E7 W8A8）**

| M | 投影 | B0 official | B1 sdot4 (core_mma) | B1 sdot4 (core run) | B1 MMA cfg0 | 观察 |
|---:|---|---:|---:|---:|---:|---|
| 1 | W13 | 39.40* | 27.20 | — | — | *B0 attribution likely fastpath，不可作纯 B0；custom 看似快/不成立clean |
| 1 | Down | 54.11 | 22.65 | — | — | custom 2.39x clean(ish) 领先 |
| 8 | W13 | 68.08（首轮1.2679ms outlier） | 79.91 | — | — | custom 慢约1.17x（或更差 if outlier；official median有outlier） |
| 8 | Down | 55.40 | 82.88 | — | — | custom 慢约1.50x |
| 32 | W13 | 100.67 | 128.90 | 221.94 | 320.59 | official快约1.28–3.2x（取决于run） |
| 32 | Down | 59.11 | 283.02 | 283.03 | 179.02 | official快约3.0–4.8x |
| 128 | W13 | 163.12 | 259.10 | 722.89 | 577.43 | official快约1.6–4.4x |
| 128 | Down | 97.95 | 1075.38 | 1075.10 | 322.41 | official快约3.3–11.0x |

**判断**
- 基础性能差距已由 E9A 实测确认：M8 起官方 MCTLASS 单算子明显领先；M32/128 Down 差距最大（sdot4 3–11x；MMA 仍约1.7–3.3x慢于official Down M128）；W13差距相对小但M32/128仍1.3–4x。
- 公平性边界：B0 output bf16 vs B1 fp32；B1 `.so` 旧工具链编译；M8 W13 official outlier；跨run B1 sdot4 波动；M1 W13 B0 attribution 无效。故上表是“现有记录”，不是最终干净 baseline rank。
- **HYPOTHESIS（未验证）**：MCTLASS 的成熟 tile/多stage/特化大M排布与更低指令开销是差距来源；custom 大M MMA cfg0 效率差；Down K512 短K使 scale/overhead/权重布局影响更大。

## 8. 为什么 M 增大后 W4A8 相对性能下降？

**MEASURED（E9A Layer0 L3 full pipeline；ms；同 run/同层/同真实路由；**不是 L2 单算子加速结论**）**

| M | B0 official+torch glue | B1 W8 custom | B2 Fixed INT4 | B3 Mixed G32 | B1 相对 official | B2/B1 慢倍率 | B3/B1 慢倍率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6271 | 0.1667 | 0.1905 | 0.2126 | 3.76x faster | 1.14x | 1.28x |
| 8 | 0.6243 | 0.3013 | 0.3571 | 0.4593 | 2.07x faster | 1.19x | 1.52x |
| 32 | 0.6728 | 0.5810 | 0.8250 | 1.0714 | 1.16x faster | 1.42x | 1.84x |
| 128 | 0.6767 | 1.0635 | 2.1545 | 2.8931 | 0.64x（official快1.57x） | 2.03x | 2.72x |

**MEASURED辅助**
- E9A single-op：B0 W13/Down 从 M32到M128增长有限（W13 100.7→163.1µs；Down59.1→97.9µs），B1 sdot4 Down从283µs→1075µs（3.8x增长），明显差于官方；B2/B3 single-op无数据。
- E4/E5/E6：Fixed INT4 在所有测过 shape 比 W8 慢；Mixed比 Fixed 更慢；E5/E6 小M Mixed接近 W8 但 M>=8 落后；E9A L3同向。
- E5/E6/E7 的固定开销/launch/grouping/scale转换在 M 小时占比高；大 M 时计算/累加/布局/MMA效率占比上升。

**解释（区分证据与假设）**
- **MEASURED**：随 M 增大，W4A8（B2/B3）相对于 B1 W8 的时间倍率从 1.1–1.3x 增至 2.0–2.7x；在 L3 full pipeline 下 Fixed/Mixed 相对 W8 的劣势随 M 扩大。E9A 单算子 Down sdot4 明显随 M 变差（283→1075µs）。
- **HYPOTHESIS（未直接证明）**：(a) W4A8 依赖解码/scale/FP32组累加，大 M 时 raw compute 与 MMA 效率不足，且解码不能与 compute 重叠；(b) sdot4/grouped Down 短 K (K=512) + 4-bit packed 解码使每元素指令开销占比高；(c) B2/B3 未使用高效 MMA/双缓冲/大 tile（E9A B3实际走 sdot4，B2无MMA）；(d) 真实 expert load/padding 与 tile 选择导致浪费；(e) 可能的寄存器/shared压力（无profiler）。需 H2/H3/H5 实验验证，不能把假设写成定论。

## 9. 证据强度矩阵：哪些是实测、哪些是假设

| 判断 | 证据类型 | 依据 | 置信度/限制 |
|---|---|---|---|
| B0 vs B1 M8/32/128 官方单算子领先（Down差距最大） | **MEASURED** | E9A raw `e9a_core_mma_raw.csv`/`e9a_core_raw.csv`/`e9a_smoke_core_raw.csv` | 高（但 dtype/旧编译/outlier/跨run方差限制“最终排名”） |
| B0 M1 W13 是纯 MCTLASS | **假设不成立/污染** | 静态条件+cache lock mtime；无调用日志 | 高怀疑；需禁fast path实测确认 |
| B2/B3 L2 single-op 落后/领先 | **无数据** | E9A 没测 | 不能判断；必须补实验 |
| Mixed/Fixed decode 带宽低于 W8/Fixed | **MEASURED** | E4 table1_decoder/table4 | 高（旧环境 microbench；不是 grouped GEMM） |
| Group scale/FP32累加有成本 | **MEASURED/SOURCE** | E4 D11–D13；E5 scale ablation；kernel源码 | 中等（microbench/旧环境；非 profiler） |
| Mixed format select/E4M3 scale decode成本 | **MEASURED** | E4 D6–D10 | 高（decode microbench） |
| 权重访存在小M主导 | **MEASURED推断** | decode带宽/roofline/small-M | 中（无HBM counter/实际流量） |
| 大M Down custom 差距来自 tile/padding/MMA效率 | **HYPOTHESIS** | E9A趋势+源码+旧E5/E6分析 | 中低（需 profiler/受控 tile 实验） |
| Mixed MMA shared展开/寄存器压力是主要瓶颈 | **HYPOTHESIS** | E5资源报告/源码；无profiler | 低中 |
| Register/occupancy是主瓶颈 | **HYPOTHESIS** | 资源用量与负结果 | 低（无occupancy counter） |
| E4/E5/E6/E7 历史速度可代表 E9A 新环境 | **不成立** | 旧MACAvs新MACA/旧编译；overnight仅correctness | 禁止跨环境排名 |
| E_ALLOC=128 旧结果可用 | **INVALID** | E4 invalidated_results | 禁止引用 |
| 2.07x 是 L2 加速结论 | **不成立（L3口径）** | E9A full pipeline official-torch-glue vs E7 custom；非L2/非official完整wrapper | 只能作L3观察，不能作L2结论 |

## 初步优先攻击方向（供实验计划细化）

1. 先修正 **基线归因/工具链**（B0 M1 W13 fast path；B1/B2/B3 same-toolchain recompile；B2/B3 single-op补测）；否则无法判断真实差距。
2. 大 M **Down/W2**：目前官方领先最大（Down M128 official 98µs vs custom best sdot/MMA ~322–1075µs）；需要 MMA tile/padding/布局/group-scale 新结构假设，不是重复 sdot4。
3. 大 M **W13**：W13官方163µs vs custom best cfg2 416µs；双累加/group-scale/tile优化潜力。
4. **Mixed/Fixed decode+scale**：已有 microbench 说明开销大；若新假设不能超过 E5 predecode上界（sdot4~1–4%），应快速止损，不重复旧 LUT/register 失败项。
5. 小 M：B1 W8 在 M1 Down 有 clean-ish 领先；W4A8 尚需先在 L2 单算子证明能超过 B1 W8（当前 E9A full pipeline B2/B3 M1 还慢于 B1），再考虑 L3 集成。
