# L2 Experiment Plan — 下一阶段优先验证假设（等待审核，不启动）

> 本文件仅为 **实验设计**；当前不启动任何 GPU 实验、不编译、不修改代码。待审核通过后，需先确认 GPU 空闲并遵守设备异常立即停止规则。
> 目标：让 W4A8 GEMM（B2 Fixed INT4 / B3 Mixed INT4/E2M1）在实际性能上超过现有 W8A8；L2 只评价 independent W13 / W2 GEMM，L3 完整 MoE / 端到端另行评估。
> 资源估算均为 **1×MetaX C550 64GiB 单卡、独立临时进程、只加载 Layer0 256-expert packed 权重** 的量级；不含完整 35B 模型。每项实验都先做 correctness gate，再做与对照交错的重复计时；若出现 Xnack/IllegalAddress 立即停止。
> 本轮不执行；所有 baseline/工具链修正属于下一阶段获批准后的第一件事。

## 优先级 0（必须先完成的前置校准，非性能结论）

### H1 — 修正 L2 Baseline 归因与工具链偏差（Clean B0/B1/B2/B3 single-op 基线）

- **实验目的**：消除当前 B0 M1 W13 fast-path 污染、B1/B2/B3 旧 `.so` 编译工具链偏差、B0/B1 输出 dtype 差异，建立同一 SDK/同一时钟/同一计时边界下的 B0/B1/B2/B3 independent W13/W2 基线；同时补齐 B2/B3 single-op 的 NOT_MEASURED。
- **唯一变化的变量**：baseline backend/format（B0 pure MCTLASS vs B1 W8A8 vs B2 Fixed INT4 G32 vs B3 Mixed G32）与对应权重格式；其他固定（同 Layer0 256专家 bank、同真实路由/激活 quant 语义、同 metadata 生成 `moe_align_block_size` BM16、同 GPU event kernel-only 计时、同输出比较 cast；B1/B2/B3 先用同一套 3.10.3.5 工具链重新编译一遍后冻结）。
  - 必须显式设置并记录：`KERNVANE_C550_FAST_DECODE_OPS=0`（或至少 `KERNVANE_C550_FAST_MOE_W8A8_W13=0`）以保证 B0 M1 W13 是 mctlassEx；同时记录 env 快照，避免 silent fast path。
  - 前置修复证据（不测性能）：在 B0/B1 output dtype 统一比较口径（B0 bf16 cast vs B1/B2/B3 fp32→bf16 及原 fp32 两列）；记录编译器/mxcc 版本与 `.so` hash。
- **对照组**：B0 pure MCTLASS（fast-path disabled）；B1 W8A8；B2 Fixed INT4 G32；B3 Mixed G32。每组 internally 使用相同 W8A8 vs W4A8 输入/激活 code 构造校验；单算子 W13 与 Down/W2 都测。
- **实验 Shape**：Layer0 real heldout prefill，256 experts，W13 K=2048,N=1024,topk=8；W2/Down K=512,N=2048,topk=1（A assignment rows）；M=1,8,32,64,128,256（可扩展 512/1024）；至少 5 轮独立交错（rounds），每轮 warmup 固定；同时记录 global M、R=M*8、active experts、per-expert load/padding、padded rows。
- **评价指标**：GPU event kernel-only median/P95/逐轮（排除 metadata/grouping/plan 及显式说明）；同输出正确性（rel L2/cosine/max_abs/finite）；有效带宽/TOPS（明确为理论最小流量估算，不是 HBM counter）；快速路径占用记录；工具链/hash。
- **成功判据**：M1 W13 B0 不再命中 fast path；四套 baseline 在同一 runtime/同工具链可重复测量，B0/B1/B2/B3 均有完整 W13/W2 表；现有 invalid/outlier/跨run差异全部有解释；如果 B2/B3 在此仍远慢于 B1，则停止“L2大M反超”幻想前先取得干净差距数据。
- **失败判据**：仍无法避免 fast path/旧 `.so`/输出 dtype 不同；任一设备异常；同 shape 逐轮 CV 异常高且不可解释（须先修复测量而非挑最快值）。
- **预计 GPU 资源需求**：1×C550 64GiB，Layer0 packed 三投影权重 <1GB（W8+Mixed/Fixed ~1.7GB），workspace/activation/输出 <2GB；GPU 时间约 45–90 分钟（含编译如需重新编译）；CPU 分析另计；不加载完整模型。

---

## 性能假设（按预期收益排序）

### H2 — Down/W2 大 M W4A8 MMA + padding-aware tile 优化（最高性能 ROI）

- **实验目的**：针对当前最大官方/自研差距（E9A Down M128：B0 ~98µs vs B1 sdot4 ~1075µs / best custom MMA ~321µs；M32 B0 ~59µs vs B2/B3无single-op；Down 是 W4A8 最差投影），验证 B2/B3 在真正大 M 下通过更高利用率 MMA tile/padding-aware layout 能否逼近或超过 B1 W8A8。
- **唯一变化的变量**：W2/Down 的 grouped MMA 计算路径/tile 配置（BM∈{16,32,64}、BN∈{32,64}、KCHUNK∈{128,256}、double buffer on/off、padding-aware expert tile 选择），固定权重/量化/scale/activation/metadata/计时边界；B1 W8A8 使用同一 tile kernel 作对照，B0 pure MCTLASS 保留作上限参考。
- **对照组**：同 shape 的 B1 W8A8（同 tile） + B0 pure MCTLASS（上限）；当前已知 B2 Fixed / B3 Mixed sdot4 为“旧基线”，不作为唯一对照。
- **实验 Shape**：Layer0 real routes，W2 K=512,N=2048,topk=1，M=32,64,128,256（先做 M32/128；可选 512），256 experts；先 correctness 用 M8/M32 真实 topk 路由与固定随机负载，再扩展。
- **评价指标**：GPU event kernel-only median/P95（5+ 轮、交错），正确性 rel L2 vs exact reference / BF16 gold（新 BF16 gold 若要比较精度需单独批准），有效 bytes/TOPS（标 theoretical），padded rows/实际 load 统计；记录是否超过 B1 W8A8 及超过幅度。
- **成功判据**：B2 或 B3 W2 至少一个 shape（优先 M64/M128/M256）median ≤ B1 W8A8 同 shape（目标 ≥1.05x speedup），正确性通过（B2/B3 对比 exact quant reference；精度损失与 E7 7层/既有 BF16 口径一致），且跨轮可复现；否则认为该方向正收益假设失败。
- **失败判据**：所有 tile/config 仍 > B1 的 1.1x 慢以上，或 correctness/设备异常，或改善仅来自 outlier 单轮；失败后不要继续扫同一 tile 参数，转向 H3/H5 或停止 W4A8 速度主张。
- **预计 GPU 资源需求**：1×C550 64GiB，Layer0 Down/相关 packed 权重 + 视图 <1GB GPU，workspace/输出 <2GB；约 1–3 小时（编译/正确性/多配置交错测量）；不加载完整模型。

### H3 — W13（Gate+Up）W4A8 fused dual-output / group-scale MMA 优化

- **实验目的**：W13 权重占 2/3，当前 E9A W13：M32/M128 official 100.7/163.1µs vs B1 sdot4 128.9/259.1µs 或 cfg2 416µs，差距比 Down 小但仍有 1.3–4x；验证 W4A8 W13 通过双输出 MMA + packed decode + per-G32 scale 融合能否达到/超过 B1 W8A8。
- **唯一变化的变量**：W13 的 kernel 结构（sdot4 dual-output vs MMA dual-output/双缓冲/BM-BN-KCHUNK + packed decode/scale fusion）；固定 weights/scales/activation/metadata/计时边界与 B1 同配置对照。
- **对照组**：B1 W8A8 W13 同 tile/同 harness；B0 pure MCTLASS W13 作上限；旧B2/B3 sdot4作为旧基线。
- **实验 Shape**：W13 K=2048,N=1024,topk=8，Layer0 real routes，M=8,32,64,128,256；256 experts；正确性先用 M8/M32。
- **评价指标**：GPU event kernel-only median/P95、rel L2/cosine/max_abs/finite、缓存/workspace（若有）、padded/load 统计；与 B1/B0 同 shape 比较。
- **成功判据**：B2 或 B3 W13 至少一个目标 shape（优先 M32/M64/M128）median ≤ B1 W8A8 同 shape（目标 ≥1.05x），正确性通过且跨轮可复现；或相对当前 B2/B3 W13 有 ≥25% 稳定提升且已接近 B1（作为阶段进展，但不应称超过 W8A8）。
- **失败判据**：W13 仍比 B1 慢 >1.2x 且无清晰瓶颈可继续；或 packed decode/scale 改动无效果；停止扩张。
- **预计 GPU 资源需求**：1×C550 64GiB，Layer0 W13 packed 权重 <0.7GB GPU、workspace/输出 <2GB；约 1–3 小时。

### H4 — Small-M（M=1/2/4/8）W4A8 专用路径与权重复用（验证能否先在小 M 超过 W8A8）

- **实验目的**：现有 E9A L3 small M：B2/B3 比 B1 W8 慢（M1 0.1905/0.2126 vs0.1667ms）；E9A single-op M1 Down B1 2.39x快于 B0（clean-ish），但 B2/B3 无 single-op；验证 W4A8 通过 MTILE/N-tile/weight reuse/预解码 scale 在小 M 的 fixed-overhead 主导区先取得相对 B1 W8 的胜点。
- **唯一变化的变量**：small-M 专用 tile/MTILE/N-tile 与权重/scale 预取布局（sdot4/小 M kernel）；固定 B1 W8A8 对照为同 shape/同 harness；B0 pure MCTLASS with fast-path disabled 作为上限参考。
- **对照组**：B1 W8A8 small-M 配置；B0 pure MCTLASS；当前 B2/B3 旧配置。
- **实验 Shape**：W13 N=1024,K=2048,topk=8 与 W2 N=2048,K=512,topk=1，M=1,2,4,8；Layer0 real routes + 合成均匀/集中负载（纯 correctness/边界）；256 experts。
- **评价指标**：GPU event kernel-only median/P95（小 M launch噪声需多轮/交错/V/置信区间）、rel L2、correctness、launch/config 说明；与 B1/B0 同 shape。
- **成功判据**：B2 或 B3 至少一个 small-M shape median ≤ B1 W8A8（目标 ≥1.05x）且正确性通过、跨轮可复现；若仅与 B1 持平或更慢，则不能宣称 W4A8 速度收益，但可记录 weight/精度 Pareto。
- **失败判据**：small-M launch floor/解码开销无法回收，B2/B3 仍慢于 B1；或只对不真实合成负载有效；停止该分支。
- **预计 GPU 资源需求**：1×C550 64GiB，权重/workspace <2GB；约 45–90 分钟（小 M worker 多、每 shape 快速）。

### H5 — Mixed/Fixed G32 的 packed decode + scale 表示/共享内存路径优化（新假设，快速止损）

- **实验目的**：E4/E5 已测 decode/scale 成本（V2 SWAR 1117.6GB/s；D10 full mixed 878.8；sdot4 scale predecode仅1–4%），但当前 grouped kernel（E7/E9A）尚未系统测试“packed B 保留在 shared + register SWAR decode 后直接 MMA，避免展开写回 shared int8；BF16/FP16 predecoded scale 在 grouped 下是否超过旧 sdot4 的1–4%上界”，验证新假设而非重复旧实验。
- **唯一变化的变量**：B3 Mixed G32 的 packed-B 加载/解码落点与 scale 表示（raw E4M3 vs predecoded BF16/FP16；shared-expanded int8 vs packed shared + register decode），固定 B2 Fixed 和 B1 W8A8 同 harness 对照、固定权重/Activation/metadata。
- **对照组**：B1 W8A8 同 shape（目标下限）；B2 Fixed INT4 G32；当前 B3 raw sdot4 作为旧基线。**先做 M8/M32 小规模判定，不做全 M 扫描。**
- **实验 Shape**：W13 W13 K=2048,N=1024 / W2 K=512,N=2048，M=8,32,128；Layer0 real routes；256 experts。
- **评价指标**：GPU event kernel-only median/P95；正确性 rel L2 vs exact quant reference；scale/metadata bytes（predecoded +1B/block 的存储代价）；是否把 B3/B2 相对 B1 的差距缩短≥10% 或达到 B1。
- **成功判据**：新 grouped path 相对旧 B3 至少 10% 稳定提升，或 B3 在至少一个 shape ≤ B1 W8A8（≥1.05x），且 correctness 通过；注意旧 E5 sdot4 predecode收益只有1–4%，因此若 grouped 下仍<5%应判定假设失败。
- **失败判据**：收益 <5%（与旧知识一致）或正确性/存储代价不可接受；立即止损，不重复旧 LUT/register / scale staging 失败项。
- **预计 GPU 资源需求**：1×C550 64GiB，权重/workspace <2GB；约 1–2 小时（按先小后大的 gate）。

## 执行顺序/门禁建议

1. 审核通过后先跑 **H1**；只有 H1 产出 clean B0/B1/B2/B3 single-op 数据，后续任何“超过 W8A8”声明才有效。
2. 按 H2 → H3 → H4 → H5；每项先 correctness gate（M8/M32，真实256 expert bank、非法/空/边界专家），再计时；出现 Xnack/IllegalAddress/NaN 立即停止全部 GPU 并保留日志。
3. 每项结果必须保留原始逐轮 CSV、源码/二进制 hash、环境快照、命令、正确性和失败记录；不要把旧 E_ALLOC=128、旧 Stage5 Down、L3 full pipeline 或旧环境数字混入 L2 结论。
4. 预期总 GPU 时间（若全部执行且无异常）：约 5–10 小时；可按门禁提前止损；单卡 C550 即可，不需要多卡或完整模型。

## 不重复的既有失败方向（执行前检查）

- 不做旧 E_ALLOC=128 路由/旧 -1 padding Down 调用；不做 dynamic LUT/register LUT V5/all-M persistent/纯 constant LUT；不再单独重复 S5/S6/S9 scale 预取/LDS staging；不再做全 expert load hybrid 作为大 M 主方案（除非与新 tile 统一 launch 假设绑定）；不把 G16 accuracy 当 G16 kernel latency；不把 L3 full pipeline 2.07x 作为 L2 加速结论。
