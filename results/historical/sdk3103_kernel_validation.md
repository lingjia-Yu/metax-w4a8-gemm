# SDK 3.10.3 自研 Kernel 重验证

- 环境：`source /data/experiments/issue89_maca3103/setup_env.sh`；mxcc 1.0.0 (a4e493749b)，MACA3.10.3.5，Torch2.13.0+metax3.10.3.3。独立源码副本 `src/c550_3103`（E7分组/W13/MoE ops）与 `src/c550_3103_coopt`（decode/SWAR/codebook/grouped_w8 等）；原目录未修改。
- 编译：14 个独立 `.so`（E7 4 + coopt 10），全部 returncode=0；编译参数 `mxcc -x maca -O3 -std=c++17 -shared -fPIC -I<sdk>/include`；日志见 `logs/stage4_build.log`, `logs/stage4_coopt_build.log`, `compile_summary.csv`。
- 动态库依赖：仅依赖 MACA runtime/torch 环境；ctypes 加载成功；无新ABI错误。
- 正确性：coopt `correctness_full.py` **4172/4172 PASS**（fused fp32 1920、bf16 1920、w8a8 320、grouped 12；含 M=1..128、MTILE 1/2/4/8/16、Gate/Up/W13/W2、G16/G32、专家ID 0/127/128/255、非法专家保护、空专家/tail/不均匀routing、动态变化等）；E7 `test_grouping.py`/`test_w13.py`/`test_pipeline_e7.py`/`stage_verify_kernels.py` 全部 PASS（TOTAL FAILS 0），含 E_ALLOC=256、expert255、空/非法/tail/不均匀、Graph动态输入一致等。
- SDK升级差异：未观察到行为差异/数值失败；旧MACA3.9结果由E_ALLOC=128越界问题需以本轮E_ALLOC=256/guard重新验证；本轮独立重验通过。
- 限制：本阶段只完成编译+正确性；Stage5性能对比因官方Down测试参数错误触发GPU Xnack/IllegalAddress后按资源保护规则停止GPU实验（见failure_log.md），未获得完整SDK3103性能表。
