# Tests

CPU unit tests (standard library only, GPU hidden by `../run_tests.sh`):
- `test_quantization.py`: E4M3/E2M1/LUT formats, packing, weight/activation
  quantization, Fixed/Mixed decode roundtrip, zero-matrix edge case.
- `test_gemm_reference.py`: group-wise GEMM ref vs naive dequant; W8A8/Fixed/Mixed
  reference consistency and metrics.
- `test_cpu_reference.py`: full CPU quantization -> GEMM reference flow and
  reconstruction error sanity.
- `test_gpu_correctness.py`: **GPU functional harness, not run during handoff**.
  Separates quantization reconstruction error from kernel implementation error
  vs exact quantized reference. Modes: `sample` (tiny fixture) and `real`
  (external Layer0 data).

Run:
```bash
./run_tests.sh                         # CPU only
python3 tests/test_gpu_correctness.py --mode sample --backends b1,b2,b3  # GPU
```

No GPU kernel is validated by the CPU tests; see `../HANDOFF.md`.
