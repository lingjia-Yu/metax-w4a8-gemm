# CPU Reference Implementation

Pure Python standard library only; deterministic and small-scale.

- `formats.py`: E4M3FN decode/nearest code, E2M1 rounding, unified INT8 LUT.
- `quantization.py`: per-row activation INT8; per-channel W8A8 weight; Fixed
  INT4 G32 and Mixed G32 quantization/packing/decode/dequant.
- `gemm.py`: W8A8, Fixed, Mixed and generic group-wise GEMM references
  (integer block dot + FP32 scaling).
- `metrics.py`: rel L2 percent, max abs, cosine, SNR.

These implement the validated Issue #89 encoding ABI described in
`../docs/quantization_spec.md`. Packed bytes for Fixed/Mixed matched E7
`reference.py` exactly on the handoff cross-check matrix.

Run CPU tests: `../run_tests.sh` (hides GPUs for the process tree).
No GPU kernel validation is provided by this directory.
