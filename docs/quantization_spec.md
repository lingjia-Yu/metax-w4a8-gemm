# Quantization Specification (L1 → L2 ABI)

This document pins the numeric formats and packed layouts accepted by the L2
kernels. Implementation reference: `reference/quantization.py` and
`reference/formats.py`; device helper: `kernels/common/mixed_encoding.cuh`.
All quantization groups are contiguous along K within each output channel N.

## Common primitives

### INT8 row/channel symmetric quantization

- Activation: per token row (or per assignment row) `scale = amax/127`.
  Quantized code `q = clamp(round(x/scale), -127, 127)`, round-to-nearest-even,
  zero-safe (`scale==0` → all zeros). Matches native `quant_act_i8` and PyTorch
  `quantize_activation_symmetric`.
- W8A8 weight: per output channel (row) `scale = row_amax/127`, int8 codes
  `[E,N,K]`, scale fp32 `[E,N]`.

### E4M3FN scale decode (non-negative 7-bit code)

```
code = c & 0x7F; exp = c >> 3; mant = c & 7
if c == 127: defensive 0 in device helper (encoder never emits NaN)
if exp == 0: value = mant * 2^-9
else:        value = (8 + mant) * 2^(exp - 10)   # max finite code 126 = 448
```

Nearest code selection in reference: scan codes 0..126, nearest value; ties to
even code parity. Python quantizer uses `torch.float8_e4m3fn` when available;
the reference implementation mirrors it deterministically.

### E2M1 and unified INT8 LUT

E2M1 representable magnitudes: `[0, 0.5, 1, 1.5, 2, 3, 4, 6]` (4-bit code,
bit3=sign, bits2:0 magnitude index; nearest with midpoint ties to even magnitude
code 0.75→1.0, 1.75→2.0, 3.5→4.0).

For INT8 dot-product hardware the Mixed format uses a unified INT8 LUT:
- tag 0: sign-extended INT4, code 0..15 → 0..7, -8..-1;
- tag 1: E2M1 magnitude × 2 with sign:
  code magnitudes `[0,1,2,3,4,6,8,12]` (i.e. real E2M1 × 2).
  The effective block scale is multiplied by `0.5` to compensate, so the
  reconstructed weight equals real E2M1 value × block scale.

`UNIFIED_LUT` is in `reference/formats.py`; `mixed_encoding.cuh` has
`unified_lut_value`, `e4m3_decode`, `unpack_int4x8_swar`.

## Fixed Signed INT4 G32 (B2)

- Group size G=32; K=2048 → ng=64 blocks/row, K=512 → ng=16.
- One matrix-level FP32 `amax` per expert/projection (not per row):
  `gi = amax / (448 * 7)`.
- Per block:
  - block amax `amax_b = max |w|` over 32 elements;
  - five scale candidates `r ∈ {1.0, 0.9375, 0.875, 0.8125, 0.75}`;
  - candidate ratio `= r * amax_b / (gi * 7)` where `gi*7 = amax/448`, so the
    candidate E4M3 code approximates `448 * r * amax_b / amax` clamped to finite
    E4M3 (identical formula for E2M1 with `gf*6 = amax/448`);
  - `scale = gi * e4m3(code)`;
  - quantize `round(w/scale)` clamped to `[-8, 7]` (qmin=-8, qmax=7 used by
    validated L1/E4/E7 quantizer), choose candidate minimizing block SSE.
- Packed layout:
  - `data` uint8 `[E,N,K/2]`: block 32 weights = 16 bytes; byte low nibble =
    even weight code, high nibble = odd weight code;
  - `scales` uint8 `[E,N,K/32]`: bit7 = 0 (fixed tag), bits6:0 = E4M3 code;
  - `amax` float32 `[E]`.
- Storage: 17 bytes per 32 weights = 4.25 bpw + matrix amax.

## Mixed INT4/E2M1 G32 (B3)

- Same packed data/scale geometry as Fixed G32, but per-block format tag bit7:
  0 = INT4, 1 = E2M1.
- Matrix-level amax shared: `gi = amax/(448*7)`, `gf = amax/(448*6)`.
- For each G32 block, run the five-candidate E4M3 search for INT4 and for E2M1
  separately, compare block SSE of reconstructed floats, select lower-SSE format.
  (Mixed G32 beats Fixed G32 on 960/960 tested matrices on average, but G32
  error is still worse on average than Fixed INT4 G16.)
- Effective block scale used by kernel:
  - tag 0: `gi * e4m3(code)`;
  - tag 1: `gf * e4m3(code) * 0.5` (unified INT8 code holds E2M1 magnitude×2).
- `amax` float32 `[E]`; G=32 hardcoded in current grouped kernel.
- G16 (`8 data + 1 scale bytes`, 9 B/block) exists only for historical
  accuracy/packing; **no current grouped G16 kernel**.

## Packed formats summary for Layer0 (E=256)

Exact on-disk `.pt` sizes from `results/historical/mixed_storage_inspect.json`
(container overhead included; not pure hardware entropy):

| Format | gate bytes | up bytes | down bytes | total 3 projections |
|---|---:|---:|---:|---:|
| W8A8 | 268,961,717 | 268,961,637 | 270,534,581 | 808,457,935 |
| Fixed INT4 G32 | 142,612,045 | 142,612,027 | 142,612,045 | 427,836,117 |
| Mixed G32 | 142,612,000 | 142,611,982 | 142,612,000 | 427,835,982 |
| Mixed G16 (no kernel) | 151,000,608 | 151,000,590 | 151,000,608 | 453,001,806 |

## Quantization accuracy references (L1)

From `issue89_l1_quant_inventory_20261229/inventory_checklist.md` and
`results/historical/aggregate_accuracy_summary.csv`:

- Weight QDQ on 960 matrices: Row INT8 mean 0.9514%; E2M1 G32 9.5526%;
  INT4 G32 9.1712%; Mixed G32 8.4920%; Mixed G16 7.3782%; Fixed INT4 G16 8.0421%.
- Mixed G32 vs Fixed INT4 G32: 960/960 wins, mean improvement 0.6792 pp; but
  Mixed G32 average loses to Fixed INT4 G16 (wins only 3/960).
- G64/G128: INT4 vs E2M1 mean reverses (G128 E2M1 10.5762% vs INT4 10.9281%).
- E7 7-layer activation replay vs BF16 gold (weighted routed rel L2):
  W8A8 2.102% (layer 1.890–3.722%, worst L7); Mixed G16 5.438%;
  Mixed G32 5.946% (worst layer 12.04%); Fixed INT4 G32 8.884% (worst layer
  12.88%); worst expert Mixed ~15–21%.
- Activation-aware (recollected fixed data, G32):
  Mixed-act W4A16 Full/MoE 10.5660/5.6976%; W4A8 adds approx +0.1–0.4 pp
  (e.g. G32 Mixed W4A8 MoE 5.9459%; fixed activation variants in L1 inventory).

These are quantization algorithm errors; they are distinct from kernel
implementation error (expected ~0 for custom exact quantized reference, limited
by fp32/bf16 rounding).

## Reference validation

`reference/quantization.py` reproduces the E7 `reference.py` packed bytes and
amax byte-for-byte on matched test matrices (verified in handoff session).
`kernels/common/mixed_encoding.cuh` is the device-side source of truth; keep
reference and device helpers in sync when changing ABI.
