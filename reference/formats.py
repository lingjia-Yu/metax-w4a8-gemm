"""Numeric format primitives matching the validated Issue #89 encoding ABI.

Encoding ABI summary (see docs/quantization_spec.md):
  - packed data byte: low nibble = even weight code, high nibble = odd weight code
  - encoded scale byte: bit7 = format tag (0 INT4, 1 E2M1), bits6..0 = E4M3FN code
  - unified INT8 LUT: tag0 -> sign-extended INT4 [-8..7];
                       tag1 -> E2M1 magnitude * 2 with sign
  - matrix-level FP32 amax: gi = amax/(448*7), gf = amax/(448*6)
"""

from __future__ import annotations

from typing import Tuple

FIVE_CANDIDATES: Tuple[float, ...] = (1.0, 0.9375, 0.875, 0.8125, 0.75)

# E2M1 representable magnitudes and mid-point bounds used by the validated
# round-to-nearest-even encoder.
E2M1_TABLE: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_BOUNDS: Tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Unified INT8 code magnitude for E2M1 (magnitude * 2).
E2M1_MAG_INT: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12)


def e4m3fn_decode(code: int) -> float:
    """Decode a 7-bit non-negative E4M3FN scale code to float."""
    code &= 0x7F
    if code == 127:
        # NaN is forbidden by the encoder; match the device helper defensively.
        return 0.0
    exp = code >> 3
    mant = code & 7
    if exp == 0:
        return mant * (2.0 ** -9)
    return (8 + mant) * (2.0 ** (exp - 10))


E4M3_TABLE: Tuple[float, ...] = tuple(e4m3fn_decode(c) for c in range(128))


def e4m3fn_nearest_code(value: float) -> int:
    """Nearest finite non-negative E4M3FN code (ties to even code parity)."""
    if value <= 0.0:
        return 0
    best_c = 0
    best_d = abs(value - 0.0)
    for c in range(1, 127):
        d = abs(value - E4M3_TABLE[c])
        if d < best_d or (d == best_d and (c & 1) == 0):
            best_c, best_d = c, d
    return best_c


def e2m1_round_code(value: float) -> Tuple[float, int]:
    """Round scalar to E2M1; return (signed real value, 4-bit code)."""
    neg = value < 0
    a = abs(value)
    idx = 0
    while idx < len(E2M1_BOUNDS) and a > E2M1_BOUNDS[idx]:
        idx += 1
    # Exact midpoint ties choose the even magnitude code.
    if a in (0.75, 1.75, 3.5):
        idx += 1
    idx = min(idx, 7)
    mag = E2M1_TABLE[idx]
    val = -mag if neg else mag
    code = (idx & 7) | (8 if neg else 0)
    return val, code


def unified_lut_value(index: int) -> int:
    """Unified INT8 LUT value for index = (tag << 4) | code4."""
    tag = (index >> 4) & 1
    code = index & 0x0F
    if tag == 0:
        return code - 16 if (code & 8) else code
    mag = E2M1_MAG_INT[code & 7]
    return -mag if (code & 8) else mag


UNIFIED_LUT: Tuple[int, ...] = tuple(unified_lut_value(i) for i in range(32))
