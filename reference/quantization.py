"""Quantization and packed-weight decode references for W8A8 / Fixed INT4 / Mixed.

All matrix operations use plain Python lists [N][K] of floats or ints so that
the reference has no third-party dependency and runs anywhere.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .formats import (
    E4M3_TABLE,
    FIVE_CANDIDATES,
    e2m1_round_code,
    e4m3fn_nearest_code,
    unified_lut_value,
)


def _amax(values: Sequence[float]) -> float:
    m = 0.0
    for v in values:
        a = abs(float(v))
        if a > m:
            m = a
    return m


def _round_even(x: float) -> int:
    # Python round() implements round-half-to-even for floats.
    return int(round(x))


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def quantize_activation_int8_symmetric(X: Sequence[Sequence[float]]):
    """Per-row symmetric INT8 activation quantization (amax/127, RNE, clamp)."""
    Q: List[List[int]] = []
    S: List[float] = []
    for row in X:
        amax = _amax(row)
        scale = amax / 127.0
        if scale > 0.0:
            q = [_clamp(_round_even(float(x) / scale), -127, 127) for x in row]
        else:
            q = [0] * len(row)
        Q.append(q)
        S.append(scale)
    return Q, S


def quantize_weight_int8_per_channel(W: Sequence[Sequence[float]]):
    """Per-output-channel symmetric INT8 weight quantization [N,K]."""
    Q: List[List[int]] = []
    S: List[float] = []
    for row in W:
        amax = _amax(row)
        scale = amax / 127.0
        if scale > 0.0:
            q = [_clamp(_round_even(float(x) / scale), -127, 127) for x in row]
        else:
            q = [0] * len(row)
        Q.append(q)
        S.append(scale)
    return Q, S


def pack_nibbles(codes: Sequence[int]) -> bytes:
    """Pack uint4 codes (len must be even): low nibble even, high nibble odd."""
    if len(codes) % 2 != 0:
        raise ValueError("nibble count must be even")
    out = bytearray(len(codes) // 2)
    for i in range(0, len(codes), 2):
        lo = int(codes[i]) & 0x0F
        hi = int(codes[i + 1]) & 0x0F
        out[i // 2] = lo | (hi << 4)
    return bytes(out)


def unpack_nibbles(data: bytes) -> List[int]:
    out: List[int] = []
    for byte in data:
        out.append(byte & 0x0F)
        out.append((byte >> 4) & 0x0F)
    return out


def _encode_format_block(
    block: Sequence[float],
    matrix_amax: float,
    fmt: str,
    candidates: Sequence[float],
) -> Tuple[float, List[int], int, List[float]]:
    """Find best E4M3 block scale for one block under one format.

    Returns (sse, codes, e4m3_code, dequant_values).
    """
    K = len(block)
    if matrix_amax == 0.0 or K == 0:
        return 0.0, [0] * K, 0, [0.0] * K
    amax_b = _amax(block)
    qmax = 7.0 if fmt == "int4" else 6.0
    g = matrix_amax / (448.0 * qmax)
    denom = g * qmax  # == matrix_amax / 448
    best = None
    for r in candidates:
        ratio = (r * amax_b) / denom if denom > 0.0 else 0.0
        scode = e4m3fn_nearest_code(ratio)
        e4 = E4M3_TABLE[scode]
        scale = g * e4
        if scale <= 0.0:
            vals = [0.0] * K
            codes = [0] * K
        elif fmt == "int4":
            vals = []
            codes = []
            for x in block:
                q = _clamp(_round_even(float(x) / scale), -8, 7)
                vals.append(q * scale)
                codes.append(q & 0x0F)
        else:
            vals = []
            codes = []
            for x in block:
                val, code = e2m1_round_code(float(x) / scale)
                vals.append(val * scale)
                codes.append(code & 0x0F)
        sse = 0.0
        for v, x in zip(vals, block):
            d = v - float(x)
            sse += d * d
        if best is None or sse < best[0]:
            best = (sse, codes, scode, vals)
    return best


def quantize_fixed_int4_g32(
    W: Sequence[Sequence[float]],
    G: int = 32,
    candidates: Sequence[float] = FIVE_CANDIDATES,
) -> Dict[str, object]:
    """Fixed signed INT4 G32 weight quantization into packed device layout.

    Returns dict with:
      data:   [N] rows of packed bytes (K//2 bytes each)
      scales: [N] rows of uint8 scale bytes (K//G each, tag bit7=0)
      amax:   float matrix-level amax (one per expert/projection)
      G, format
    """
    N = len(W)
    K = len(W[0]) if N else 0
    if K % G != 0:
        raise ValueError(f"K={K} not divisible by G={G}")
    matrix_amax = _amax([v for row in W for v in row])
    data_rows: List[bytes] = []
    scale_rows: List[bytes] = []
    for row in W:
        codes_all: List[int] = []
        scodes: List[int] = []
        for b in range(K // G):
            block = row[b * G : (b + 1) * G]
            _, codes, scode, _ = _encode_format_block(block, matrix_amax, "int4", candidates)
            codes_all.extend(codes)
            scodes.append(scode & 0x7F)  # tag 0
        data_rows.append(pack_nibbles(codes_all))
        scale_rows.append(bytes(scodes))
    return {
        "data": data_rows,
        "scales": scale_rows,
        "amax": matrix_amax,
        "G": G,
        "format": "fixed_int4_g32",
    }


def quantize_mixed_g32(
    W: Sequence[Sequence[float]],
    G: int = 32,
    candidates: Sequence[float] = FIVE_CANDIDATES,
) -> Dict[str, object]:
    """Mixed INT4/E2M1 G32 weight quantization into packed device layout."""
    N = len(W)
    K = len(W[0]) if N else 0
    if K % G != 0:
        raise ValueError(f"K={K} not divisible by G={G}")
    matrix_amax = _amax([v for row in W for v in row])
    data_rows: List[bytes] = []
    scale_rows: List[bytes] = []
    fp4_mask: List[List[bool]] = []
    for row in W:
        codes_all: List[int] = []
        scodes: List[int] = []
        mask_row: List[bool] = []
        for b in range(K // G):
            block = row[b * G : (b + 1) * G]
            sse_i, codes_i, scode_i, _ = _encode_format_block(block, matrix_amax, "int4", candidates)
            sse_f, codes_f, scode_f, _ = _encode_format_block(block, matrix_amax, "e2m1", candidates)
            use_fp4 = sse_f < sse_i
            codes_all.extend(codes_f if use_fp4 else codes_i)
            scode = scode_f if use_fp4 else scode_i
            scodes.append(((1 if use_fp4 else 0) << 7) | (scode & 0x7F))
            mask_row.append(use_fp4)
        data_rows.append(pack_nibbles(codes_all))
        scale_rows.append(bytes(scodes))
        fp4_mask.append(mask_row)
    return {
        "data": data_rows,
        "scales": scale_rows,
        "amax": matrix_amax,
        "G": G,
        "format": "mixed_g32",
        "fp4_mask": fp4_mask,
    }


def decode_fixed_int4_g32(
    data_rows: Sequence[bytes],
    scale_rows: Sequence[bytes],
    amax: float,
    G: int = 32,
):
    """Decode packed Fixed INT4 G32 -> (int8 code matrix, effective block scales)."""
    gi = float(amax) / (448.0 * 7.0)
    Q: List[List[int]] = []
    S: List[List[float]] = []
    ng = len(scale_rows[0]) if scale_rows else 0
    for r, row_data in enumerate(data_rows):
        nibbles = unpack_nibbles(row_data)
        qrow: List[int] = []
        for code in nibbles:
            qrow.append(code - 16 if (code & 8) else code)
        Q.append(qrow)
        sc = scale_rows[r]
        if len(sc) != ng:
            raise ValueError("inconsistent scale row length")
        S.append([gi * E4M3_TABLE[int(byte) & 0x7F] for byte in sc])
    return Q, S


def decode_mixed_g32(
    data_rows: Sequence[bytes],
    scale_rows: Sequence[bytes],
    amax: float,
    G: int = 32,
):
    """Decode packed Mixed G32 -> (unified int8 matrix, effective scales, tags)."""
    gi = float(amax) / (448.0 * 7.0)
    gf = float(amax) / (448.0 * 6.0)
    Q: List[List[int]] = []
    S: List[List[float]] = []
    T: List[List[int]] = []
    for r, row_data in enumerate(data_rows):
        codes = unpack_nibbles(row_data)
        sc = scale_rows[r]
        qrow: List[int] = []
        srow: List[float] = []
        trow: List[int] = []
        for b, byte in enumerate(sc):
            tag = (int(byte) >> 7) & 1
            e4 = E4M3_TABLE[int(byte) & 0x7F]
            eff = (gf * e4 * 0.5) if tag else (gi * e4)
            srow.append(eff)
            trow.append(tag)
            block_codes = codes[b * G : (b + 1) * G]
            for code in block_codes:
                qrow.append(unified_lut_value((tag << 4) | code))
        Q.append(qrow)
        S.append(srow)
        T.append(trow)
    return Q, S, T


def dequantize_fixed_int4_g32(packed: Dict[str, object]) -> List[List[float]]:
    G = int(packed["G"])
    Q, S = decode_fixed_int4_g32(packed["data"], packed["scales"], float(packed["amax"]), G)
    return [[q * S[n][k // G] for k, q in enumerate(row)] for n, row in enumerate(Q)]


def dequantize_mixed_g32(packed: Dict[str, object]) -> List[List[float]]:
    G = int(packed["G"])
    Q, S, _ = decode_mixed_g32(packed["data"], packed["scales"], float(packed["amax"]), G)
    return [[q * S[n][k // G] for k, q in enumerate(row)] for n, row in enumerate(Q)]
