"""Group-wise GEMM reference implementations (integer dot + FP32 scaling).

The integer accumulation per block and the FP32 scale application mirror the
validated device kernels. Accumulation below uses Python float (double
precision) to keep the reference exact for small test matrices.
"""

from __future__ import annotations

from typing import List, Sequence

from .quantization import (
    decode_fixed_int4_g32,
    decode_mixed_g32,
    quantize_activation_int8_symmetric,
)


def gemm_groupwise_reference(
    qa: Sequence[Sequence[int]],
    sx: Sequence[float],
    qb: Sequence[Sequence[int]],
    block_scales: Sequence[Sequence[float]],
    G: int,
):
    """Y[m,n] = sum_b (sum_{k in block b} qa[m,k]*qb[n,k]) * sx[m] * scale[n,b]."""
    M = len(qa)
    N = len(qb)
    if N == 0:
        return [[] for _ in range(M)]
    K = len(qb[0])
    if K % G != 0:
        raise ValueError(f"K={K} not divisible by G={G}")
    ng = K // G
    Y = [[0.0] * N for _ in range(M)]
    for m in range(M):
        am = qa[m]
        sxa = float(sx[m])
        for n in range(N):
            bn = qb[n]
            sc = block_scales[n]
            if len(sc) != ng:
                raise ValueError("block scale count mismatch")
            acc = 0.0
            for b in range(ng):
                s = 0
                base = b * G
                for i in range(G):
                    s += am[base + i] * bn[base + i]
                acc += float(s) * sxa * float(sc[b])
            Y[m][n] = acc
    return Y


def gemm_w8a8_quantized_reference(
    qx: Sequence[Sequence[int]],
    sx: Sequence[float],
    weight_codes: Sequence[Sequence[int]],
    weight_scale: Sequence[float],
):
    """W8A8 reference for already-quantized per-row INT8 activations."""
    M = len(qx)
    N = len(weight_codes)
    if N == 0:
        return [[] for _ in range(M)]
    K = len(weight_codes[0])
    Y = [[0.0] * N for _ in range(M)]
    for m in range(M):
        am = qx[m]
        sxa = float(sx[m])
        for n in range(N):
            bn = weight_codes[n]
            s = 0
            for k in range(K):
                s += int(am[k]) * int(bn[k])
            Y[m][n] = float(s) * sxa * float(weight_scale[n])
    return Y


def gemm_w8a8_reference(
    X: Sequence[Sequence[float]],
    weight_codes: Sequence[Sequence[int]],
    weight_scale: Sequence[float],
):
    """W8A8 per-channel reference. X is FP32; activation quant is per-row INT8."""
    qx, sx = quantize_activation_int8_symmetric(X)
    Y = gemm_w8a8_quantized_reference(qx, sx, weight_codes, weight_scale)
    return Y, qx, sx


def gemm_fixed_int4_quantized_reference(
    qx: Sequence[Sequence[int]],
    sx: Sequence[float],
    packed: dict,
):
    G = int(packed["G"])
    qw, bscales = decode_fixed_int4_g32(
        packed["data"], packed["scales"], float(packed["amax"]), G
    )
    return gemm_groupwise_reference(qx, sx, qw, bscales, G)


def gemm_mixed_quantized_reference(
    qx: Sequence[Sequence[int]],
    sx: Sequence[float],
    packed: dict,
):
    G = int(packed["G"])
    qw, bscales, tags = decode_mixed_g32(
        packed["data"], packed["scales"], float(packed["amax"]), G
    )
    return gemm_groupwise_reference(qx, sx, qw, bscales, G)


def gemm_fixed_int4_reference(
    X: Sequence[Sequence[float]],
    packed: dict,
):
    """Fixed INT4 G32 W4A8 reference using the packed device dictionary."""
    G = int(packed["G"])
    qw, bscales = decode_fixed_int4_g32(
        packed["data"], packed["scales"], float(packed["amax"]), G
    )
    qx, sx = quantize_activation_int8_symmetric(X)
    Y = gemm_groupwise_reference(qx, sx, qw, bscales, G)
    return Y, qx, sx, qw, bscales


def gemm_mixed_reference(
    X: Sequence[Sequence[float]],
    packed: dict,
):
    """Mixed INT4/E2M1 G32 W4A8 reference using the packed device dictionary."""
    G = int(packed["G"])
    qw, bscales, tags = decode_mixed_g32(
        packed["data"], packed["scales"], float(packed["amax"]), G
    )
    qx, sx = quantize_activation_int8_symmetric(X)
    Y = gemm_groupwise_reference(qx, sx, qw, bscales, G)
    return Y, qx, sx, qw, bscales, tags
