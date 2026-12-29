"""CPU reference GEMM tests: block-wise kernel math vs naive dequantized math."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference import (  # noqa: E402
    cosine_similarity,
    dequantize_fixed_int4_g32,
    dequantize_mixed_g32,
    gemm_fixed_int4_reference,
    gemm_groupwise_reference,
    gemm_mixed_reference,
    gemm_w8a8_reference,
    max_abs_diff,
    quant_snr_db,
    quantize_activation_int8_symmetric,
    quantize_fixed_int4_g32,
    quantize_mixed_g32,
    quantize_weight_int8_per_channel,
    rel_l2_percent,
)


def _matmul(A, B):
    M = len(A)
    N = len(B)
    K = len(B[0]) if N else 0
    out = [[0.0] * N for _ in range(M)]
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += float(A[m][k]) * float(B[n][k])
            out[m][n] = s
    return out


def _dequant_act(qx, sx):
    return [[v * sx[m] for v in row] for m, row in enumerate(qx)]


class TestGemms(unittest.TestCase):
    def setUp(self):
        self.N = 4
        self.K = 64
        self.M = 3
        self.W = [
            [
                (0.75 * math.sin(0.21 * (n + 1) * (k + 1)) + 0.05 * ((k // 32) - 1))
                for k in range(self.K)
            ]
            for n in range(self.N)
        ]
        self.X = [
            [
                0.8 * math.cos(0.17 * (m + 1) * (k + 1)) + 0.02 * m
                for k in range(self.K)
            ]
            for m in range(self.M)
        ]

    def test_groupwise_matches_naive(self):
        G = 32
        qa = [[(i + j) % 9 - 4 for j in range(self.K)] for i in range(self.M)]
        sx = [0.01 * (m + 1) for m in range(self.M)]
        qb = [[((i * 3 + j) % 7) - 3 for j in range(self.K)] for i in range(self.N)]
        bscale = [[0.1 * (b + 1) * (n + 1) for b in range(self.K // G)] for n in range(self.N)]
        Y = gemm_groupwise_reference(qa, sx, qb, bscale, G)
        # naive: dequantize activation and weights then matmul
        A = _dequant_act(qa, sx)
        B = [[qb[n][k] * bscale[n][k // G] for k in range(self.K)] for n in range(self.N)]
        Yn = _matmul(A, B)
        self.assertLess(max_abs_diff(Y, Yn), 1e-4)

    def test_w8a8_reference(self):
        qw, sw = quantize_weight_int8_per_channel(self.W)
        Y, qx, sx = gemm_w8a8_reference(self.X, qw, sw)
        A = _dequant_act(qx, sx)
        B = [[qw[n][k] * sw[n] for k in range(self.K)] for n in range(self.N)]
        Yn = _matmul(A, B)
        # reference multiplies per whole-K integer dot; naive is float multiply
        ref = [[0.0] * self.N for _ in range(self.M)]
        for m in range(self.M):
            for n in range(self.N):
                s = sum(qx[m][k] * qw[n][k] for k in range(self.K))
                ref[m][n] = float(s) * sx[m] * sw[n]
        self.assertEqual(Y, ref)
        self.assertLess(max_abs_diff(Y, Yn), 1e-4)
        self.assertTrue(all(math.isfinite(v) for row in Y for v in row))

    def test_fixed_int4_reference(self):
        p = quantize_fixed_int4_g32(self.W, 32)
        Y, qx, sx, qw, bscales = gemm_fixed_int4_reference(self.X, p)
        A = _dequant_act(qx, sx)
        B = dequantize_fixed_int4_g32(p)
        Yn = _matmul(A, B)
        self.assertLess(max_abs_diff(Y, Yn), 1e-4)
        self.assertTrue(all(math.isfinite(v) for row in Y for v in row))

    def test_mixed_reference(self):
        p = quantize_mixed_g32(self.W, 32)
        Y, qx, sx, qw, bscales, tags = gemm_mixed_reference(self.X, p)
        A = _dequant_act(qx, sx)
        B = dequantize_mixed_g32(p)
        Yn = _matmul(A, B)
        self.assertLess(max_abs_diff(Y, Yn), 1e-4)
        self.assertTrue(all(math.isfinite(v) for row in Y for v in row))
        # metrics sanity
        self.assertAlmostEqual(cosine_similarity(Y, Yn), 1.0, places=10)
        self.assertAlmostEqual(rel_l2_percent(Y, Yn), 0.0, places=6)
        self.assertLess(max_abs_diff(Y, Yn), 1e-4)
        self.assertGreater(quant_snr_db(Y, Yn), 120.0)


if __name__ == "__main__":
    unittest.main()
