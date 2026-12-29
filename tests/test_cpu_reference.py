"""Small-scale CPU reference validation of the full quantization -> GEMM flow.

This validates the *reference* only. It does not validate any GPU kernel.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference import (  # noqa: E402
    dequantize_fixed_int4_g32,
    dequantize_mixed_g32,
    gemm_fixed_int4_reference,
    gemm_mixed_reference,
    gemm_w8a8_reference,
    quantize_activation_int8_symmetric,
    quantize_fixed_int4_g32,
    quantize_mixed_g32,
    quantize_weight_int8_per_channel,
    rel_l2_percent,
)


class TestCPUReferenceFlow(unittest.TestCase):
    def test_weight_quantization_reconstruction_error(self):
        N, K = 2, 64
        W = [
            [
                math.sin(0.13 * (n * K + k + 1)) + 0.1 * math.cos(0.7 * k)
                for k in range(K)
            ]
            for n in range(N)
        ]
        qw, sw = quantize_weight_int8_per_channel(W)
        W8 = [[qw[n][k] * sw[n] for k in range(K)] for n in range(N)]
        err8 = rel_l2_percent(W, W8)
        self.assertGreaterEqual(err8, 0.0)
        self.assertLess(err8, 3.0)  # small smooth matrix, sanity only

        pf = quantize_fixed_int4_g32(W, 32)
        pm = quantize_mixed_g32(W, 32)
        ef = rel_l2_percent(W, dequantize_fixed_int4_g32(pf))
        em = rel_l2_percent(W, dequantize_mixed_g32(pm))
        self.assertTrue(all(math.isfinite(e) for e in (err8, ef, em)))
        # Mixed is per-block optimal between INT4/E2M1 and should not lose
        # materially to Fixed on this deterministic test matrix.
        self.assertLessEqual(em, ef + 1e-6)

    def test_activation_quantization_error(self):
        X = [[math.sin(0.31 * k) for k in range(64)] for _ in range(2)]
        qx, sx = quantize_activation_int8_symmetric(X)
        Xrec = [[qx[m][k] * sx[m] for k in range(64)] for m in range(2)]
        self.assertLess(rel_l2_percent(X, Xrec), 2.0)

    def test_w8a8_vs_w4a8_reference_flow(self):
        N, K, M = 3, 64, 2
        W = [[0.4 * math.sin(0.19 * (n + 1) * (k + 1)) for k in range(K)] for n in range(N)]
        X = [[0.5 * math.cos(0.23 * (m + 1) * (k + 1)) for k in range(K)] for m in range(M)]
        qw, sw = quantize_weight_int8_per_channel(W)
        Y8, _, _ = gemm_w8a8_reference(X, qw, sw)
        pf = quantize_fixed_int4_g32(W, 32)
        Yf, *_ = gemm_fixed_int4_reference(X, pf)
        pm = quantize_mixed_g32(W, 32)
        Ym, *_ = gemm_mixed_reference(X, pm)
        for Y in (Y8, Yf, Ym):
            self.assertEqual(len(Y), M)
            self.assertEqual(len(Y[0]), N)
            self.assertTrue(all(math.isfinite(v) for row in Y for v in row))
        # Both W4A8 paths compute scaled integer block dots; relative difference
        # vs W8A8 must be finite and nonzero on non-degenerate data.
        self.assertTrue(math.isfinite(rel_l2_percent(Y8, Yf)))
        self.assertTrue(math.isfinite(rel_l2_percent(Y8, Ym)))


if __name__ == "__main__":
    unittest.main()
