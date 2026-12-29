"""CPU unit tests for numeric formats, packing, quantization and decode."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference import (  # noqa: E402
    E2M1_TABLE,
    E4M3_TABLE,
    UNIFIED_LUT,
    decode_fixed_int4_g32,
    decode_mixed_g32,
    dequantize_fixed_int4_g32,
    dequantize_mixed_g32,
    e4m3fn_decode,
    e4m3fn_nearest_code,
    pack_nibbles,
    quantize_activation_int8_symmetric,
    quantize_fixed_int4_g32,
    quantize_mixed_g32,
    quantize_weight_int8_per_channel,
    unpack_nibbles,
)


class TestFormats(unittest.TestCase):
    def test_e4m3_known_values(self):
        self.assertEqual(e4m3fn_decode(0), 0.0)
        self.assertAlmostEqual(e4m3fn_decode(1), 1.0 / 512.0)
        self.assertAlmostEqual(e4m3fn_decode(8), 1.0 / 64.0)
        self.assertAlmostEqual(E4M3_TABLE[126], 448.0)
        self.assertEqual(e4m3fn_decode(127), 0.0)  # defensive NaN->0 in device helper
        for code in range(127):
            val = E4M3_TABLE[code]
            self.assertTrue(math.isfinite(val))
            self.assertGreaterEqual(val, 0.0)

    def test_e4m3_nearest_code_roundtrip_exact(self):
        for code in range(127):
            val = E4M3_TABLE[code]
            got = e4m3fn_nearest_code(val)
            self.assertAlmostEqual(E4M3_TABLE[got], val, places=12)

    def test_e2m1_lut(self):
        self.assertEqual(E2M1_TABLE, (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        # tag0 is signed INT4
        self.assertEqual(UNIFIED_LUT[0], 0)
        self.assertEqual(UNIFIED_LUT[7], 7)
        self.assertEqual(UNIFIED_LUT[8], -8)
        self.assertEqual(UNIFIED_LUT[15], -1)
        # tag1 is E2M1 magnitude*2 with sign
        self.assertEqual(UNIFIED_LUT[0x10], 0)
        self.assertEqual(UNIFIED_LUT[0x15], 6)   # code 5 -> 3.0 * 2
        self.assertEqual(UNIFIED_LUT[0x17], 12)  # code 7 -> 6.0 * 2
        self.assertEqual(UNIFIED_LUT[0x1D], -6)

    def test_nibble_pack_unpack(self):
        codes = [i & 0xF for i in range(32)]
        packed = pack_nibbles(codes)
        self.assertEqual(len(packed), 16)
        self.assertEqual(unpack_nibbles(packed), codes)
        # low nibble even, high nibble odd
        self.assertEqual(packed[0] & 0xF, 0)
        self.assertEqual((packed[0] >> 4) & 0xF, 1)


class TestQuantization(unittest.TestCase):
    def _matrix(self, N=2, K=64, seed=0):
        vals = []
        for n in range(N):
            row = []
            for k in range(K):
                v = math.sin(0.37 * (n * K + k + 1) + 0.11 * seed)
                row.append(v * (0.5 + 0.25 * ((k // 32) % 3)))
            vals.append(row)
        return vals

    def test_activation_int8_symmetric(self):
        X = [[0.0, 0.5, -0.5, 0.25], [0, 0, 0, 0]]
        q, s = quantize_activation_int8_symmetric(X)
        self.assertAlmostEqual(s[0], 0.5 / 127.0)
        self.assertEqual(max(abs(v) for v in q[0]), 127)
        self.assertTrue(all(-127 <= v <= 127 for v in q[0]))
        self.assertEqual(s[1], 0.0)
        self.assertEqual(q[1], [0, 0, 0, 0])

    def test_weight_int8_per_channel(self):
        W = [[0.0, 1.0, -1.0], [2.0, -2.0, 1.0]]
        q, s = quantize_weight_int8_per_channel(W)
        self.assertAlmostEqual(s[0], 1.0 / 127.0)
        self.assertEqual(q[0], [0, 127, -127])
        self.assertAlmostEqual(s[1], 2.0 / 127.0)
        self.assertEqual(q[1][0], 127)
        self.assertEqual(q[1][1], -127)

    def test_fixed_int4_g32_roundtrip(self):
        W = self._matrix()
        packed = quantize_fixed_int4_g32(W, 32)
        self.assertEqual(len(packed["data"]), 2)
        self.assertEqual(len(packed["data"][0]), 32)
        self.assertEqual(len(packed["scales"][0]), 2)
        self.assertTrue(all(b < 128 for b in packed["scales"][0]))  # tag bit 0
        Q, S = decode_fixed_int4_g32(
            packed["data"], packed["scales"], packed["amax"], 32
        )
        self.assertEqual(len(Q), 2)
        self.assertEqual(len(Q[0]), 64)
        self.assertTrue(all(-8 <= v <= 7 for v in Q[0]))
        self.assertEqual(len(S[0]), 2)
        self.assertTrue(all(v >= 0.0 for v in S[0]))
        D = dequantize_fixed_int4_g32(packed)
        self.assertEqual(len(D), 2)
        self.assertEqual(len(D[0]), 64)
        self.assertTrue(all(math.isfinite(v) for v in D[0]))

    def test_mixed_g32_roundtrip(self):
        W = self._matrix(seed=3)
        packed = quantize_mixed_g32(W, 32)
        self.assertEqual(packed["format"], "mixed_g32")
        Q, S, tags = decode_mixed_g32(
            packed["data"], packed["scales"], packed["amax"], 32
        )
        self.assertEqual(len(tags[0]), 2)
        self.assertEqual(len(S[0]), 2)
        for n in range(2):
            for b in range(2):
                self.assertEqual(tags[n][b], 1 if packed["fp4_mask"][n][b] else 0)
        self.assertTrue(all(-8 <= v <= 7 for v in Q[0]))
        # E2M1 unified values must be among {-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12}
        allowed_fp4 = {-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}
        for b in range(2):
            if tags[0][b] == 1:
                for v in Q[0][b * 32 : (b + 1) * 32]:
                    self.assertIn(v, allowed_fp4)
        D = dequantize_mixed_g32(packed)
        self.assertTrue(all(math.isfinite(v) for v in D[1]))

    def test_zero_matrix(self):
        W = [[0.0] * 64, [0.0] * 64]
        for fn in (quantize_fixed_int4_g32, quantize_mixed_g32):
            p = fn(W, 32)
            self.assertEqual(p["amax"], 0.0)
            D = dequantize_fixed_int4_g32(p) if fn is quantize_fixed_int4_g32 else dequantize_mixed_g32(p)
            self.assertTrue(all(v == 0.0 for row in D for v in row))


if __name__ == "__main__":
    unittest.main()
