"""CPU reference implementation for the Issue #89 W4A8/W8A8 GEMM kit.

Pure Python standard library only. All routines are deterministic and intended
for small-scale CPU validation / golden reference generation, not performance.
"""

from .formats import (
    E2M1_TABLE,
    E4M3_TABLE,
    FIVE_CANDIDATES,
    UNIFIED_LUT,
    e4m3fn_decode,
    e4m3fn_nearest_code,
    e2m1_round_code,
    unified_lut_value,
)
from .quantization import (
    quantize_activation_int8_symmetric,
    quantize_weight_int8_per_channel,
    quantize_fixed_int4_g32,
    quantize_mixed_g32,
    decode_fixed_int4_g32,
    decode_mixed_g32,
    dequantize_fixed_int4_g32,
    dequantize_mixed_g32,
    pack_nibbles,
    unpack_nibbles,
)
from .gemm import (
    gemm_groupwise_reference,
    gemm_w8a8_quantized_reference,
    gemm_w8a8_reference,
    gemm_fixed_int4_reference,
    gemm_fixed_int4_quantized_reference,
    gemm_mixed_reference,
    gemm_mixed_quantized_reference,
)
from .metrics import rel_l2_percent, max_abs_diff, cosine_similarity, quant_snr_db

__all__ = [
    "E2M1_TABLE",
    "E4M3_TABLE",
    "FIVE_CANDIDATES",
    "UNIFIED_LUT",
    "e4m3fn_decode",
    "e4m3fn_nearest_code",
    "e2m1_round_code",
    "unified_lut_value",
    "quantize_activation_int8_symmetric",
    "quantize_weight_int8_per_channel",
    "quantize_fixed_int4_g32",
    "quantize_mixed_g32",
    "decode_fixed_int4_g32",
    "decode_mixed_g32",
    "dequantize_fixed_int4_g32",
    "dequantize_mixed_g32",
    "pack_nibbles",
    "unpack_nibbles",
    "gemm_groupwise_reference",
    "gemm_w8a8_quantized_reference",
    "gemm_w8a8_reference",
    "gemm_fixed_int4_reference",
    "gemm_fixed_int4_quantized_reference",
    "gemm_mixed_reference",
    "gemm_mixed_quantized_reference",
    "rel_l2_percent",
    "max_abs_diff",
    "cosine_similarity",
    "quant_snr_db",
]
