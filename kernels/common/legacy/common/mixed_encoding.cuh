// Host/device reference primitives for Issue #89 Mixed INT4/FP4 weights.
// Encoding ABI:
//   block G32: 16 data bytes + 1 encoded scale byte = 17 bytes
//   block G16:  8 data bytes + 1 encoded scale byte =  9 bytes
//   data byte: low nibble = even weight code, high nibble = odd weight code
//   encoded scale: bit7 = format tag (0 INT4, 1 E2M1), bits6..0 = E4M3FN code
//   unified INT8 LUT: tag0 -> sign-extended INT4; tag1 -> E2M1 magnitude*2
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__MACA_ARCH__) || defined(__CUDACC__)
  #define ME_HD __host__ __device__ __forceinline__
  #define ME_DEVICE_BUILD 1
#else
  #define ME_HD inline
  #define ME_DEVICE_BUILD 0
#endif

namespace mixed_enc {

// E2M1 absolute magnitudes times 2, packed 4 bits each into a 64-bit word.
constexpr uint64_t kFp4MagLut =
    (0ULL << 0) | (1ULL << 4) | (2ULL << 8) | (3ULL << 12) |
    (4ULL << 16) | (6ULL << 20) | (8ULL << 24) | (12ULL << 28);

ME_HD float bits_to_float(uint32_t u) {
#if ME_DEVICE_BUILD
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

ME_HD uint32_t float_to_bits(float f) {
#if ME_DEVICE_BUILD
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
#endif
}

// E4M3FN decode for non-negative scale codes (bit7 must already be masked off).
ME_HD float e4m3_decode(uint8_t code) {
  const int c = static_cast<int>(code & 0x7Fu);
  const int exp = c >> 3;
  const int mant = c & 7;
  if (c == 127) return 0.0f;  // NaN is forbidden by encoder; defensive 0
  if (exp == 0) {
    return static_cast<float>(mant) * (1.0f / 512.0f);
  }
  const uint32_t u =
      (static_cast<uint32_t>(exp + 120) << 23) |
      (static_cast<uint32_t>(mant) << 20);
  return bits_to_float(u);
}

// Unified 32-entry INT8 decode computed arithmetically (no table dependency).
ME_HD int32_t unified_lut_value(int idx) {
  const int tag = (idx >> 4) & 1;
  const int code = idx & 15;
  const int int4 = (code & 8) ? (code - 16) : code;
  const int mag = static_cast<int>((kFp4MagLut >> (4 * (code & 7))) & 0xFULL);
  const int fp4 = (code & 8) ? -mag : mag;
  return tag ? fp4 : int4;
}

// Scalar sign-extended INT4 from a 4-bit code.
ME_HD int32_t int4_from_code(int code) {
  code &= 15;
  return (code & 8) ? (code - 16) : code;
}

// E2M1 unified integer value (magnitude * 2) from a 4-bit code.
ME_HD int32_t fp4_int_from_code(int code) {
  code &= 15;
  const int mag = static_cast<int>((kFp4MagLut >> (4 * (code & 7))) & 0xFULL);
  return (code & 8) ? -mag : mag;
}

// Decode one G32 block (16 packed bytes) to 32 signed INT8 values.
ME_HD void decode_g32_block(const uint8_t* data, uint8_t encoded_scale,
                            int8_t out[32]) {
  const int tag = (encoded_scale >> 7) & 1;
  for (int i = 0; i < 16; ++i) {
    const int code_lo = data[i] & 0x0F;
    const int code_hi = (data[i] >> 4) & 0x0F;
    out[2 * i] = static_cast<int8_t>(unified_lut_value((tag << 4) | code_lo));
    out[2 * i + 1] =
        static_cast<int8_t>(unified_lut_value((tag << 4) | code_hi));
  }
}

// Decode one G16 block (8 packed bytes) to 16 signed INT8 values.
ME_HD void decode_g16_block(const uint8_t* data, uint8_t encoded_scale,
                            int8_t out[16]) {
  const int tag = (encoded_scale >> 7) & 1;
  for (int i = 0; i < 8; ++i) {
    const int code_lo = data[i] & 0x0F;
    const int code_hi = (data[i] >> 4) & 0x0F;
    out[2 * i] = static_cast<int8_t>(unified_lut_value((tag << 4) | code_lo));
    out[2 * i + 1] =
        static_cast<int8_t>(unified_lut_value((tag << 4) | code_hi));
  }
}

// Unified effective block scale for a single block.
ME_HD float effective_block_scale(float g_int4, float g_fp4,
                                  uint8_t encoded_scale) {
  const int tag = (encoded_scale >> 7) & 1;
  const float e4 = e4m3_decode(encoded_scale & 0x7Fu);
  return tag ? (g_fp4 * e4 * 0.5f) : (g_int4 * e4);
}

// Reference pack/unpack helpers (host/device safe; used by host tests).
ME_HD uint8_t encode_scale_byte(uint8_t scale_code, int format_tag) {
  return static_cast<uint8_t>(((format_tag & 1) << 7) | (scale_code & 0x7F));
}

ME_HD uint8_t decode_scale_tag(uint8_t encoded_scale) {
  return static_cast<uint8_t>((encoded_scale >> 7) & 1);
}

ME_HD uint8_t decode_scale_code(uint8_t encoded_scale) {
  return static_cast<uint8_t>(encoded_scale & 0x7F);
}

// SWAR INT4x8 -> INT8x8 (packed in uint2, low byte = first weight).
// Mirrors packages/kernvane-kernels/csrc/common/kv_quant_atom.cuh.
ME_HD void unpack_int4x8_swar(uint32_t packed8, uint32_t& out_lo,
                              uint32_t& out_hi) {
#if defined(__MACA_ARCH__)
  uint32_t ev = packed8 & 0x0F0F0F0Fu;
  uint32_t od = (packed8 >> 4) & 0x0F0F0F0Fu;
  ev |= (ev & 0x08080808u) * 0x1Eu;
  od |= (od & 0x08080808u) * 0x1Eu;
  out_lo = __builtin_mxc_byte_perm(od, ev, 0x05010400);
  out_hi = __builtin_mxc_byte_perm(od, ev, 0x07030602);
#else
  uint8_t bytes[8];
  for (int i = 0; i < 8; ++i) {
    const int code = (packed8 >> (4 * i)) & 0xF;
    const int v = (code & 8) ? (code - 16) : code;
    bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
  }
  std::memcpy(&out_lo, bytes, 4);
  std::memcpy(&out_hi, bytes + 4, 4);
#endif
}

}  // namespace mixed_enc
