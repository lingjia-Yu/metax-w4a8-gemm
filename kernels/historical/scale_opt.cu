// Experiment 5 Stage 1: C550 Scale optimization variants S0-S9.
// G32 Mixed INT4/FP4 (signed scale sign bit encodes format tag: negative => FP4).
// Fair thread mapping identical to fused_predec: 256 threads = 16 groups x 16 lanes;
// each group owns one output row n, each lane owns chunks c = lane + 16*j.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <common/maca_fp16.h>
#include <maca_bfloat16.h>
#include <cstdint>
#include <cmath>

#include "legacy/common/mixed_encoding.cuh"

using namespace mixed_enc;

namespace {

enum ScaleVariant {
  S0_RAW_BASELINE = 0,
  S1_FIXED_SCALE_DIAG = 1,
  S2_PREDEC_FP16 = 2,
  S3_PREDEC_BF16 = 3,
  S4_PREDEC_FP32 = 4,
  S5_RAW_SCALE_REG_PREFETCH = 5,
  S6_RAW_SCALE_LDS = 6,
  S7_INTERLEAVED_17B = 7,
  S8_RAW_HOIST_SX = 8,
  S9_PREDEC_BF16_HOIST_PREFETCH = 9,
};

__device__ __forceinline__ int sdot4_i32(uint32_t a, uint32_t b, int c) {
  char4 ca = *reinterpret_cast<const char4*>(&a);
  char4 cb = *reinterpret_cast<const char4*>(&b);
  return MC_KERN_FUNC(sdot4)(ca, cb, c, false);
}
__device__ __forceinline__ int sdot16_u4(uint4 a, uint4 b, int c) {
  c = sdot4_i32(a.x, b.x, c); c = sdot4_i32(a.y, b.y, c);
  c = sdot4_i32(a.z, b.z, c); c = sdot4_i32(a.w, b.w, c);
  return c;
}
__device__ __forceinline__ uint32_t spread4(uint32_t w) {
  return (w & 0x000Fu) | ((w & 0x00F0u) << 4) |
         ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
}
__device__ __forceinline__ uint32_t fp4_packed4(uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t a = (m >> 2) & 0x01010101u;
  const uint32_t b = m & 0x03030303u;
  const uint32_t b3 = (m & (m >> 1)) & 0x01010101u;
  const uint32_t amask = a * 0xFFu;
  const uint32_t extra7 = (a & b3) << 1;
  const uint32_t mag = m + (b & amask) + extra7;
  const uint32_t nz = (m | (m >> 1) | (m >> 2)) & 0x01010101u;
  const uint32_t negbit = ((c >> 3) & 0x01010101u) & nz;
  const uint32_t negmask = negbit * 0xFFu;
  return (mag ^ negmask) + negbit;
}
__device__ __forceinline__ void fp4_swar8(uint32_t p, uint32_t& lo, uint32_t& hi) {
  lo = fp4_packed4(spread4(p & 0xFFFFu));
  hi = fp4_packed4(spread4((p >> 16) & 0xFFFFu));
}
__device__ __forceinline__ void decode_word_swar(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4_lo, i4_hi, f4_lo, f4_hi;
  unpack_int4x8_swar(p, i4_lo, i4_hi);
  fp4_swar8(p, f4_lo, f4_hi);
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (f4_lo & mask) | (i4_lo & ~mask);
  hi = (f4_hi & mask) | (i4_hi & ~mask);
}
__device__ __forceinline__ void decode_chunk32(uint4 wraw, int tag, uint32_t q[8]) {
  decode_word_swar(wraw.x, tag, q[0], q[1]);
  decode_word_swar(wraw.y, tag, q[2], q[3]);
  decode_word_swar(wraw.z, tag, q[4], q[5]);
  decode_word_swar(wraw.w, tag, q[6], q[7]);
}
__device__ __forceinline__ float raw_block_scale(float g_i, float g_f, int tag, uint8_t sb) {
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (g_f * e4 * 0.5f) : (g_i * e4);
}
__device__ __forceinline__ void signed_scale_load(const void* scales, int idx, int variant,
                                                   float& eff, int& tag) {
  if (variant == S2_PREDEC_FP16) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(scales)[idx];
    __half h = *reinterpret_cast<const __half*>(&u);
    const float s = __half2float(h);
    tag = (s < 0.0f) ? 1 : 0;
    eff = fabsf(s);
  } else if (variant == S3_PREDEC_BF16) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(scales)[idx];
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    const float s = __uint_as_float(bits);
    tag = (s < 0.0f) ? 1 : 0;
    eff = fabsf(s);
  } else {
    const float s = reinterpret_cast<const float*>(scales)[idx];
    tag = (s < 0.0f) ? 1 : 0;
    eff = fabsf(s);
  }
}

template <int VARIANT, int MTILE, bool OUT_BF16>
__global__ void scale_variant_kernel(const uint8_t* __restrict__ data,
                                     const void* __restrict__ scales,
                                     const int8_t* __restrict__ A,
                                     const float* __restrict__ sx,
                                     void* __restrict__ out,
                                     int M, int N, int K, float amax) {
  constexpr int BN = 16;
  extern __shared__ int8_t sA[];
  __shared__ uint8_t s_scale[16 * 128];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int n = n_base + group;
  const bool active = n < N;
  const int t0 = static_cast<int>(blockIdx.y) * MTILE;
  const int mt = (M - t0 < MTILE) ? (M - t0) : MTILE;
  if (mt <= 0) return;
  const int total_vec = (mt * K) / 16;
  for (int v = tid; v < total_vec; v += blockDim.x) {
    *reinterpret_cast<uint4*>(sA + v * 16) = *reinterpret_cast<const uint4*>(
        A + static_cast<int64_t>(t0) * K + static_cast<int64_t>(v) * 16);
  }
  const int ng = K / 32;  // G32 only in this file
  if constexpr (VARIANT == S6_RAW_SCALE_LDS) {
    const uint8_t* sc_all = reinterpret_cast<const uint8_t*>(scales);
    const int total_s = BN * ng;
    for (int i = tid; i < total_s; i += blockDim.x) {
      const int r = i / ng, c = i - r * ng;
      const int row = n_base + r;
      s_scale[i] = (row < N) ? sc_all[static_cast<int64_t>(row) * ng + c] : 0;
    }
  }
  __syncthreads();

  float acc[MTILE];
#pragma unroll
  for (int t = 0; t < MTILE; ++t) acc[t] = 0.0f;
  const int num_chunks = K / 32;
  const float g_i = amax / (448.0f * 7.0f);
  const float g_f = amax / (448.0f * 6.0f);
  const uint8_t* row_data = data + static_cast<int64_t>(n) * (K / 2);
  const uint8_t* row_sc = reinterpret_cast<const uint8_t*>(scales) + static_cast<int64_t>(n) * ng;
  const int n_local = (num_chunks + 15) / 16;

  // Optional register prefetch/predecode for scale variants (max 8 local chunks).
  float pre_eff[8];
  int pre_tag[8];
  uint8_t pre_sb[8];
  if constexpr (VARIANT == S5_RAW_SCALE_REG_PREFETCH ||
                VARIANT == S9_PREDEC_BF16_HOIST_PREFETCH) {
    if (active) {
      for (int j = 0; j < n_local && j < 8; ++j) {
        const int c = lane + 16 * j;
        if (VARIANT == S5_RAW_SCALE_REG_PREFETCH) {
          const uint8_t sb = row_sc[c];
          pre_sb[j] = sb;
          const int tag = (sb >> 7) & 1;
          pre_tag[j] = tag;
          pre_eff[j] = raw_block_scale(g_i, g_f, tag, sb);
        } else {
          signed_scale_load(scales, n * ng + c, S3_PREDEC_BF16, pre_eff[j], pre_tag[j]);
        }
      }
    }
  }

  for (int j = 0; j < n_local && j < 8; ++j) {
    const int c = lane + 16 * j;
    if (c >= num_chunks) break;
    uint32_t q[8];
    float eff = 0.0f;
    int tag = 0;
    if (active) {
      uint4 wraw;
      uint8_t sb = 0;
      if constexpr (VARIANT == S7_INTERLEAVED_17B) {
        // Collaborative per-row layout: aligned scale vector pad (16B multiple) followed by
        // packed data row; same 17 B/block storage, both scale block and data uint4 aligned.
        const int spad = ((ng + 15) / 16) * 16;
        const int64_t row_stride = static_cast<int64_t>(spad) + K / 2;
        const uint8_t* rowp = data + static_cast<int64_t>(n) * row_stride;
        sb = rowp[c];
        wraw = *reinterpret_cast<const uint4*>(rowp + spad + c * 16);
        tag = (sb >> 7) & 1;
        eff = raw_block_scale(g_i, g_f, tag, sb);
      } else {
        wraw = *reinterpret_cast<const uint4*>(row_data + c * 16);
        if constexpr (VARIANT == S0_RAW_BASELINE || VARIANT == S8_RAW_HOIST_SX) {
          sb = row_sc[c];
          tag = (sb >> 7) & 1;
          eff = raw_block_scale(g_i, g_f, tag, sb);
        } else if constexpr (VARIANT == S1_FIXED_SCALE_DIAG) {
          sb = row_sc[c];
          tag = (sb >> 7) & 1;
          eff = 1.0f;
        } else if constexpr (VARIANT == S6_RAW_SCALE_LDS) {
          sb = s_scale[group * ng + c];
          tag = (sb >> 7) & 1;
          eff = raw_block_scale(g_i, g_f, tag, sb);
        } else if constexpr (VARIANT == S5_RAW_SCALE_REG_PREFETCH ||
                             VARIANT == S9_PREDEC_BF16_HOIST_PREFETCH) {
          eff = (j < 8) ? pre_eff[j] : 0.0f;
          tag = (j < 8) ? pre_tag[j] : 0;
        } else {
          signed_scale_load(scales, n * ng + c, VARIANT, eff, tag);
        }
      }
      decode_chunk32(wraw, tag, q);
      const uint4 q0 = make_uint4(q[0], q[1], q[2], q[3]);
      const uint4 q1 = make_uint4(q[4], q[5], q[6], q[7]);
      for (int t = 0; t < mt; ++t) {
        const int8_t* ap = sA + t * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d0 = sdot16_u4(a0, q0, 0);
        const int d1 = sdot16_u4(a1, q1, 0);
        const float p = static_cast<float>(d0 + d1) * eff;
        if constexpr (VARIANT == S8_RAW_HOIST_SX ||
                      VARIANT == S9_PREDEC_BF16_HOIST_PREFETCH) {
          acc[t] += p;
        } else {
          acc[t] += p * sx[t0 + t];
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < mt; ++t) {
    float v = acc[t];
    if constexpr (VARIANT == S8_RAW_HOIST_SX ||
                  VARIANT == S9_PREDEC_BF16_HOIST_PREFETCH) {
      v *= sx[t0 + t];
    }
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    if (lane == 0 && active) {
      const int64_t idx = static_cast<int64_t>(t0 + t) * N + n;
      if constexpr (OUT_BF16) {
        reinterpret_cast<__maca_bfloat16*>(out)[idx] = __float2bfloat16(v);
      } else {
        reinterpret_cast<float*>(out)[idx] = v;
      }
    }
  }
}

}  // namespace

extern "C" {

int launch_scale_variant(const void* data, const void* scales, const void* A,
                         const void* sx, void* out, int M, int N, int K,
                         int variant, int mtile, int out_bf16, float amax,
                         void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || variant < 0 || variant > 9)
    return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>((M + mtile - 1) / mtile));
  const size_t shmem = static_cast<size_t>(mtile) * K;
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sx_p = reinterpret_cast<const float*>(sx);
#define RUN_SCALE(V, MT, BF) \
  scale_variant_kernel<V, MT, BF><<<grid, 256, shmem, stream>>>( \
      d, scales, a, sx_p, out, M, N, K, amax)
#define DISPATCH_BF(V, MT)                     \
  do {                                         \
    if (out_bf16) RUN_SCALE(V, MT, true);      \
    else RUN_SCALE(V, MT, false);              \
  } while (0)
#define DISPATCH_MT(V)                         \
  do {                                         \
    if (mtile == 1) DISPATCH_BF(V, 1);         \
    else if (mtile == 2) DISPATCH_BF(V, 2);    \
    else if (mtile == 4) DISPATCH_BF(V, 4);    \
    else if (mtile == 8) DISPATCH_BF(V, 8);    \
    else if (mtile == 16) DISPATCH_BF(V, 16);  \
    else return -3;                            \
  } while (0)
  switch (variant) {
    case 0: DISPATCH_MT(0); break;
    case 1: DISPATCH_MT(1); break;
    case 2: DISPATCH_MT(2); break;
    case 3: DISPATCH_MT(3); break;
    case 4: DISPATCH_MT(4); break;
    case 5: DISPATCH_MT(5); break;
    case 6: DISPATCH_MT(6); break;
    case 7: DISPATCH_MT(7); break;
    case 8: DISPATCH_MT(8); break;
    case 9: DISPATCH_MT(9); break;
  }
#undef DISPATCH_MT
#undef DISPATCH_BF
#undef RUN_SCALE
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
