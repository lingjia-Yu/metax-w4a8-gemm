// Experiment 5 Stage 2: C3 codebook [0,1,2,3,4,5,7,10] mixed G32 kernels.
// Variants: 0 = raw E4M3 scale SWAR baseline; 1 = predecoded BF16 signed scale;
//           2 = predecoded BF16 signed scale + register prefetch + hoisted sx.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <maca_bfloat16.h>
#include <cstdint>
#include <cmath>

#include "legacy/common/mixed_encoding.cuh"

using namespace mixed_enc;

namespace {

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
__device__ __forceinline__ uint32_t apply_sign_packed(uint32_t mag, uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t nz = (m | (m >> 1) | (m >> 2)) & 0x01010101u;
  const uint32_t negbit = ((c >> 3) & 0x01010101u) & nz;
  const uint32_t negmask = negbit * 0xFFu;
  return (mag ^ negmask) + negbit;
}
__device__ __forceinline__ uint32_t cb_c3_packed4(uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t a = (m >> 2) & 0x01010101u;
  const uint32_t b1 = (m >> 1) & 0x01010101u;
  const uint32_t flag = a & b1;
  const uint32_t c2 = (m & 0x01010101u) << 1;
  const uint32_t add = (c2 & (flag * 3u)) + flag;
  return apply_sign_packed(m + add, c);
}
__device__ __forceinline__ void decode_word_c3(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4_lo, i4_hi, cb_lo, cb_hi;
  unpack_int4x8_swar(p, i4_lo, i4_hi);
  cb_lo = cb_c3_packed4(spread4(p & 0xFFFFu));
  cb_hi = cb_c3_packed4(spread4((p >> 16) & 0xFFFFu));
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (cb_lo & mask) | (i4_lo & ~mask);
  hi = (cb_hi & mask) | (i4_hi & ~mask);
}
__device__ __forceinline__ void decode_chunk32_c3(uint4 wraw, int tag, uint32_t q[8]) {
  decode_word_c3(wraw.x, tag, q[0], q[1]);
  decode_word_c3(wraw.y, tag, q[2], q[3]);
  decode_word_c3(wraw.z, tag, q[4], q[5]);
  decode_word_c3(wraw.w, tag, q[6], q[7]);
}
__device__ __forceinline__ float block_scale_c3(float g_i, float g_cb, int tag, uint8_t sb) {
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (g_cb * e4) : (g_i * e4);
}
__device__ __forceinline__ void bf16_signed_scale(const uint16_t* sc, int idx, float& eff, int& tag) {
  const uint32_t bits = static_cast<uint32_t>(sc[idx]) << 16;
  const float s = __uint_as_float(bits);
  tag = (s < 0.0f) ? 1 : 0;
  eff = fabsf(s);
}

template <int VARIANT, int MTILE, bool OUT_BF16>
__global__ void c3_variant_kernel(const uint8_t* __restrict__ data,
                                  const void* __restrict__ scales,
                                  const int8_t* __restrict__ A,
                                  const float* __restrict__ sx,
                                  void* __restrict__ out, int M, int N, int K, float amax) {
  constexpr int BN = 16;
  extern __shared__ int8_t sA[];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int n = static_cast<int>(blockIdx.x) * BN + group;
  const bool active = n < N;
  const int t0 = static_cast<int>(blockIdx.y) * MTILE;
  const int mt = (M - t0 < MTILE) ? (M - t0) : MTILE;
  if (mt <= 0) return;
  const int total_vec = (mt * K) / 16;
  for (int v = tid; v < total_vec; v += blockDim.x) {
    *reinterpret_cast<uint4*>(sA + v * 16) = *reinterpret_cast<const uint4*>(
        A + static_cast<int64_t>(t0) * K + static_cast<int64_t>(v) * 16);
  }
  __syncthreads();
  float acc[MTILE];
#pragma unroll
  for (int t = 0; t < MTILE; ++t) acc[t] = 0.0f;
  const int ng = K / 32;
  const float g_i = amax / (448.0f * 7.0f);
  const float g_cb = amax / (448.0f * 10.0f);
  const uint8_t* row_data = data + static_cast<int64_t>(n) * (K / 2);
  const uint8_t* row_sc = reinterpret_cast<const uint8_t*>(scales) + static_cast<int64_t>(n) * ng;
  const uint16_t* row_pre = reinterpret_cast<const uint16_t*>(scales) + static_cast<int64_t>(n) * ng;
  const int n_local = (ng + 15) / 16;
  float pre_eff[8]; int pre_tag[8];
  if constexpr (VARIANT == 2) {
    if (active) {
      for (int j = 0; j < n_local && j < 8; ++j) {
        bf16_signed_scale(row_pre, lane + 16 * j, pre_eff[j], pre_tag[j]);
      }
    }
  }
  for (int j = 0; j < n_local && j < 8; ++j) {
    const int c = lane + 16 * j;
    if (c >= ng) break;
    if (active) {
      uint32_t q[8];
      float eff; int tag;
      const uint4 wraw = *reinterpret_cast<const uint4*>(row_data + c * 16);
      if constexpr (VARIANT == 0) {
        const uint8_t sb = row_sc[c];
        tag = (sb >> 7) & 1;
        eff = block_scale_c3(g_i, g_cb, tag, sb);
      } else if constexpr (VARIANT == 1) {
        bf16_signed_scale(row_pre, c, eff, tag);
      } else {
        eff = (j < 8) ? pre_eff[j] : 0.0f;
        tag = (j < 8) ? pre_tag[j] : 0;
      }
      decode_chunk32_c3(wraw, tag, q);
      const uint4 q0 = make_uint4(q[0], q[1], q[2], q[3]);
      const uint4 q1 = make_uint4(q[4], q[5], q[6], q[7]);
      for (int t = 0; t < mt; ++t) {
        const int8_t* ap = sA + t * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d0 = sdot16_u4(a0, q0, 0);
        const int d1 = sdot16_u4(a1, q1, 0);
        const float p = static_cast<float>(d0 + d1) * eff;
        if constexpr (VARIANT == 2) acc[t] += p;
        else acc[t] += p * sx[t0 + t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < mt; ++t) {
    float v = acc[t];
    if constexpr (VARIANT == 2) v *= sx[t0 + t];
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

int launch_c3_variant(const void* data, const void* scales, const void* A,
                      const void* sx, void* out, int M, int N, int K, int variant,
                      int mtile, int out_bf16, float amax, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || variant < 0 || variant > 2)
    return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + mtile - 1) / mtile));
  const size_t shmem = static_cast<size_t>(mtile) * K;
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sx_p = reinterpret_cast<const float*>(sx);
#define RUN_C3(V, MT, BF) c3_variant_kernel<V, MT, BF><<<grid, 256, shmem, stream>>>( \
      d, scales, a, sx_p, out, M, N, K, amax)
#define DSP_BF(V, MT) do { if (out_bf16) RUN_C3(V, MT, true); else RUN_C3(V, MT, false); } while (0)
#define DSP_MT(V) do { \
  if (mtile == 1) DSP_BF(V, 1); else if (mtile == 2) DSP_BF(V, 2); \
  else if (mtile == 4) DSP_BF(V, 4); else if (mtile == 8) DSP_BF(V, 8); \
  else if (mtile == 16) DSP_BF(V, 16); else return -3; } while (0)
  if (variant == 0) DSP_MT(0);
  else if (variant == 1) DSP_MT(1);
  else DSP_MT(2);
#undef DSP_MT
#undef DSP_BF
#undef RUN_C3
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
