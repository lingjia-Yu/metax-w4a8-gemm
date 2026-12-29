// Stage 3 V6 / Stage 6: predecoded-scale fused Mixed W4A8 kernel.
// Inputs: packed data [N,K/2] uint8, predecoded signed scales [N,ng]
//   - mode 0: float32 signed scale; sign bit = format tag (neg => FP4), abs = effective scale
//   - mode 1: uint16 BF16 bits of signed scale; sign bit = tag, abs = effective scale
// data/scales are separate layout; amax and E4M3 decode are offline.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <maca_bfloat16.h>

#include <cstdint>

#include "../common/mixed_encoding.cuh"

using namespace mixed_enc;

namespace {

__device__ __forceinline__ int sdot4_i32(uint32_t a, uint32_t b, int c) {
  char4 ca = *reinterpret_cast<const char4*>(&a);
  char4 cb = *reinterpret_cast<const char4*>(&b);
  return MC_KERN_FUNC(sdot4)(ca, cb, c, false);
}

__device__ __forceinline__ int sdot16_u4(uint4 a, uint4 b, int c) {
  c = sdot4_i32(a.x, b.x, c);
  c = sdot4_i32(a.y, b.y, c);
  c = sdot4_i32(a.z, b.z, c);
  c = sdot4_i32(a.w, b.w, c);
  return c;
}

__device__ __forceinline__ uint32_t pack4i(int a, int b, int c, int d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t spread4_nibbles(uint32_t w) {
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
  lo = fp4_packed4(spread4_nibbles(p & 0xFFFFu));
  hi = fp4_packed4(spread4_nibbles((p >> 16) & 0xFFFFu));
}

__device__ __forceinline__ void decode_word_swar(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4_lo, i4_hi, f4_lo, f4_hi;
  unpack_int4x8_swar(p, i4_lo, i4_hi);
  fp4_swar8(p, f4_lo, f4_hi);
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (f4_lo & mask) | (i4_lo & ~mask);
  hi = (f4_hi & mask) | (i4_hi & ~mask);
}

template <int G>
__device__ __forceinline__ void decode_chunk32_plain(uint4 wraw, int tag0, int tag1,
                                                     uint32_t q[8]) {
  decode_word_swar(wraw.x, tag0, q[0], q[1]);
  decode_word_swar(wraw.y, tag0, q[2], q[3]);
  decode_word_swar(wraw.z, tag1, q[4], q[5]);
  decode_word_swar(wraw.w, tag1, q[6], q[7]);
}

__device__ __forceinline__ void load_signed_scale(const void* sc_ptr, int idx,
                                                  int scale_mode, float& eff, int& tag) {
  if (scale_mode == 0) {
    const float s = reinterpret_cast<const float*>(sc_ptr)[idx];
    tag = (s < 0.0f) ? 1 : 0;
    eff = fabsf(s);
  } else {
    const uint16_t u = reinterpret_cast<const uint16_t*>(sc_ptr)[idx];
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    const float s = __uint_as_float(bits);
    tag = (s < 0.0f) ? 1 : 0;
    eff = fabsf(s);
  }
}

template <int G, int MTILE, int SCALE_MODE, bool OUT_BF16>
__global__ void fused_predec_kernel(const uint8_t* __restrict__ data,
                                    const void* __restrict__ scales,
                                    const int8_t* __restrict__ A,
                                    const float* __restrict__ sx,
                                    void* __restrict__ out, int M, int N, int K) {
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
  const int ng = K / G;
  const int num_chunks = K / 32;
  const uint8_t* row_data = data + static_cast<int64_t>(n) * (K / 2);
  for (int c = lane; c < num_chunks; c += 16) {
    uint32_t q[8];
    float e0 = 0.0f, e1 = 0.0f;
    if (active) {
      const uint4 wraw = *reinterpret_cast<const uint4*>(row_data + c * 16);
      int tag0 = 0, tag1 = 0;
      if constexpr (G == 32) {
        load_signed_scale(scales, n * ng + c, SCALE_MODE, e0, tag0);
        tag1 = tag0;
      } else {
        load_signed_scale(scales, n * ng + 2 * c, SCALE_MODE, e0, tag0);
        load_signed_scale(scales, n * ng + 2 * c + 1, SCALE_MODE, e1, tag1);
      }
      decode_chunk32_plain<G>(wraw, tag0, tag1, q);
      const uint4 q0 = make_uint4(q[0], q[1], q[2], q[3]);
      const uint4 q1 = make_uint4(q[4], q[5], q[6], q[7]);
      for (int t = 0; t < mt; ++t) {
        const int8_t* ap = sA + t * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d0 = sdot16_u4(a0, q0, 0);
        const int d1 = sdot16_u4(a1, q1, 0);
        float p;
        if constexpr (G == 32) {
          p = static_cast<float>(d0 + d1) * e0;
        } else {
          p = static_cast<float>(d0) * e0 + static_cast<float>(d1) * e1;
        }
        acc[t] += p * sx[t0 + t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < mt; ++t) {
    float v = acc[t];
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

int launch_fused_predec(const void* data, const void* signed_scales,
                        const void* A, const void* sx, void* out, int M, int N,
                        int K, int G, int scale_mode, int mtile, int out_bf16,
                        void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || (G != 16 && G != 32) ||
      (scale_mode != 0 && scale_mode != 1))
    return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>((M + mtile - 1) / mtile));
  const size_t shmem = static_cast<size_t>(mtile) * K * sizeof(int8_t);
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sx_p = reinterpret_cast<const float*>(sx);
#define RUN_PRE(GV, MT, SM, BF)                                               \
  fused_predec_kernel<GV, MT, SM, BF><<<grid, 256, shmem, stream>>>(          \
      d, signed_scales, a, sx_p, out, M, N, K)
#define DISPATCH_PRE_MT(GV, SM, BF)                                           \
  do {                                                                        \
    if (mtile == 1) RUN_PRE(GV, 1, SM, BF);                                   \
    else if (mtile == 2) RUN_PRE(GV, 2, SM, BF);                              \
    else if (mtile == 4) RUN_PRE(GV, 4, SM, BF);                              \
    else if (mtile == 8) RUN_PRE(GV, 8, SM, BF);                              \
    else if (mtile == 16) RUN_PRE(GV, 16, SM, BF);                            \
    else return -3;                                                           \
  } while (0)
#define DISPATCH_PRE_SM(GV, BF)                                               \
  do {                                                                        \
    if (scale_mode == 0) DISPATCH_PRE_MT(GV, 0, BF);                          \
    else DISPATCH_PRE_MT(GV, 1, BF);                                          \
  } while (0)
  if (G == 32) {
    if (out_bf16) DISPATCH_PRE_SM(32, true);
    else DISPATCH_PRE_SM(32, false);
  } else {
    if (out_bf16) DISPATCH_PRE_SM(16, true);
    else DISPATCH_PRE_SM(16, false);
  }
#undef DISPATCH_PRE_SM
#undef DISPATCH_PRE_MT
#undef RUN_PRE
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
