// Experiment 5 Stage 3: small-M tuned mixed G32 sdot4 kernels.
// Varies output-row tile (ROWS per block), lanes per row (LANES: 16 or 32),
// block threads = ROWS*LANES, MTILE and raw/predecoded-BF16 scale.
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
__device__ __forceinline__ void decode_word(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4_lo, i4_hi, f4_lo, f4_hi;
  unpack_int4x8_swar(p, i4_lo, i4_hi);
  fp4_swar8(p, f4_lo, f4_hi);
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (f4_lo & mask) | (i4_lo & ~mask);
  hi = (f4_hi & mask) | (i4_hi & ~mask);
}
__device__ __forceinline__ void decode_chunk(uint4 wraw, int tag, uint32_t q[8]) {
  decode_word(wraw.x, tag, q[0], q[1]);
  decode_word(wraw.y, tag, q[2], q[3]);
  decode_word(wraw.z, tag, q[4], q[5]);
  decode_word(wraw.w, tag, q[6], q[7]);
}
__device__ __forceinline__ float raw_eff(float gi, float gf, int tag, uint8_t sb) {
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (gf * e4 * 0.5f) : (gi * e4);
}

template <int ROWS, int LANES, int MTILE, int SCALE_MODE>
__global__ void small_m_kernel(const uint8_t* __restrict__ data,
                               const void* __restrict__ scales,
                               const int8_t* __restrict__ A,
                               const float* __restrict__ sx,
                               float* __restrict__ out, int M, int N, int K, float amax) {
  extern __shared__ int8_t sA[];
  const int tid = threadIdx.x;
  const int group = tid / LANES;
  const int lane = tid - group * LANES;
  const int n = static_cast<int>(blockIdx.x) * ROWS + group;
  const bool active = (n < N) && (group < ROWS);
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
  const float gi = amax / (448.0f * 7.0f);
  const float gf = amax / (448.0f * 6.0f);
  if (active) {
    const uint8_t* row_data = data + static_cast<int64_t>(n) * (K / 2);
    const uint8_t* row_sc = reinterpret_cast<const uint8_t*>(scales) + static_cast<int64_t>(n) * ng;
    const uint16_t* row_pre = reinterpret_cast<const uint16_t*>(scales) + static_cast<int64_t>(n) * ng;
    for (int c = lane; c < ng; c += LANES) {
      uint32_t q[8];
      float eff; int tag;
      const uint4 wraw = *reinterpret_cast<const uint4*>(row_data + c * 16);
      if constexpr (SCALE_MODE == 0) {
        const uint8_t sb = row_sc[c];
        tag = (sb >> 7) & 1;
        eff = raw_eff(gi, gf, tag, sb);
      } else {
        const uint32_t bits = static_cast<uint32_t>(row_pre[c]) << 16;
        const float s = __uint_as_float(bits);
        tag = (s < 0.0f) ? 1 : 0;
        eff = fabsf(s);
      }
      decode_chunk(wraw, tag, q);
      const uint4 q0 = make_uint4(q[0], q[1], q[2], q[3]);
      const uint4 q1 = make_uint4(q[4], q[5], q[6], q[7]);
      for (int t = 0; t < mt; ++t) {
        const int8_t* ap = sA + t * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d0 = sdot16_u4(a0, q0, 0);
        const int d1 = sdot16_u4(a1, q1, 0);
        acc[t] += static_cast<float>(d0 + d1) * eff * sx[t0 + t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MTILE; ++t) {
    float v = acc[t];
    if constexpr (LANES >= 32) v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    if (lane == 0 && active)
      out[static_cast<int64_t>(t0 + t) * N + n] = v;
  }
}

}  // namespace

extern "C" {

int launch_small_m(const void* data, const void* scales, const void* A,
                   const void* sx, void* out, int M, int N, int K, int config,
                   int mtile, int scale_mode, float amax, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || config < 0 || config > 4)
    return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sx_p = reinterpret_cast<const float*>(sx);
  float* o = reinterpret_cast<float*>(out);
  dim3 grid;
#define RUN_SM(CFG, ROWS, LANES, MT, SM) do { \
    if (config == (CFG) && scale_mode == (SM)) { \
      grid = dim3(static_cast<unsigned>((N + (ROWS) - 1) / (ROWS)), \
                  static_cast<unsigned>((M + (MT) - 1) / (MT))); \
      small_m_kernel<ROWS, LANES, MT, SM><<<grid, (ROWS) * (LANES), (MT) * K, stream>>>( \
          d, scales, a, sx_p, o, M, N, K, amax); \
      return static_cast<int>(mcGetLastError()); \
    } } while (0)
#define DSP_SM(CFG, ROWS, LANES) do { \
    if (mtile == 1) { RUN_SM(CFG, ROWS, LANES, 1, 0); RUN_SM(CFG, ROWS, LANES, 1, 1); } \
    else if (mtile == 2) { RUN_SM(CFG, ROWS, LANES, 2, 0); RUN_SM(CFG, ROWS, LANES, 2, 1); } \
    else if (mtile == 4) { RUN_SM(CFG, ROWS, LANES, 4, 0); RUN_SM(CFG, ROWS, LANES, 4, 1); } \
    else if (mtile == 8) { RUN_SM(CFG, ROWS, LANES, 8, 0); RUN_SM(CFG, ROWS, LANES, 8, 1); } \
    else if (mtile == 16) { RUN_SM(CFG, ROWS, LANES, 16, 0); RUN_SM(CFG, ROWS, LANES, 16, 1); } \
    else return -3; } while (0)
  DSP_SM(0, 16, 16);
  DSP_SM(1, 8, 16);
  DSP_SM(2, 4, 16);
  DSP_SM(3, 8, 32);
  DSP_SM(4, 4, 32);
#undef DSP_SM
#undef RUN_SM
  return -2;
}

}  // extern "C"
