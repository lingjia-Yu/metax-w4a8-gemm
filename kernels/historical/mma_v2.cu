// Experiment 5 Stage 4: redesigned C550 INT8 MMA kernels.
// M0 is legacy mma_proto.cu. This file implements:
//  - W8A8 multi-wave (4 wave64 = 256 threads) tile with LDS staging/reuse and
//    optional double buffering over K chunks.
//  - Mixed INT4/FP4 G32 MMA with cooperative SWAR decode of packed B into LDS
//    once per block, group-scale accumulation in INT32 then FP32, and LDS A/B reuse.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>

#include "legacy/common/mixed_encoding.cuh"

using namespace mixed_enc;
using i32x4 = __NATIVE_VECTOR__(4, int32_t);

namespace {

__device__ __forceinline__ i32x4 mma_i8(int32_t a, int32_t b, i32x4 acc) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_mma_16x16x16i8(a, b, acc);
#else
  (void)a; (void)b; return acc;
#endif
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
__device__ __forceinline__ float block_scale(float g_i, float g_f, int tag, uint8_t sb) {
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (g_f * e4 * 0.5f) : (g_i * e4);
}

// ---------------------------- W8A8 MMA ----------------------------
template <int BM, int BN, int KCHUNK, bool DOUBLE, int THREADS>
__global__ void mma_w8a8_v2_kernel(const int8_t* __restrict__ A,
                                   const int8_t* __restrict__ B,
                                   const float* __restrict__ bs,
                                   const float* __restrict__ sx,
                                   float* __restrict__ out, int M, int N, int K) {
  static_assert(BM % 16 == 0 && BN % 16 == 0, "tiles must be multiple of 16");
  static_assert((BM / 16) * (BN / 16) == 4 || (BM / 16) * (BN / 16) == 8,
                "four or eight wave64 tiles per block");
  static_assert(THREADS == (BM / 16) * (BN / 16) * 64, "THREADS must match waves");
  static_assert(KCHUNK % 16 == 0, "KCHUNK multiple of 16");
  constexpr int STRIDE = KCHUNK + 16;
  constexpr int NBUF = DOUBLE ? 2 : 1;
  __shared__ int8_t sA[NBUF * BM * STRIDE];
  __shared__ int8_t sB[NBUF * BN * STRIDE];
  const int tid = threadIdx.x;
  const int waves_n = BN / 16;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int wave_m = wave / waves_n;
  const int wave_n = wave % waves_n;
  const int arow_l = wave_m * 16 + lane_r;
  const int brow_l = wave_n * 16 + lane_r;
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int arow_g = m_base + arow_l;
  const int ncol_g = n_base + brow_l;
  const bool vm = arow_g < M;
  const bool vn = ncol_g < N;
  const int crow_g = m_base + wave_m * 16 + lane_g * 4;
  const int kvec = KCHUNK / 16;
  const int totalA = BM * kvec;
  const int totalB = BN * kvec;
  i32x4 acc = {0, 0, 0, 0};

  auto load_chunk = [&](int k0, int buf) {
    int8_t* pa = sA + buf * BM * STRIDE;
    int8_t* pb = sB + buf * BN * STRIDE;
    for (int v = tid; v < totalA; v += THREADS) {
      const int r = v / kvec, cv = v - r * kvec;
      const int gr = m_base + r;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gr < M) val = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(gr) * K + k0 + cv * 16);
      *reinterpret_cast<uint4*>(pa + r * STRIDE + cv * 16) = val;
    }
    for (int v = tid; v < totalB; v += THREADS) {
      const int r = v / kvec, cv = v - r * kvec;
      const int gr = n_base + r;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gr < N) val = *reinterpret_cast<const uint4*>(B + static_cast<int64_t>(gr) * K + k0 + cv * 16);
      *reinterpret_cast<uint4*>(pb + r * STRIDE + cv * 16) = val;
    }
  };
  auto compute_chunk = [&](int buf) {
    const int8_t* pa = sA + buf * BM * STRIDE + arow_l * STRIDE;
    const int8_t* pb = sB + buf * BN * STRIDE + brow_l * STRIDE;
#pragma unroll
    for (int kk = 0; kk < KCHUNK; kk += 16) {
      const int off = kk + lane_g * 4;
      const int32_t af = vm ? *reinterpret_cast<const int32_t*>(pa + off) : 0;
      const int32_t bf = vn ? *reinterpret_cast<const int32_t*>(pb + off) : 0;
      acc = mma_i8(af, bf, acc);
    }
  };

  if constexpr (!DOUBLE) {
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      load_chunk(k0, 0);
      __syncthreads();
      compute_chunk(0);
      __syncthreads();
    }
  } else {
    int buf = 0;
    if (K > 0) load_chunk(0, 0);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      const int next_k = k0 + KCHUNK;
      const int nbuf = buf ^ 1;
      if (next_k < K) load_chunk(next_k, nbuf);
      compute_chunk(buf);
      __syncthreads();
      buf = nbuf;
    }
  }
  const float scale = vn ? bs[ncol_g] : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = crow_g + i;
    if (r < M && vn)
      out[static_cast<int64_t>(r) * N + ncol_g] = static_cast<float>(acc[i]) * scale * sx[r];
  }
}

// ---------------------------- Mixed G32 MMA ----------------------------
template <int BM, int BN, int KCHUNK, bool DOUBLE, int THREADS>
__global__ void mma_mixed_v2_kernel(const uint8_t* __restrict__ data,
                                    const uint8_t* __restrict__ scales,
                                    const int8_t* __restrict__ A,
                                    const float* __restrict__ sx,
                                    float* __restrict__ out, int M, int N, int K,
                                    float amax, int amax_fp4_dummy) {
  static_assert(BM % 16 == 0 && BN % 16 == 0, "tiles must be multiple of 16");
  static_assert((BM / 16) * (BN / 16) == 4 || (BM / 16) * (BN / 16) == 8,
                "four or eight wave64 tiles per block");
  static_assert(THREADS == (BM / 16) * (BN / 16) * 64, "THREADS must match waves");
  static_assert(KCHUNK % 32 == 0, "KCHUNK multiple of 32 for G32");
  constexpr int STRIDE = KCHUNK + 16;
  constexpr int NG_CHUNK = KCHUNK / 32;
  constexpr int NBUF = DOUBLE ? 2 : 1;
  __shared__ int8_t sA[NBUF * BM * STRIDE];
  __shared__ int8_t sB[NBUF * BN * STRIDE];
  __shared__ uint8_t sScale[NBUF * BN * NG_CHUNK];
  const int tid = threadIdx.x;
  const int waves_n = BN / 16;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int wave_m = wave / waves_n;
  const int wave_n = wave % waves_n;
  const int arow_l = wave_m * 16 + lane_r;
  const int brow_l = wave_n * 16 + lane_r;
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int arow_g = m_base + arow_l;
  const int ncol_g = n_base + brow_l;
  const bool vm = arow_g < M;
  const bool vn = ncol_g < N;
  const int crow_g = m_base + wave_m * 16 + lane_g * 4;
  const int kvec = KCHUNK / 16;
  const int totalA = BM * kvec;
  const int ng_total = K / 32;
  const float g_i = amax / (448.0f * 7.0f);
  const float g_f = amax / (448.0f * 6.0f);
  float outacc[4] = {0.f, 0.f, 0.f, 0.f};

  auto load_chunk = [&](int k0, int buf) {
    int8_t* pa = sA + buf * BM * STRIDE;
    int8_t* pb = sB + buf * BN * STRIDE;
    uint8_t* psc = sScale + buf * BN * NG_CHUNK;
    for (int v = tid; v < totalA; v += THREADS) {
      const int r = v / kvec, cv = v - r * kvec;
      const int gr = m_base + r;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gr < M) val = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(gr) * K + k0 + cv * 16);
      *reinterpret_cast<uint4*>(pa + r * STRIDE + cv * 16) = val;
    }
    const int totalBlk = BN * NG_CHUNK;
    for (int task = tid; task < totalBlk; task += THREADS) {
      const int r = task / NG_CHUNK;
      const int bc = task - r * NG_CHUNK;
      const int gr = n_base + r;
      const int gblock = k0 / 32 + bc;
      uint4 wraw = make_uint4(0, 0, 0, 0);
      uint8_t sb = 0;
      if (gr < N) {
        wraw = *reinterpret_cast<const uint4*>(data + static_cast<int64_t>(gr) * (K / 2) + gblock * 16);
        sb = scales[static_cast<int64_t>(gr) * ng_total + gblock];
      }
      const int tag = (sb >> 7) & 1;
      uint32_t q[8];
      decode_chunk32(wraw, tag, q);
      int8_t* dst = pb + r * STRIDE + bc * 32;
      *reinterpret_cast<uint4*>(dst) = make_uint4(q[0], q[1], q[2], q[3]);
      *reinterpret_cast<uint4*>(dst + 16) = make_uint4(q[4], q[5], q[6], q[7]);
      psc[r * NG_CHUNK + bc] = sb;
    }
  };
  auto compute_chunk = [&](int buf) {
    const int8_t* pa = sA + buf * BM * STRIDE + arow_l * STRIDE;
    const int8_t* pb = sB + buf * BN * STRIDE + brow_l * STRIDE;
    const uint8_t* psc = sScale + buf * BN * NG_CHUNK + brow_l * NG_CHUNK;
#pragma unroll
    for (int g = 0; g < NG_CHUNK; ++g) {
      i32x4 accg = {0, 0, 0, 0};
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int off = g * 32 + sub * 16 + lane_g * 4;
        const int32_t af = vm ? *reinterpret_cast<const int32_t*>(pa + off) : 0;
        const int32_t bf = vn ? *reinterpret_cast<const int32_t*>(pb + off) : 0;
        accg = mma_i8(af, bf, accg);
      }
      const uint8_t sb = vn ? psc[g] : 0;
      const int tag = (sb >> 7) & 1;
      const float eff = vn ? block_scale(g_i, g_f, tag, sb) : 0.0f;
      outacc[0] += static_cast<float>(accg[0]) * eff;
      outacc[1] += static_cast<float>(accg[1]) * eff;
      outacc[2] += static_cast<float>(accg[2]) * eff;
      outacc[3] += static_cast<float>(accg[3]) * eff;
    }
  };

  if constexpr (!DOUBLE) {
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      load_chunk(k0, 0);
      __syncthreads();
      compute_chunk(0);
      __syncthreads();
    }
  } else {
    int buf = 0;
    if (K > 0) load_chunk(0, 0);
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      const int next_k = k0 + KCHUNK;
      const int nbuf = buf ^ 1;
      if (next_k < K) load_chunk(next_k, nbuf);
      compute_chunk(buf);
      __syncthreads();
      buf = nbuf;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = crow_g + i;
    if (r < M && vn)
      out[static_cast<int64_t>(r) * N + ncol_g] = outacc[i] * sx[r];
  }
}

}  // namespace

extern "C" {

int launch_mma_v2_w8a8(const void* A, const void* B, const void* bs,
                       const void* sx, void* out, int M, int N, int K,
                       int config, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const int8_t* b = reinterpret_cast<const int8_t*>(B);
  const float* bsp = reinterpret_cast<const float*>(bs);
  const float* sxp = reinterpret_cast<const float*>(sx);
  float* o = reinterpret_cast<float*>(out);
#define RUN_W8(CFG, BM, BN, KC, DBL)                                            \
  do {                                                                          \
    if (config == (CFG)) {                                                      \
      if ((K % (KC)) != 0) return -2;                                           \
      dim3 grid(static_cast<unsigned>((N + (BN) - 1) / (BN)),                   \
                static_cast<unsigned>((M + (BM) - 1) / (BM)));                  \
      mma_w8a8_v2_kernel<BM, BN, KC, DBL, ((BM)/16)*((BN)/16)*64><<<grid, ((BM)/16)*((BN)/16)*64, 0, stream>>>(            \
          a, b, bsp, sxp, o, M, N, K);                                          \
      return static_cast<int>(mcGetLastError());                                \
    }                                                                           \
  } while (0)
  RUN_W8(0, 32, 32, 128, false);
  RUN_W8(1, 32, 32, 128, true);
  RUN_W8(2, 16, 64, 128, true);
  RUN_W8(3, 64, 16, 128, true);
  RUN_W8(4, 32, 32, 256, true);
  RUN_W8(5, 16, 64, 256, true);
  RUN_W8(6, 64, 16, 256, true);
  RUN_W8(7, 64, 32, 128, true);
  RUN_W8(8, 64, 32, 256, true);
  RUN_W8(9, 32, 64, 128, true);
#undef RUN_W8
  return -3;
}

int launch_mma_v2_mixed(const void* data, const void* scales, const void* A,
                        const void* sx, void* out, int M, int N, int K, int G,
                        float amax, int config, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || G != 32) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(scales);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sxp = reinterpret_cast<const float*>(sx);
  float* o = reinterpret_cast<float*>(out);
#define RUN_MX(CFG, BM, BN, KC, DBL)                                            \
  do {                                                                          \
    if (config == (CFG)) {                                                      \
      if ((K % (KC)) != 0) return -2;                                           \
      dim3 grid(static_cast<unsigned>((N + (BN) - 1) / (BN)),                   \
                static_cast<unsigned>((M + (BM) - 1) / (BM)));                  \
      mma_mixed_v2_kernel<BM, BN, KC, DBL, ((BM)/16)*((BN)/16)*64><<<grid, ((BM)/16)*((BN)/16)*64, 0, stream>>>(           \
          d, sc, a, sxp, o, M, N, K, amax, 0);                                  \
      return static_cast<int>(mcGetLastError());                                \
    }                                                                           \
  } while (0)
  RUN_MX(0, 32, 32, 128, false);
  RUN_MX(1, 32, 32, 128, true);
  RUN_MX(2, 16, 64, 128, true);
  RUN_MX(3, 64, 16, 128, true);
  RUN_MX(4, 32, 32, 256, true);
  RUN_MX(5, 16, 64, 256, true);
  RUN_MX(6, 64, 16, 256, true);
  RUN_MX(7, 64, 32, 128, true);
  RUN_MX(8, 64, 32, 256, true);
  RUN_MX(9, 32, 64, 128, true);
#undef RUN_MX
  return -3;
}

}  // extern "C"
