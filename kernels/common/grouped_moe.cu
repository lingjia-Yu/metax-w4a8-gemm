// Experiment 6: grouped MoE kernels with unique-token activation reuse,
// W8A8/Mixed/Fixed-INT4 sdot4 and W8A8/Mixed MMA v2 grouped variants.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>
#include <cmath>

#include "legacy/common/mixed_encoding.cuh"

using namespace mixed_enc;
using i32x4 = __NATIVE_VECTOR__(4, int32_t);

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
__device__ __forceinline__ void decode_word_swar(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4_lo, i4_hi, f4_lo, f4_hi;
  unpack_int4x8_swar(p, i4_lo, i4_hi);
  fp4_swar8(p, f4_lo, f4_hi);
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (f4_lo & mask) | (i4_lo & ~mask);
  hi = (f4_hi & mask) | (i4_hi & ~mask);
}
__device__ __forceinline__ void decode_chunk32_swar(uint4 wraw, int tag, uint32_t q[8]) {
  decode_word_swar(wraw.x, tag, q[0], q[1]);
  decode_word_swar(wraw.y, tag, q[2], q[3]);
  decode_word_swar(wraw.z, tag, q[4], q[5]);
  decode_word_swar(wraw.w, tag, q[6], q[7]);
}
__device__ __forceinline__ void decode_chunk32_int4(uint4 wraw, uint32_t q[8]) {
  unpack_int4x8_swar(wraw.x, q[0], q[1]); unpack_int4x8_swar(wraw.y, q[2], q[3]);
  unpack_int4x8_swar(wraw.z, q[4], q[5]); unpack_int4x8_swar(wraw.w, q[6], q[7]);
}
__device__ __forceinline__ float block_scale_mixed(float g_i, float g_f, int tag, uint8_t sb) {
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (g_f * e4 * 0.5f) : (g_i * e4);
}
__device__ __forceinline__ i32x4 mma_i8(int32_t a, int32_t b, i32x4 acc) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_mma_16x16x16i8(a, b, acc);
#else
  (void)a; (void)b; return acc;
#endif
}

template <typename T>
__device__ __forceinline__ void epilogue_write(float* out, float* final_out,
                                               const float* routing_w,
                                               const int32_t* sorted_ids,
                                               int assignment, int ncol, int N,
                                               float val, int reduce_mode, int topk) {
  if (assignment < 0) return;
  if (reduce_mode == 0) {
    out[static_cast<int64_t>(assignment) * N + ncol] = val;
  } else {
    const int tok = assignment / topk;
    atomicAdd(final_out + static_cast<int64_t>(tok) * N + ncol, val * routing_w[assignment]);
  }
}

// ------------------------- grouped sdot4 W8A8 reuse -------------------------
template <int MTILE>
__global__ void grouped_w8a8_sdot4_reuse_kernel(
    const int8_t* __restrict__ B, const float* __restrict__ bscale,
    const int8_t* __restrict__ A, const float* __restrict__ sx,
    float* __restrict__ out, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, int N, int K, int E_alloc,
    int a_div, int reduce_mode, const float* __restrict__ routing_w,
    float* __restrict__ final_out, int topk) {
  constexpr int BN = 16;
  extern __shared__ int8_t sA[];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int n = static_cast<int>(blockIdx.x) * BN + group;
  const bool active = n < N;
  const int e = expert_ids[blockIdx.y];
  if (e < 0 || e >= E_alloc) return;
  const int tile_base = static_cast<int>(blockIdx.y) * MTILE;
  const int total_vec = MTILE * (K / 16);
  for (int v = tid; v < total_vec; v += blockDim.x) {
    const int r = v / (K / 16);
    const int off = v - r * (K / 16);
    const int aid = sorted_ids[tile_base + r];
    if (aid >= 0) {
      const int arow = aid / a_div;
      *reinterpret_cast<uint4*>(sA + r * K + off * 16) =
          *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(arow) * K + off * 16);
    } else {
      *reinterpret_cast<uint4*>(sA + r * K + off * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
  float acc[MTILE];
#pragma unroll
  for (int r = 0; r < MTILE; ++r) acc[r] = 0.0f;
  const int num_chunks = K / 32;
  const float ws = active ? bscale[static_cast<int64_t>(e) * N + n] : 0.0f;
  const int8_t* brow = B + (static_cast<int64_t>(e) * N + n) * K;
  for (int c = lane; c < num_chunks; c += 16) {
    uint4 b0, b1;
    if (active) {
      b0 = *reinterpret_cast<const uint4*>(brow + c * 32);
      b1 = *reinterpret_cast<const uint4*>(brow + c * 32 + 16);
      for (int r = 0; r < MTILE; ++r) {
        const int aid = sorted_ids[tile_base + r];
        if (aid < 0) continue;
        const int arow = aid / a_div;
        const int8_t* ap = sA + r * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d = sdot16_u4(a0, b0, 0) + sdot16_u4(a1, b1, 0);
        acc[r] += static_cast<float>(d) * ws * sx[arow];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < MTILE; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    const int aid = sorted_ids[tile_base + r];
    if (lane == 0 && active && aid >= 0) {
      if (reduce_mode == 0) {
        out[static_cast<int64_t>(aid) * N + n] = v;
      } else if (reduce_mode == 2) {
        out[static_cast<int64_t>(aid) * N + n] = v * routing_w[aid];
      } else {
        const int tok = aid / topk;
        atomicAdd(final_out + static_cast<int64_t>(tok) * N + n, v * routing_w[aid]);
      }
    }
  }
}

// ------------------------- grouped sdot4 Mixed/Fixed reuse -------------------------
template <int MTILE, int FIXED_TAG>
__global__ void grouped_mixed_sdot4_reuse_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scales,
    const float* __restrict__ amax_e, const int8_t* __restrict__ A,
    const float* __restrict__ sx, float* __restrict__ out,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    int N, int K, int E_alloc, int a_div, int reduce_mode,
    const float* __restrict__ routing_w, float* __restrict__ final_out, int topk) {
  constexpr int BN = 16;
  constexpr int G = 32;
  extern __shared__ int8_t sA[];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int n = static_cast<int>(blockIdx.x) * BN + group;
  const bool active = n < N;
  const int e = expert_ids[blockIdx.y];
  if (e < 0 || e >= E_alloc) return;
  const int tile_base = static_cast<int>(blockIdx.y) * MTILE;
  const int total_vec = MTILE * (K / 16);
  for (int v = tid; v < total_vec; v += blockDim.x) {
    const int r = v / (K / 16), off = v - r * (K / 16);
    const int aid = sorted_ids[tile_base + r];
    if (aid >= 0) {
      const int arow = aid / a_div;
      *reinterpret_cast<uint4*>(sA + r * K + off * 16) =
          *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(arow) * K + off * 16);
    } else {
      *reinterpret_cast<uint4*>(sA + r * K + off * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
  float acc[MTILE];
#pragma unroll
  for (int r = 0; r < MTILE; ++r) acc[r] = 0.0f;
  const int ng = K / G;
  const int num_chunks = K / 32;
  const float amax = amax_e[e];
  const float gi = amax / (448.0f * 7.0f);
  const float gf = amax / (448.0f * 6.0f);
  const uint8_t* row_data = data + (static_cast<int64_t>(e) * N + n) * (K / 2);
  const uint8_t* row_sc = scales + (static_cast<int64_t>(e) * N + n) * ng;
  for (int c = lane; c < num_chunks; c += 16) {
    if (active) {
      const uint4 wraw = *reinterpret_cast<const uint4*>(row_data + c * 16);
      uint32_t q[8];
      float eff;
      if constexpr (FIXED_TAG == 0) {
        decode_chunk32_int4(wraw, q);
        const uint8_t sb = row_sc[c];
        eff = gi * e4m3_decode(sb & 0x7Fu);
      } else {
        const uint8_t sb = row_sc[c];
        const int tag = (sb >> 7) & 1;
        decode_chunk32_swar(wraw, tag, q);
        eff = block_scale_mixed(gi, gf, tag, sb);
      }
      const uint4 q0 = make_uint4(q[0], q[1], q[2], q[3]);
      const uint4 q1 = make_uint4(q[4], q[5], q[6], q[7]);
      for (int r = 0; r < MTILE; ++r) {
        const int aid = sorted_ids[tile_base + r];
        if (aid < 0) continue;
        const int arow = aid / a_div;
        const int8_t* ap = sA + r * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int d = sdot16_u4(a0, q0, 0) + sdot16_u4(a1, q1, 0);
        acc[r] += static_cast<float>(d) * eff * sx[arow];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < MTILE; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    const int aid = sorted_ids[tile_base + r];
    if (lane == 0 && active && aid >= 0) {
      if (reduce_mode == 0) out[static_cast<int64_t>(aid) * N + n] = v;
      else if (reduce_mode == 2) out[static_cast<int64_t>(aid) * N + n] = v * routing_w[aid];
      else {
        const int tok = aid / topk;
        atomicAdd(final_out + static_cast<int64_t>(tok) * N + n, v * routing_w[aid]);
      }
    }
  }
}

// ------------------------- grouped W8A8 MMA v2 reuse -------------------------
template <int BM, int BN, int KCHUNK, bool DOUBLE>
__global__ void grouped_mma_w8a8_kernel(
    const int8_t* __restrict__ B, const float* __restrict__ bscale,
    const int8_t* __restrict__ A, const float* __restrict__ sx,
    float* __restrict__ out, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, int N, int K, int E_alloc,
    int a_div, int reduce_mode, const float* __restrict__ routing_w,
    float* __restrict__ final_out, int topk) {
  static_assert(BM % 16 == 0 && BN % 16 == 0, "tiles multiple of 16");
  static_assert((BM / 16) * (BN / 16) == 4, "four wave64 tiles");
  constexpr int STRIDE = KCHUNK + 16;
  constexpr int NBUF = DOUBLE ? 2 : 1;
  __shared__ int8_t sA[NBUF * BM * STRIDE];
  __shared__ int8_t sB[NBUF * BN * STRIDE];
  const int tid = threadIdx.x;
  const int e = expert_ids[blockIdx.y];
  if (e < 0 || e >= E_alloc) return;
  const int tile_idx = static_cast<int>(blockIdx.y);
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int waves_n = BN / 16;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int wave_m = wave / waves_n;
  const int wave_n = wave % waves_n;
  const int arow_l = wave_m * 16 + lane_r;
  const int brow_l = wave_n * 16 + lane_r;
  const int ncol_g = n_base + brow_l;
  const bool vn = ncol_g < N;
  const int crow_l = wave_m * 16 + lane_g * 4;
  const int kvec = KCHUNK / 16;
  const int totalA = BM * kvec;
  const int totalB = BN * kvec;
  i32x4 acc = {0, 0, 0, 0};

  auto load_chunk = [&](int k0, int buf) {
    int8_t* pa = sA + buf * BM * STRIDE;
    int8_t* pb = sB + buf * BN * STRIDE;
    for (int v = tid; v < totalA; v += blockDim.x) {
      const int r = v / kvec, cv = v - r * kvec;
      const int aid = sorted_ids[tile_idx * BM + r];
      uint4 val = make_uint4(0, 0, 0, 0);
      if (aid >= 0) {
        const int arow = aid / a_div;
        val = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(arow) * K + k0 + cv * 16);
      }
      *reinterpret_cast<uint4*>(pa + r * STRIDE + cv * 16) = val;
    }
    for (int v = tid; v < totalB; v += blockDim.x) {
      const int r = v / kvec, cv = v - r * kvec;
      const int gr = n_base + r;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gr < N) val = *reinterpret_cast<const uint4*>(
          B + (static_cast<int64_t>(e) * N + gr) * K + k0 + cv * 16);
      *reinterpret_cast<uint4*>(pb + r * STRIDE + cv * 16) = val;
    }
  };
  auto compute_chunk = [&](int buf) {
    const int8_t* pa = sA + buf * BM * STRIDE + arow_l * STRIDE;
    const int8_t* pb = sB + buf * BN * STRIDE + brow_l * STRIDE;
#pragma unroll
    for (int kk = 0; kk < KCHUNK; kk += 16) {
      const int off = kk + lane_g * 4;
      const int32_t af = *reinterpret_cast<const int32_t*>(pa + off);
      const int32_t bf = vn ? *reinterpret_cast<const int32_t*>(pb + off) : 0;
      acc = mma_i8(af, bf, acc);
    }
  };
  if constexpr (!DOUBLE) {
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      load_chunk(k0, 0); __syncthreads(); compute_chunk(0); __syncthreads();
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
  const float ws = vn ? bscale[static_cast<int64_t>(e) * N + ncol_g] : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m_l = crow_l + i;
    if (m_l >= BM) continue;
    const int aid = sorted_ids[tile_idx * BM + m_l];
    if (aid < 0 || !vn) continue;
    const int arow = aid / a_div;
    const float v = static_cast<float>(acc[i]) * ws * sx[arow];
    if (reduce_mode == 0) out[static_cast<int64_t>(aid) * N + ncol_g] = v;
    else if (reduce_mode == 2) out[static_cast<int64_t>(aid) * N + ncol_g] = v * routing_w[aid];
    else {
      const int tok = aid / topk;
      atomicAdd(final_out + static_cast<int64_t>(tok) * N + ncol_g, v * routing_w[aid]);
    }
  }
}

// ------------------------- grouped Mixed G32 MMA v2 reuse -------------------------
template <int BM, int BN, int KCHUNK, bool DOUBLE>
__global__ void grouped_mma_mixed_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scales,
    const float* __restrict__ amax_e, const int8_t* __restrict__ A,
    const float* __restrict__ sx, float* __restrict__ out,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    int N, int K, int E_alloc, int a_div, int reduce_mode,
    const float* __restrict__ routing_w, float* __restrict__ final_out, int topk) {
  static_assert(BM % 16 == 0 && BN % 16 == 0, "tiles multiple of 16");
  static_assert((BM / 16) * (BN / 16) == 4, "four wave64 tiles");
  static_assert(KCHUNK % 32 == 0, "KCHUNK multiple of 32");
  constexpr int STRIDE = KCHUNK + 16;
  constexpr int NG_CHUNK = KCHUNK / 32;
  constexpr int NBUF = DOUBLE ? 2 : 1;
  __shared__ int8_t sA[NBUF * BM * STRIDE];
  __shared__ int8_t sB[NBUF * BN * STRIDE];
  __shared__ uint8_t sScale[NBUF * BN * NG_CHUNK];
  const int tid = threadIdx.x;
  const int e = expert_ids[blockIdx.y];
  if (e < 0 || e >= E_alloc) return;
  const int tile_idx = static_cast<int>(blockIdx.y);
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int waves_n = BN / 16;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int wave_m = wave / waves_n;
  const int wave_n = wave % waves_n;
  const int arow_l = wave_m * 16 + lane_r;
  const int brow_l = wave_n * 16 + lane_r;
  const int ncol_g = n_base + brow_l;
  const bool vn = ncol_g < N;
  const int crow_l = wave_m * 16 + lane_g * 4;
  const int kvec = KCHUNK / 16;
  const int totalA = BM * kvec;
  const int ng_total = K / 32;
  const float amax = amax_e[e];
  const float gi = amax / (448.0f * 7.0f);
  const float gf = amax / (448.0f * 6.0f);
  float outacc[4] = {0.f, 0.f, 0.f, 0.f};

  auto load_chunk = [&](int k0, int buf) {
    int8_t* pa = sA + buf * BM * STRIDE;
    int8_t* pb = sB + buf * BN * STRIDE;
    uint8_t* psc = sScale + buf * BN * NG_CHUNK;
    for (int v = tid; v < totalA; v += blockDim.x) {
      const int r = v / kvec, cv = v - r * kvec;
      const int aid = sorted_ids[tile_idx * BM + r];
      uint4 val = make_uint4(0, 0, 0, 0);
      if (aid >= 0) {
        const int arow = aid / a_div;
        val = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(arow) * K + k0 + cv * 16);
      }
      *reinterpret_cast<uint4*>(pa + r * STRIDE + cv * 16) = val;
    }
    const int totalBlk = BN * NG_CHUNK;
    for (int task = tid; task < totalBlk; task += blockDim.x) {
      const int r = task / NG_CHUNK;
      const int bc = task - r * NG_CHUNK;
      const int gr = n_base + r;
      const int gblock = k0 / 32 + bc;
      uint4 wraw = make_uint4(0, 0, 0, 0);
      uint8_t sb = 0;
      if (gr < N) {
        wraw = *reinterpret_cast<const uint4*>(
            data + (static_cast<int64_t>(e) * N + gr) * (K / 2) + gblock * 16);
        sb = scales[(static_cast<int64_t>(e) * N + gr) * ng_total + gblock];
      }
      const int tag = (sb >> 7) & 1;
      uint32_t q[8];
      decode_chunk32_swar(wraw, tag, q);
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
        const int32_t af = *reinterpret_cast<const int32_t*>(pa + off);
        const int32_t bf = vn ? *reinterpret_cast<const int32_t*>(pb + off) : 0;
        accg = mma_i8(af, bf, accg);
      }
      const uint8_t sb = vn ? psc[g] : 0;
      const int tag = (sb >> 7) & 1;
      const float eff = vn ? block_scale_mixed(gi, gf, tag, sb) : 0.0f;
      outacc[0] += static_cast<float>(accg[0]) * eff;
      outacc[1] += static_cast<float>(accg[1]) * eff;
      outacc[2] += static_cast<float>(accg[2]) * eff;
      outacc[3] += static_cast<float>(accg[3]) * eff;
    }
  };
  if constexpr (!DOUBLE) {
    for (int k0 = 0; k0 < K; k0 += KCHUNK) {
      load_chunk(k0, 0); __syncthreads(); compute_chunk(0); __syncthreads();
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
    const int m_l = crow_l + i;
    if (m_l >= BM) continue;
    const int aid = sorted_ids[tile_idx * BM + m_l];
    if (aid < 0 || !vn) continue;
    const int arow = aid / a_div;
    const float v = outacc[i] * sx[arow];
    if (reduce_mode == 0) out[static_cast<int64_t>(aid) * N + ncol_g] = v;
    else if (reduce_mode == 2) out[static_cast<int64_t>(aid) * N + ncol_g] = v * routing_w[aid];
    else {
      const int tok = aid / topk;
      atomicAdd(final_out + static_cast<int64_t>(tok) * N + ncol_g, v * routing_w[aid]);
    }
  }
}

}  // namespace

extern "C" {

int launch_grouped_w8a8_sdot4_reuse(
    const void* B, const void* bscale, const void* A, const void* sx,
    void* out, const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int mtile, int a_div,
    int reduce_mode, const void* routing_w, void* final_out, int topk, void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 32 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(num_tiles));
  const size_t shmem = static_cast<size_t>(mtile) * K;
#define RUN_GS(MT) grouped_w8a8_sdot4_reuse_kernel<MT><<<grid, 256, shmem, stream>>>( \
    reinterpret_cast<const int8_t*>(B), reinterpret_cast<const float*>(bscale), \
    reinterpret_cast<const int8_t*>(A), reinterpret_cast<const float*>(sx), \
    reinterpret_cast<float*>(out), reinterpret_cast<const int32_t*>(sorted_ids), \
    reinterpret_cast<const int32_t*>(expert_ids), N, K, E_alloc, a_div, \
    reduce_mode, reinterpret_cast<const float*>(routing_w), \
    reinterpret_cast<float*>(final_out), topk)
  if (mtile == 1) RUN_GS(1); else if (mtile == 2) RUN_GS(2);
  else if (mtile == 4) RUN_GS(4); else if (mtile == 8) RUN_GS(8);
  else if (mtile == 16) RUN_GS(16); else return -3;
#undef RUN_GS
  return static_cast<int>(mcGetLastError());
}

int launch_grouped_mixed_sdot4_reuse(
    const void* data, const void* scales, const void* amax_e, const void* A,
    const void* sx, void* out, const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int mtile, int fixed_tag,
    int a_div, int reduce_mode, const void* routing_w, void* final_out, int topk,
    void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 32 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(num_tiles));
  const size_t shmem = static_cast<size_t>(mtile) * K;
#define RUN_GM(MT, FT) grouped_mixed_sdot4_reuse_kernel<MT, FT><<<grid, 256, shmem, stream>>>( \
    reinterpret_cast<const uint8_t*>(data), reinterpret_cast<const uint8_t*>(scales), \
    reinterpret_cast<const float*>(amax_e), reinterpret_cast<const int8_t*>(A), \
    reinterpret_cast<const float*>(sx), reinterpret_cast<float*>(out), \
    reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const int32_t*>(expert_ids), \
    N, K, E_alloc, a_div, reduce_mode, reinterpret_cast<const float*>(routing_w), \
    reinterpret_cast<float*>(final_out), topk)
#define DSP_GM(MT) do { \
    if (fixed_tag == 0) RUN_GM(MT, 0); else RUN_GM(MT, -1); } while (0)
  if (mtile == 1) DSP_GM(1); else if (mtile == 2) DSP_GM(2);
  else if (mtile == 4) DSP_GM(4); else if (mtile == 8) DSP_GM(8);
  else if (mtile == 16) DSP_GM(16); else return -3;
#undef DSP_GM
#undef RUN_GM
  return static_cast<int>(mcGetLastError());
}

int launch_grouped_mma_w8a8(
    const void* B, const void* bscale, const void* A, const void* sx,
    void* out, const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int config, int a_div,
    int reduce_mode, const void* routing_w, void* final_out, int topk, void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 128 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int8_t* b = reinterpret_cast<const int8_t*>(B);
  const float* bs = reinterpret_cast<const float*>(bscale);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sxp = reinterpret_cast<const float*>(sx);
  float* o = reinterpret_cast<float*>(out);
  const int32_t* sid = reinterpret_cast<const int32_t*>(sorted_ids);
  const int32_t* eid = reinterpret_cast<const int32_t*>(expert_ids);
  const float* rw = reinterpret_cast<const float*>(routing_w);
  float* fo = reinterpret_cast<float*>(final_out);
#define RUN_GMMA(CFG, BM, BN, KC, DBL) do { \
    if (config == (CFG)) { \
      if (K % (KC) != 0) return -2; \
      dim3 grid(static_cast<unsigned>((N + (BN) - 1) / (BN)), static_cast<unsigned>(num_tiles)); \
      grouped_mma_w8a8_kernel<BM, BN, KC, DBL><<<grid, 256, 0, stream>>>( \
          b, bs, a, sxp, o, sid, eid, N, K, E_alloc, a_div, reduce_mode, rw, fo, topk); \
      return static_cast<int>(mcGetLastError()); \
    } } while (0)
  RUN_GMMA(0, 16, 64, 128, true);
  RUN_GMMA(1, 16, 64, 256, true);
  RUN_GMMA(2, 32, 32, 128, true);
  RUN_GMMA(3, 32, 32, 256, true);
#undef RUN_GMMA
  return -3;
}

int launch_grouped_mma_mixed(
    const void* data, const void* scales, const void* amax_e, const void* A,
    const void* sx, void* out, const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int config, int a_div,
    int reduce_mode, const void* routing_w, void* final_out, int topk, void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 128 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(scales);
  const float* am = reinterpret_cast<const float*>(amax_e);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sxp = reinterpret_cast<const float*>(sx);
  float* o = reinterpret_cast<float*>(out);
  const int32_t* sid = reinterpret_cast<const int32_t*>(sorted_ids);
  const int32_t* eid = reinterpret_cast<const int32_t*>(expert_ids);
  const float* rw = reinterpret_cast<const float*>(routing_w);
  float* fo = reinterpret_cast<float*>(final_out);
#define RUN_GMMX(CFG, BM, BN, KC, DBL) do { \
    if (config == (CFG)) { \
      if (K % (KC) != 0) return -2; \
      dim3 grid(static_cast<unsigned>((N + (BN) - 1) / (BN)), static_cast<unsigned>(num_tiles)); \
      grouped_mma_mixed_kernel<BM, BN, KC, DBL><<<grid, 256, 0, stream>>>( \
          d, sc, am, a, sxp, o, sid, eid, N, K, E_alloc, a_div, reduce_mode, rw, fo, topk); \
      return static_cast<int>(mcGetLastError()); \
    } } while (0)
  RUN_GMMX(0, 16, 64, 128, true);
  RUN_GMMX(1, 16, 64, 256, true);
  RUN_GMMX(2, 32, 32, 128, true);
  RUN_GMMX(3, 32, 32, 256, true);
#undef RUN_GMMX
  return -3;
}

}  // extern "C"
