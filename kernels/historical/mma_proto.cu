// Stage 6.3: C550 INT8 MMA prototype for W8A8 and Mixed INT4/FP4 G32/G16 W4A8.
// Uses __builtin_mxc_mma_16x16x16i8 (Wave64 16x16x16 I8 atom from mma_atom.cuh).
// One Wave64 computes a 16x16 output tile; groups of 32 (G32) or 16 (G16) are
// accumulated in INT32 by MMA then scaled into FP32 before the next group.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

#include <cstdint>

#include "../common/mixed_encoding.cuh"

using namespace mixed_enc;
using i32x4 = __NATIVE_VECTOR__(4, int32_t);

namespace {

__device__ __forceinline__ i32x4 mma_16x16x16_i8(int32_t a, int32_t b, i32x4 acc) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_mma_16x16x16i8(a, b, acc);
#else
  (void)a; (void)b; return acc;
#endif
}

__device__ __forceinline__ int32_t decode4_mixed(uint16_t raw, int tag) {
  uint32_t out = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int code = (raw >> (4 * i)) & 15;
    const int v = (tag == 0) ? int4_from_code(code) : fp4_int_from_code(code);
    out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (8 * i));
  }
  return static_cast<int32_t>(out);
}

__device__ __forceinline__ float block_eff(float amax, int tag, uint8_t sb) {
  const float g_i = amax / (448.0f * 7.0f);
  const float g_f = amax / (448.0f * 6.0f);
  const float e4 = e4m3_decode(sb & 0x7Fu);
  return tag ? (g_f * e4 * 0.5f) : (g_i * e4);
}

template <int G>
__global__ void mma_mixed_kernel(const uint8_t* __restrict__ data,
                                 const uint8_t* __restrict__ scales,
                                 const int8_t* __restrict__ A,
                                 const float* __restrict__ sx,
                                 float* __restrict__ out, int M, int N, int K,
                                 float amax) {
  static_assert(G == 16 || G == 32, "G32/G16 only");
  const int lane = threadIdx.x;  // one wave = 64 threads
  if (lane >= 64) return;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int tile_n = static_cast<int>(blockIdx.x) * 16;
  const int tile_m = static_cast<int>(blockIdx.y) * 16;
  const int ncol = tile_n + lane_r;          // B column and C column owned by this lane
  const int arow = tile_m + lane_r;          // A row fragment loaded by this lane
  const int crow_base = tile_m + lane_g * 4; // C rows owned by this lane
  const int ng = K / G;
  constexpr int SUBS = G / 16;               // 2 for G32, 1 for G16
  const float g_i = amax / (448.0f * 7.0f);
  const float g_f = amax / (448.0f * 6.0f);
  float outacc[4] = {0.f, 0.f, 0.f, 0.f};
  const uint8_t* row_data = data + static_cast<int64_t>(ncol) * (K / 2);
  const uint8_t* row_sc = scales + static_cast<int64_t>(ncol) * ng;
  for (int grp = 0; grp < ng; ++grp) {
    i32x4 acc = {0, 0, 0, 0};
    int tag = 0;
    float eff = 0.0f;
    if (ncol < N) {
      const uint8_t sb = row_sc[grp];
      tag = (sb >> 7) & 1;
      const float e4 = e4m3_decode(sb & 0x7Fu);
      eff = tag ? (g_f * e4 * 0.5f) : (g_i * e4);
    }
#pragma unroll
    for (int sub = 0; sub < SUBS; ++sub) {
      const int kbase = grp * G + sub * 16 + lane_g * 4;
      int32_t af = 0;
      if (arow < M) {
        af = *reinterpret_cast<const int32_t*>(A + static_cast<int64_t>(arow) * K + kbase);
      }
      int32_t bf = 0;
      if (ncol < N) {
        const int byte_off = kbase / 2;  // 4 nibbles = 2 bytes
        const uint16_t raw = static_cast<uint16_t>(row_data[byte_off]) |
                             (static_cast<uint16_t>(row_data[byte_off + 1]) << 8);
        bf = decode4_mixed(raw, tag);
      }
      acc = mma_16x16x16_i8(af, bf, acc);
    }
    outacc[0] += static_cast<float>(acc[0]) * eff;
    outacc[1] += static_cast<float>(acc[1]) * eff;
    outacc[2] += static_cast<float>(acc[2]) * eff;
    outacc[3] += static_cast<float>(acc[3]) * eff;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = crow_base + i;
    if (r < M && ncol < N) out[static_cast<int64_t>(r) * N + ncol] = outacc[i] * sx[r];
  }
}

__global__ void mma_w8a8_kernel(const int8_t* __restrict__ A,
                                const int8_t* __restrict__ B,
                                const float* __restrict__ bs,
                                const float* __restrict__ sx,
                                float* __restrict__ out, int M, int N, int K) {
  const int lane = threadIdx.x;
  if (lane >= 64) return;
  const int lane_r = lane & 15;
  const int lane_g = lane >> 4;
  const int tile_n = static_cast<int>(blockIdx.x) * 16;
  const int tile_m = static_cast<int>(blockIdx.y) * 16;
  const int ncol = tile_n + lane_r;
  const int arow = tile_m + lane_r;
  const int crow_base = tile_m + lane_g * 4;
  i32x4 acc = {0, 0, 0, 0};
  for (int k = 0; k < K; k += 16) {
    const int kbase = k + lane_g * 4;
    int32_t af = 0, bf = 0;
    if (arow < M) af = *reinterpret_cast<const int32_t*>(A + static_cast<int64_t>(arow) * K + kbase);
    if (ncol < N) bf = *reinterpret_cast<const int32_t*>(B + static_cast<int64_t>(ncol) * K + kbase);
    acc = mma_16x16x16_i8(af, bf, acc);
  }
  const float scale = (ncol < N) ? bs[ncol] : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = crow_base + i;
    if (r < M && ncol < N) out[static_cast<int64_t>(r) * N + ncol] = static_cast<float>(acc[i]) * scale * sx[r];
  }
}

}  // namespace

extern "C" {

int launch_mma_mixed(const void* data, const void* scales, const void* A,
                     const void* sx, void* out, int M, int N, int K, int G,
                     float amax, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || (G != 16 && G != 32) ||
      (K % G) != 0)
    return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>((M + 15) / 16));
  if (G == 32)
    mma_mixed_kernel<32><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(data), reinterpret_cast<const uint8_t*>(scales),
        reinterpret_cast<const int8_t*>(A), reinterpret_cast<const float*>(sx),
        reinterpret_cast<float*>(out), M, N, K, amax);
  else
    mma_mixed_kernel<16><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(data), reinterpret_cast<const uint8_t*>(scales),
        reinterpret_cast<const int8_t*>(A), reinterpret_cast<const float*>(sx),
        reinterpret_cast<float*>(out), M, N, K, amax);
  return static_cast<int>(mcGetLastError());
}

int launch_mma_w8a8(const void* A, const void* B, const void* bs, const void* sx,
                    void* out, int M, int N, int K, void* stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K % 16) != 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>((M + 15) / 16));
  mma_w8a8_kernel<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const int8_t*>(A), reinterpret_cast<const int8_t*>(B),
      reinterpret_cast<const float*>(bs), reinterpret_cast<const float*>(sx),
      reinterpret_cast<float*>(out), M, N, K);
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
