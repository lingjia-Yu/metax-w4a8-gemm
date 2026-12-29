// Stage 5: fair 8-weight/thread decoder adapters for L0 interleaved, L1 separate, L4 aligned.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>
#include "../common/mixed_encoding.cuh"
using namespace mixed_enc;
namespace {
__device__ __forceinline__ uint32_t spread4(uint32_t w) {
  return (w & 0x000Fu) | ((w & 0x00F0u) << 4) | ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
}
__device__ __forceinline__ uint32_t apply_sign_packed(uint32_t mag, uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t nz = (m | (m >> 1) | (m >> 2)) & 0x01010101u;
  const uint32_t negbit = ((c >> 3) & 0x01010101u) & nz;
  const uint32_t negmask = negbit * 0xFFu;
  return (mag ^ negmask) + negbit;
}
__device__ __forceinline__ uint32_t e2m1_packed4(uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t a = (m >> 2) & 0x01010101u;
  const uint32_t b = m & 0x03030303u;
  const uint32_t b3 = (m & (m >> 1)) & 0x01010101u;
  const uint32_t mag = m + (b & (a * 0xFFu)) + ((a & b3) << 1);
  return apply_sign_packed(mag, c);
}
__device__ __forceinline__ void decode_word_swar(uint32_t p, int tag, uint32_t& lo, uint32_t& hi) {
  uint32_t i4lo, i4hi, cblo, cbhi;
  unpack_int4x8_swar(p, i4lo, i4hi);
  cblo = e2m1_packed4(spread4(p & 0xFFFFu));
  cbhi = e2m1_packed4(spread4((p >> 16) & 0xFFFFu));
  const uint32_t mask = 0u - static_cast<uint32_t>(tag & 1);
  lo = (cblo & mask) | (i4lo & ~mask);
  hi = (cbhi & mask) | (i4hi & ~mask);
}
__device__ __forceinline__ uint32_t load_u32_safe(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
template <int G, int LAYOUT>
__global__ void layout_decode_kernel(const uint8_t* __restrict__ packed,
                                     const uint8_t* __restrict__ data,
                                     const uint8_t* __restrict__ scales,
                                     const uint8_t* __restrict__ packed_l4,
                                     int8_t* __restrict__ out, int64_t nthreads) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nthreads) return;
  constexpr int DATA_BYTES = G / 2;
  constexpr int TPB = DATA_BYTES / 4;  // 4 threads/block for G32, 2 for G16
  uint32_t p = 0;
  int tag = 0;
  if constexpr (LAYOUT == 0) {  // L0 17/9-byte interleaved
    const int64_t b = tid / TPB;
    const int sub = static_cast<int>(tid % TPB);
    const uint8_t* base = packed + b * (DATA_BYTES + 1);
    p = load_u32_safe(base + sub * 4);
    tag = (base[DATA_BYTES] >> 7) & 1;
  } else if constexpr (LAYOUT == 1) {  // L1 separate
    const int64_t b = tid / TPB;
    const int sub = static_cast<int>(tid % TPB);
    p = *reinterpret_cast<const uint32_t*>(data + b * DATA_BYTES + sub * 4);
    tag = (scales[b] >> 7) & 1;
  } else {  // L4 20/12-byte aligned interleaved
    const int64_t b = tid / TPB;
    const int sub = static_cast<int>(tid % TPB);
    const uint8_t* base = packed_l4 + b * (G == 32 ? 20 : 12);
    p = *reinterpret_cast<const uint32_t*>(base + sub * 4);
    tag = (base[DATA_BYTES] >> 7) & 1;
  }
  uint32_t lo, hi;
  decode_word_swar(p, tag, lo, hi);
  *reinterpret_cast<uint2*>(out + tid * 8) = make_uint2(lo, hi);
}
}  // namespace
extern "C" {
int launch_layout_decode(const void* l0, const void* l1_data, const void* l1_scales,
                         const void* l4, void* out, int N, int K, int G, int layout,
                         void* stream_ptr) {
  if (N <= 0 || K <= 0 || (K % G) != 0 || (G != 16 && G != 32)) return -1;
  if (K % 8 != 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int64_t nthreads = static_cast<int64_t>(N) * (K / 8);
  const int64_t blocks = (nthreads + 255) / 256;
  const uint8_t* p0 = reinterpret_cast<const uint8_t*>(l0);
  const uint8_t* d1 = reinterpret_cast<const uint8_t*>(l1_data);
  const uint8_t* s1 = reinterpret_cast<const uint8_t*>(l1_scales);
  const uint8_t* p4 = reinterpret_cast<const uint8_t*>(l4);
  int8_t* o = reinterpret_cast<int8_t*>(out);
#define RUN_L(GV, LV) layout_decode_kernel<GV, LV><<<blocks, 256, 0, stream>>>(p0, d1, s1, p4, o, nthreads)
  if (G == 32) {
    if (layout == 0) RUN_L(32, 0); else if (layout == 1) RUN_L(32, 1); else if (layout == 2) RUN_L(32, 2); else return -2;
  } else {
    if (layout == 0) RUN_L(16, 0); else if (layout == 1) RUN_L(16, 1); else if (layout == 2) RUN_L(16, 2); else return -2;
  }
#undef RUN_L
  return static_cast<int>(mcGetLastError());
}
}  // extern "C"
