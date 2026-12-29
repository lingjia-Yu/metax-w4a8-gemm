// Issue #89 Stage 3 low-cost FP4/Mixed decoder variants (G32, simple 8-weight/thread mapping).
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

#include <cstdint>

#include "../common/mixed_encoding.cuh"

using namespace mixed_enc;

namespace {

__device__ __constant__ int8_t kOptLut[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ uint32_t pack4i(int a, int b, int c, int d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t spread4_nibbles(uint32_t w) {
  return ((w & 0x000Fu)) | ((w & 0x00F0u) << 4) |
         ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
}

// Packed SWAR FP4 decode: bytes in c are codes 0..15 (low nibble order).
__device__ __forceinline__ uint32_t fp4_packed4(uint32_t c) {
  const uint32_t m = c & 0x07070707u;
  const uint32_t a = (m >> 2) & 0x01010101u;
  const uint32_t b = m & 0x03030303u;
  const uint32_t b3 = (m & (m >> 1)) & 0x01010101u;
  const uint32_t amask = a * 0xFFu;                    // 0xFF per byte if a=1
  const uint32_t extra7 = (a & b3) << 1;               // +2 for m==7
  const uint32_t mag = m + (b & amask) + extra7;       // [0,1,2,3,4,6,8,12]
  const uint32_t nz = (m | (m >> 1) | (m >> 2)) & 0x01010101u;
  const uint32_t negbit = ((c >> 3) & 0x01010101u) & nz;  // suppress -0 carry
  const uint32_t negmask = negbit * 0xFFu;
  return (mag ^ negmask) + negbit;                     // signed two's-complement bytes
}

__device__ __forceinline__ void fp4_swar8(uint32_t p, uint32_t& lo, uint32_t& hi) {
  lo = fp4_packed4(spread4_nibbles(p & 0xFFFFu));
  hi = fp4_packed4(spread4_nibbles((p >> 16) & 0xFFFFu));
}

__device__ __forceinline__ void fp4_arith8(uint32_t p, uint32_t& lo, uint32_t& hi) {
  int8_t v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int code = (p >> (4 * i)) & 15;
    const int m = code & 7;
    const int a = (m >> 2) & 1;
    const int b = m & 3;
    const int mag = m + a * b + ((m == 7) ? 2 : 0);
    const int val = (code & 8) ? -mag : mag;
    v[i] = static_cast<int8_t>(val);
  }
  lo = pack4i(v[0], v[1], v[2], v[3]);
  hi = pack4i(v[4], v[5], v[6], v[7]);
}

// METHOD:
// 0 = LDS LUT, 1 = branch + arith FP4, 2 = branchless dual SWAR mask,
// 3 = branch + packed SWAR FP4, 4 = branch + arith scalar FP4, 5 = register array LUT
template <int METHOD>
__global__ void opt_decode_kernel(const uint8_t* __restrict__ data,
                                  const uint8_t* __restrict__ scales,
                                  int8_t* __restrict__ out, int64_t nthreads) {
  __shared__ int8_t s_lut[32];
  if constexpr (METHOD == 0) {
    if (threadIdx.x < 32) s_lut[threadIdx.x] = kOptLut[threadIdx.x];
    __syncthreads();
  }
  int8_t reg_lut[32];
  if constexpr (METHOD == 5) {
#pragma unroll
    for (int i = 0; i < 32; ++i) reg_lut[i] = kOptLut[i];
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nthreads) return;
  const uint32_t p = *reinterpret_cast<const uint32_t*>(data + tid * 4);
  const uint8_t sb = scales[tid / 4];
  const int tag = (sb >> 7) & 1;
  uint32_t lo = 0, hi = 0;
  if constexpr (METHOD == 0) {
    int8_t v[8];
    const int base = tag << 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s_lut[base | ((p >> (4 * i)) & 15)];
    lo = pack4i(v[0], v[1], v[2], v[3]);
    hi = pack4i(v[4], v[5], v[6], v[7]);
  } else if constexpr (METHOD == 1 || METHOD == 4) {
    if (tag == 0) {
      unpack_int4x8_swar(p, lo, hi);
    } else {
      fp4_arith8(p, lo, hi);
    }
  } else if constexpr (METHOD == 2) {
    uint32_t i4_lo, i4_hi, f4_lo, f4_hi;
    unpack_int4x8_swar(p, i4_lo, i4_hi);
    fp4_swar8(p, f4_lo, f4_hi);
    const uint32_t mask = 0u - static_cast<uint32_t>(tag);
    lo = (f4_lo & mask) | (i4_lo & ~mask);
    hi = (f4_hi & mask) | (i4_hi & ~mask);
  } else if constexpr (METHOD == 3) {
    if (tag == 0) {
      unpack_int4x8_swar(p, lo, hi);
    } else {
      fp4_swar8(p, lo, hi);
    }
  } else {
    int8_t v[8];
    const int base = tag << 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = reg_lut[base | ((p >> (4 * i)) & 15)];
    lo = pack4i(v[0], v[1], v[2], v[3]);
    hi = pack4i(v[4], v[5], v[6], v[7]);
  }
  *reinterpret_cast<uint2*>(out + tid * 8) = make_uint2(lo, hi);
}

}  // namespace

extern "C" {

int launch_opt_decode(const void* data, const void* scales, void* out,
                      int64_t nweights, int method, void* stream_ptr) {
  if (nweights <= 0 || (nweights % 32) != 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int64_t nthreads = nweights / 8;
  const int64_t blocks = (nthreads + 255) / 256;
  const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
  const uint8_t* s = reinterpret_cast<const uint8_t*>(scales);
  int8_t* o = reinterpret_cast<int8_t*>(out);
  switch (method) {
    case 0: opt_decode_kernel<0><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    case 1: opt_decode_kernel<1><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    case 2: opt_decode_kernel<2><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    case 3: opt_decode_kernel<3><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    case 4: opt_decode_kernel<4><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    case 5: opt_decode_kernel<5><<<blocks, 256, 0, stream>>>(d, s, o, nthreads); break;
    default: return -2;
  }
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
