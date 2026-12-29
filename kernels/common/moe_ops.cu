// Experiment 6: native activation quantization, SiLU*Up fusion, weighted reduce.
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ int quant_i8(float x, float inv_scale, bool nz) {
  if (!nz) return 0;
  float v = rintf(x * inv_scale);
  if (v > 127.0f) v = 127.0f;
  if (v < -127.0f) v = -127.0f;
  return static_cast<int>(v);
}

__device__ __forceinline__ float quant_i8_div(float x, float scale) {
  float v = rintf(x / scale);
  if (v > 127.0f) v = 127.0f;
  if (v < -127.0f) v = -127.0f;
  return v;
}

// Q2: per-token symmetric INT8 quantization, exact same math as
// PyTorch quantize_activation_symmetric (amax/127, round-to-even, clamp, zero-safe).
__global__ void quant_act_i8_kernel(const float* __restrict__ X,
                                    int8_t* __restrict__ Q,
                                    float* __restrict__ S,
                                    int M, int K) {
  __shared__ float smax[256];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const float* xr = X + static_cast<int64_t>(row) * K;
  float amax = 0.0f;
  for (int k = tid; k < K; k += blockDim.x) {
    const float a = fabsf(xr[k]);
    if (a > amax) amax = a;
  }
  smax[tid] = amax;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
    __syncthreads();
  }
  const float inv127 = 1.0f / 127.0f; const float scale = smax[0] * inv127;
  if (tid == 0) S[row] = scale;
  const bool nz = scale > 0.0f;
  int8_t* qr = Q + static_cast<int64_t>(row) * K;
  if (nz) {
    for (int k = tid; k < K; k += blockDim.x) {
      qr[k] = static_cast<int8_t>(static_cast<int>(quant_i8_div(xr[k], scale)));
    }
  } else {
    for (int k = tid; k < K; k += blockDim.x) qr[k] = 0;
  }
}

// Q5/Q2 with K padded: also supports uint16 input? Not needed.

// H1: SiLU(gate) * up, float32 output, one thread per element.
__global__ void silu_mul_kernel(const float* __restrict__ G,
                                const float* __restrict__ U,
                                float* __restrict__ D, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = G[i];
  const float s = 1.0f / (1.0f + expf(-g));
  D[i] = g * s * U[i];
}

// H2/H3: fused SiLU(gate)*up; computes row amax, optionally outputs float D and/or
// INT8 quantized qd [R,K] + per-row scale sd [R]. Uses shared buffer for D (LDS).
__global__ void silu_mul_quant_kernel(const float* __restrict__ G,
                                      const float* __restrict__ U,
                                      float* __restrict__ D_out,
                                      int8_t* __restrict__ Q_out,
                                      float* __restrict__ S_out,
                                      float* __restrict__ AMAX_out,
                                      int R, int K, int write_float, int write_quant) {
  extern __shared__ float sD[];
  __shared__ float smax[256];
  const int row = blockIdx.x;
  if (row >= R) return;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(row) * K;
  float amax = 0.0f;
  for (int k = tid; k < K; k += blockDim.x) {
    const float g = G[base + k];
    const float u = U[base + k];
    const float s = 1.0f / (1.0f + expf(-g));
    const float d = g * s * u;
    sD[k] = d;
    if (write_float) D_out[base + k] = d;
    const float a = fabsf(d);
    if (a > amax) amax = a;
  }
  smax[tid] = amax;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
    __syncthreads();
  }
  const float amax_row = smax[0];
  if (tid == 0) {
    if (AMAX_out) AMAX_out[row] = amax_row;
    if (write_quant) { const float inv127 = 1.0f / 127.0f; S_out[row] = amax_row * inv127; }
  }
  if (write_quant) {
    const float inv127 = 1.0f / 127.0f; const float scale = amax_row * inv127;
    const bool nz = scale > 0.0f;
    int8_t* qr = Q_out + base;
    if (nz) {
      for (int k = tid; k < K; k += blockDim.x) {
        const float v = sD[k] / scale;
        qr[k] = static_cast<int8_t>(static_cast<int>(rintf(v)));
      }
    } else {
      for (int k = tid; k < K; k += blockDim.x) qr[k] = 0;
    }
  }
}

// Weighted reduce R2: out[token,N] = sum_{k<topk} down[token*topk+k,N] * w[token,k]
// Also supports weights_applied=1 to just sum (R3).
template <int TOPK, bool WEIGHTS_APPLIED>
__global__ void weighted_reduce_kernel(const float* __restrict__ down,
                                       const float* __restrict__ tw,
                                       float* __restrict__ out,
                                       int M, int N) {
  const int m = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || n >= N) return;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int64_t idx = (static_cast<int64_t>(m) * TOPK + k) * N + n;
    float v = down[idx];
    if constexpr (!WEIGHTS_APPLIED) v *= tw[m * TOPK + k];
    acc += v;
  }
  out[static_cast<int64_t>(m) * N + n] = acc;
}

// E7 masked weighted reduce: skip invalid expert IDs (dropped/zero contribution).
template <int TOPK>
__global__ void weighted_reduce_masked_kernel(const float* __restrict__ down,
                                              const float* __restrict__ tw,
                                              const int32_t* __restrict__ tids,
                                              float* __restrict__ out,
                                              int M, int N, int E_alloc) {
  const int m = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || n >= N) return;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int e = tids[m * TOPK + k];
    if (e < 0 || e >= E_alloc) continue;
    const int64_t idx = (static_cast<int64_t>(m) * TOPK + k) * N + n;
    acc += down[idx] * tw[m * TOPK + k];
  }
  out[static_cast<int64_t>(m) * N + n] = acc;
}

}  // namespace

extern "C" {

int launch_quant_act_i8(const void* X, void* Q, void* S, int M, int K, void* stream_ptr) {
  if (M <= 0 || K <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  quant_act_i8_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const float*>(X), reinterpret_cast<int8_t*>(Q),
      reinterpret_cast<float*>(S), M, K);
  return static_cast<int>(mcGetLastError());
}

int launch_silu_mul(const void* G, const void* U, void* D, int64_t n, void* stream_ptr) {
  if (n <= 0) return 0;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int64_t blocks = (n + 255) / 256;
  silu_mul_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      reinterpret_cast<const float*>(G), reinterpret_cast<const float*>(U),
      reinterpret_cast<float*>(D), n);
  return static_cast<int>(mcGetLastError());
}

int launch_silu_mul_quant(const void* G, const void* U, void* D, void* Q, void* S,
                          void* AMAX, int R, int K, int write_float, int write_quant,
                          void* stream_ptr) {
  if (R <= 0 || K <= 0 || K > 4096) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const size_t shmem = static_cast<size_t>(K) * sizeof(float);
  silu_mul_quant_kernel<<<R, 256, shmem, stream>>>(
      reinterpret_cast<const float*>(G), reinterpret_cast<const float*>(U),
      reinterpret_cast<float*>(D), reinterpret_cast<int8_t*>(Q),
      reinterpret_cast<float*>(S), reinterpret_cast<float*>(AMAX),
      R, K, write_float, write_quant);
  return static_cast<int>(mcGetLastError());
}

int launch_weighted_reduce_masked(const void* down, const void* tw, const void* tids,
                                  void* out, int M, int N, int topk, int E_alloc,
                                  void* stream_ptr) {
  if (M <= 0 || N <= 0 || topk != 8) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
  weighted_reduce_masked_kernel<8><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const float*>(down), reinterpret_cast<const float*>(tw),
      reinterpret_cast<const int32_t*>(tids), reinterpret_cast<float*>(out), M, N, E_alloc);
  return static_cast<int>(mcGetLastError());
}

int launch_weighted_reduce(const void* down, const void* tw, void* out, int M, int N,
                           int topk, int weights_applied, void* stream_ptr) {
  if (M <= 0 || N <= 0 || topk != 8) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
  if (weights_applied)
    weighted_reduce_kernel<8, true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(down), reinterpret_cast<const float*>(tw),
        reinterpret_cast<float*>(out), M, N);
  else
    weighted_reduce_kernel<8, false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(down), reinterpret_cast<const float*>(tw),
        reinterpret_cast<float*>(out), M, N);
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
