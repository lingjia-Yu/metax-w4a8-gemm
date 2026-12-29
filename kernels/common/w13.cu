// Experiment 7: fused Gate+Up (W13) kernels for W8A8 sdot4 and MMA v2.
// F3: shared activation LDS dual accumulator -> out_gate/out_up
// F4: same + fused SiLU*Up epilogue -> float D
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>
#include <cmath>

namespace {

using i32x4 = __NATIVE_VECTOR__(4, int32_t);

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
__device__ __forceinline__ i32x4 mma_i8(int32_t a, int32_t b, i32x4 acc) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_mma_16x16x16i8(a, b, acc);
#else
  (void)a; (void)b; return acc;
#endif
}

// ---------------- sdot4 W13 dual-accumulator ----------------
template <int MTILE, int MODE>
__global__ void grouped_w13_w8a8_sdot4_kernel(
    const int8_t* __restrict__ Bg, const float* __restrict__ sg,
    const int8_t* __restrict__ Bu, const float* __restrict__ su,
    const int8_t* __restrict__ A, const float* __restrict__ sx,
    float* __restrict__ out_g, float* __restrict__ out_u,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    int N, int K, int E_alloc, int a_div) {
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
  float accg[MTILE], accu[MTILE];
#pragma unroll
  for (int r = 0; r < MTILE; ++r) { accg[r] = 0.0f; accu[r] = 0.0f; }
  const int num_chunks = K / 32;
  const float wsg = active ? sg[static_cast<int64_t>(e) * N + n] : 0.0f;
  const float wsu = active ? su[static_cast<int64_t>(e) * N + n] : 0.0f;
  const int8_t* browg = Bg + (static_cast<int64_t>(e) * N + n) * K;
  const int8_t* browu = Bu + (static_cast<int64_t>(e) * N + n) * K;
  for (int c = lane; c < num_chunks; c += 16) {
    if (active) {
      const uint4 bg0 = *reinterpret_cast<const uint4*>(browg + c * 32);
      const uint4 bg1 = *reinterpret_cast<const uint4*>(browg + c * 32 + 16);
      const uint4 bu0 = *reinterpret_cast<const uint4*>(browu + c * 32);
      const uint4 bu1 = *reinterpret_cast<const uint4*>(browu + c * 32 + 16);
      for (int r = 0; r < MTILE; ++r) {
        const int aid = sorted_ids[tile_base + r];
        if (aid < 0) continue;
        const int arow = aid / a_div;
        const int8_t* ap = sA + r * K + c * 32;
        const uint4 a0 = *reinterpret_cast<const uint4*>(ap);
        const uint4 a1 = *reinterpret_cast<const uint4*>(ap + 16);
        const int dg = sdot16_u4(a0, bg0, 0) + sdot16_u4(a1, bg1, 0);
        const int du = sdot16_u4(a0, bu0, 0) + sdot16_u4(a1, bu1, 0);
        accg[r] += static_cast<float>(dg) * wsg * sx[arow];
        accu[r] += static_cast<float>(du) * wsu * sx[arow];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < MTILE; ++r) {
    float vg = accg[r], vu = accu[r];
    vg += __shfl_xor_sync(0xffffffffffffffffULL, vg, 8);
    vg += __shfl_xor_sync(0xffffffffffffffffULL, vg, 4);
    vg += __shfl_xor_sync(0xffffffffffffffffULL, vg, 2);
    vg += __shfl_xor_sync(0xffffffffffffffffULL, vg, 1);
    vu += __shfl_xor_sync(0xffffffffffffffffULL, vu, 8);
    vu += __shfl_xor_sync(0xffffffffffffffffULL, vu, 4);
    vu += __shfl_xor_sync(0xffffffffffffffffULL, vu, 2);
    vu += __shfl_xor_sync(0xffffffffffffffffULL, vu, 1);
    const int aid = sorted_ids[tile_base + r];
    if (lane == 0 && active && aid >= 0) {
      if constexpr (MODE == 0) {
        out_g[static_cast<int64_t>(aid) * N + n] = vg;
        out_u[static_cast<int64_t>(aid) * N + n] = vu;
      } else {
        const float s = 1.0f / (1.0f + expf(-vg));
        out_g[static_cast<int64_t>(aid) * N + n] = vg * s * vu;
      }
    }
  }
}

// ---------------- F2: single launch, split outputs, no shared A reuse ----------------
template <int MTILE>
__global__ void grouped_w13_split_sdot4_kernel(
    const int8_t* __restrict__ Bg, const float* __restrict__ sg,
    const int8_t* __restrict__ Bu, const float* __restrict__ su,
    const int8_t* __restrict__ A, const float* __restrict__ sx,
    float* __restrict__ out_g, float* __restrict__ out_u,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    int N, int K, int E_alloc, int a_div) {
  constexpr int BN = 16;
  extern __shared__ int8_t sA[];
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int lane = tid & 15;
  const int ntot = static_cast<int>(blockIdx.x) * BN + group;
  const bool is_up = ntot >= N;
  const int n = is_up ? (ntot - N) : ntot;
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
  const float ws = active ? (is_up ? su[static_cast<int64_t>(e) * N + n]
                                   : sg[static_cast<int64_t>(e) * N + n]) : 0.0f;
  const int8_t* brow = (is_up ? Bu : Bg) + (static_cast<int64_t>(e) * N + n) * K;
  float* outp = is_up ? out_u : out_g;
  for (int c = lane; c < num_chunks; c += 16) {
    if (active) {
      const uint4 b0 = *reinterpret_cast<const uint4*>(brow + c * 32);
      const uint4 b1 = *reinterpret_cast<const uint4*>(brow + c * 32 + 16);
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
    if (lane == 0 && active && aid >= 0) outp[static_cast<int64_t>(aid) * N + n] = v;
  }
}

// ---------------- MMA v2 W13 dual-accumulator ----------------
template <int BM, int BN, int KCHUNK, bool DOUBLE, int MODE>
__global__ void grouped_w13_w8a8_mma_kernel(
    const int8_t* __restrict__ Bg, const float* __restrict__ sg,
    const int8_t* __restrict__ Bu, const float* __restrict__ su,
    const int8_t* __restrict__ A, const float* __restrict__ sx,
    float* __restrict__ out_g, float* __restrict__ out_u,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    int N, int K, int E_alloc, int a_div) {
  static_assert(BM % 16 == 0 && BN % 16 == 0, "tiles multiple of 16");
  static_assert((BM / 16) * (BN / 16) == 4, "four wave64 tiles");
  constexpr int STRIDE = KCHUNK + 16;
  constexpr int NBUF = DOUBLE ? 2 : 1;
  __shared__ int8_t sA[NBUF * BM * STRIDE];
  __shared__ int8_t sBg[NBUF * BN * STRIDE];
  __shared__ int8_t sBu[NBUF * BN * STRIDE];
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
  i32x4 accg = {0, 0, 0, 0};
  i32x4 accu = {0, 0, 0, 0};

  auto load_chunk = [&](int k0, int buf) {
    int8_t* pa = sA + buf * BM * STRIDE;
    int8_t* pbg = sBg + buf * BN * STRIDE;
    int8_t* pbu = sBu + buf * BN * STRIDE;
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
      uint4 vg = make_uint4(0, 0, 0, 0);
      uint4 vu = make_uint4(0, 0, 0, 0);
      if (gr < N) {
        const int64_t off = (static_cast<int64_t>(e) * N + gr) * K + k0 + cv * 16;
        vg = *reinterpret_cast<const uint4*>(Bg + off);
        vu = *reinterpret_cast<const uint4*>(Bu + off);
      }
      *reinterpret_cast<uint4*>(pbg + r * STRIDE + cv * 16) = vg;
      *reinterpret_cast<uint4*>(pbu + r * STRIDE + cv * 16) = vu;
    }
  };
  auto compute_chunk = [&](int buf) {
    const int8_t* pa = sA + buf * BM * STRIDE + arow_l * STRIDE;
    const int8_t* pbg = sBg + buf * BN * STRIDE + brow_l * STRIDE;
    const int8_t* pbu = sBu + buf * BN * STRIDE + brow_l * STRIDE;
#pragma unroll
    for (int kk = 0; kk < KCHUNK; kk += 16) {
      const int off = kk + lane_g * 4;
      const int32_t af = *reinterpret_cast<const int32_t*>(pa + off);
      const int32_t bfg = vn ? *reinterpret_cast<const int32_t*>(pbg + off) : 0;
      const int32_t bfu = vn ? *reinterpret_cast<const int32_t*>(pbu + off) : 0;
      accg = mma_i8(af, bfg, accg);
      accu = mma_i8(af, bfu, accu);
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
  const float wsg = vn ? sg[static_cast<int64_t>(e) * N + ncol_g] : 0.0f;
  const float wsu = vn ? su[static_cast<int64_t>(e) * N + ncol_g] : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m_l = crow_l + i;
    if (m_l >= BM) continue;
    const int aid = sorted_ids[tile_idx * BM + m_l];
    if (aid < 0 || !vn) continue;
    const int arow = aid / a_div;
    const float vg = static_cast<float>(accg[i]) * wsg * sx[arow];
    const float vu = static_cast<float>(accu[i]) * wsu * sx[arow];
    if constexpr (MODE == 0) {
      out_g[static_cast<int64_t>(aid) * N + ncol_g] = vg;
      out_u[static_cast<int64_t>(aid) * N + ncol_g] = vu;
    } else {
      const float s = 1.0f / (1.0f + expf(-vg));
      out_g[static_cast<int64_t>(aid) * N + ncol_g] = vg * s * vu;
    }
  }
}

}  // namespace

extern "C" {

int launch_grouped_w13_w8a8_sdot4(
    const void* Bg, const void* sg, const void* Bu, const void* su,
    const void* A, const void* sx, void* out_g, void* out_u,
    const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int mtile, int a_div, int mode, void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 32 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(num_tiles));
  const size_t shmem = static_cast<size_t>(mtile) * K;
#define RUN_W13S(MT, MD) grouped_w13_w8a8_sdot4_kernel<MT, MD><<<grid, 256, shmem, stream>>>( \
    reinterpret_cast<const int8_t*>(Bg), reinterpret_cast<const float*>(sg), \
    reinterpret_cast<const int8_t*>(Bu), reinterpret_cast<const float*>(su), \
    reinterpret_cast<const int8_t*>(A), reinterpret_cast<const float*>(sx), \
    reinterpret_cast<float*>(out_g), reinterpret_cast<float*>(out_u), \
    reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const int32_t*>(expert_ids), \
    N, K, E_alloc, a_div)
#define DSP_W13S(MT) do { \
    if (mode == 0) RUN_W13S(MT, 0); else RUN_W13S(MT, 1); } while (0)
  if (mtile == 1) DSP_W13S(1); else if (mtile == 2) DSP_W13S(2);
  else if (mtile == 4) DSP_W13S(4); else if (mtile == 8) DSP_W13S(8);
  else if (mtile == 16) DSP_W13S(16); else return -3;
#undef DSP_W13S
#undef RUN_W13S
  return static_cast<int>(mcGetLastError());
}

int launch_grouped_w13_w8a8_split(
    const void* Bg, const void* sg, const void* Bu, const void* su,
    const void* A, const void* sx, void* out_g, void* out_u,
    const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int mtile, int a_div, int mode, void* stream_ptr) {
  (void)mode;
  if (N <= 0 || K <= 0 || K % 32 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  dim3 grid(static_cast<unsigned>((2 * N + 15) / 16), static_cast<unsigned>(num_tiles));
  const size_t shmem = static_cast<size_t>(mtile) * K;
#define RUN_W13SP(MT) grouped_w13_split_sdot4_kernel<MT><<<grid, 256, shmem, stream>>>( \
    reinterpret_cast<const int8_t*>(Bg), reinterpret_cast<const float*>(sg), \
    reinterpret_cast<const int8_t*>(Bu), reinterpret_cast<const float*>(su), \
    reinterpret_cast<const int8_t*>(A), reinterpret_cast<const float*>(sx), \
    reinterpret_cast<float*>(out_g), reinterpret_cast<float*>(out_u), \
    reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const int32_t*>(expert_ids), \
    N, K, E_alloc, a_div)
  if (mtile == 1) RUN_W13SP(1); else if (mtile == 2) RUN_W13SP(2);
  else if (mtile == 4) RUN_W13SP(4); else if (mtile == 8) RUN_W13SP(8);
  else if (mtile == 16) RUN_W13SP(16); else return -3;
#undef RUN_W13SP
  return static_cast<int>(mcGetLastError());
}

int launch_grouped_w13_w8a8_mma(
    const void* Bg, const void* sg, const void* Bu, const void* su,
    const void* A, const void* sx, void* out_g, void* out_u,
    const void* sorted_ids, const void* expert_ids,
    int N, int K, int E_alloc, int num_tiles, int config, int a_div, int mode, void* stream_ptr) {
  if (N <= 0 || K <= 0 || K % 128 != 0 || E_alloc <= 0 || num_tiles <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const int8_t* bg = reinterpret_cast<const int8_t*>(Bg);
  const float* sgp = reinterpret_cast<const float*>(sg);
  const int8_t* bu = reinterpret_cast<const int8_t*>(Bu);
  const float* sup = reinterpret_cast<const float*>(su);
  const int8_t* a = reinterpret_cast<const int8_t*>(A);
  const float* sxp = reinterpret_cast<const float*>(sx);
  float* og = reinterpret_cast<float*>(out_g);
  float* ou = reinterpret_cast<float*>(out_u);
  const int32_t* sid = reinterpret_cast<const int32_t*>(sorted_ids);
  const int32_t* eid = reinterpret_cast<const int32_t*>(expert_ids);
#define RUN_W13M(CFG, BM, BN, KC, DBL, MD) do { \
    if (config == (CFG) && mode == (MD)) { \
      if (K % (KC) != 0) return -2; \
      dim3 grid(static_cast<unsigned>((N + (BN) - 1) / (BN)), static_cast<unsigned>(num_tiles)); \
      grouped_w13_w8a8_mma_kernel<BM, BN, KC, DBL, MD><<<grid, 256, 0, stream>>>( \
          bg, sgp, bu, sup, a, sxp, og, ou, sid, eid, N, K, E_alloc, a_div); \
      return static_cast<int>(mcGetLastError()); \
    } } while (0)
#define DSP_W13M(CFG, BM, BN, KC, DBL) do { \
    RUN_W13M(CFG, BM, BN, KC, DBL, 0); RUN_W13M(CFG, BM, BN, KC, DBL, 1); } while (0)
  DSP_W13M(0, 16, 64, 128, true);
  DSP_W13M(1, 16, 64, 256, true);
  DSP_W13M(2, 32, 32, 128, true);
  DSP_W13M(3, 32, 32, 256, true);
#undef DSP_W13M
#undef RUN_W13M
  return -3;
}

}  // extern "C"
