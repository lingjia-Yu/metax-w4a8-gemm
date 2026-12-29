// Experiment 7: GPU-side expert grouping for C550 MoE (G1-G7 variants).
// Deterministic per-expert compact mapping + padded tile metadata (sdot/MMA/hybrid).
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <cstdint>

namespace {

__device__ __forceinline__ int ceil_div_i(int a, int b) { return (a + b - 1) / b; }

// Reset counts, invalidate inverse mapping, clear eids buffers (sentinel -1).
// Single block, 256 threads, covers R <= 16384 and max tiles <= 32768.
__global__ void hist_clear_kernel(
    const int32_t* __restrict__ topk_ids, int R, int E_alloc,
    int32_t* __restrict__ counts, int32_t* __restrict__ inverse,
    int32_t* __restrict__ eids_s, int32_t* __restrict__ eids_m,
    int max_tiles_s, int max_tiles_m, int32_t* __restrict__ meta) {
  __shared__ int32_t sc[256];
  const int tid = threadIdx.x;
  sc[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += blockDim.x) {
    const int e = topk_ids[i];
    if (e >= 0 && e < E_alloc) atomicAdd(&sc[e], 1);
    inverse[i] = -1;
  }
  __syncthreads();
  for (int e = tid; e < E_alloc; e += blockDim.x) counts[e] = sc[e];
  for (int t = tid; t < max_tiles_s; t += blockDim.x) eids_s[t] = -1;
  for (int t = tid; t < max_tiles_m; t += blockDim.x) eids_m[t] = -1;
  if (tid == 0) {
    meta[0] = 0; meta[1] = 0; meta[2] = 0; meta[3] = 0;
    meta[4] = 0; meta[5] = 0; meta[6] = 0; meta[7] = 0;
    meta[8] = 0; meta[9] = 0; meta[10] = 0; meta[11] = 0;
  }
}

// Exclusive prefix sums for token assignment offsets and two tile layouts.
// use_hybrid=0: all experts -> s layout with size mtile_s (mma passed via mtile_s).
// use_hybrid=1: experts with count<=thresh -> s layout mtile_s, else m layout mma_bm.
__global__ void prefix_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_off_s,
    int32_t* __restrict__ tile_off_m,
    int32_t* __restrict__ meta,
    int E_alloc, int R, int mtile_s, int mma_bm, int thresh, int use_hybrid) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int off = 0, ts = 0, tm = 0, active = 0;
  int sdot_experts = 0, mma_experts = 0, sdot_rows = 0, mma_rows = 0;
  for (int e = 0; e < E_alloc; ++e) {
    const int c = counts[e];
    offsets[e] = off;
    tile_off_s[e] = ts;
    tile_off_m[e] = tm;
    off += c;
    if (c > 0) ++active;
    if (use_hybrid == 2) {
      ts += ceil_div_i(c, mtile_s);
      tm += ceil_div_i(c, mma_bm);
      if (c > 0) { ++sdot_experts; ++mma_experts; sdot_rows += c; mma_rows += c; }
    } else if (use_hybrid) {
      if (c <= thresh) {
        ts += ceil_div_i(c, mtile_s);
        if (c > 0) { ++sdot_experts; sdot_rows += c; }
      } else {
        tm += ceil_div_i(c, mma_bm);
        ++mma_experts; mma_rows += c;
      }
    } else {
      ts += ceil_div_i(c, mtile_s);
    }
  }
  offsets[E_alloc] = off;
  tile_off_s[E_alloc] = ts;
  tile_off_m[E_alloc] = tm;
  meta[0] = ts;
  meta[1] = tm;
  meta[2] = active;
  meta[3] = R - off;
  meta[4] = ts + tm;
  meta[5] = ts * mtile_s;
  meta[6] = tm * mma_bm;
  meta[7] = sdot_experts;
  meta[8] = mma_experts;
  meta[9] = sdot_rows;
  meta[10] = mma_rows;
  meta[11] = use_hybrid;
}

// G3: atomic cursor scatter (non-deterministic order within expert).
__global__ void copy_offsets_kernel(const int32_t* __restrict__ offsets,
                                    int32_t* __restrict__ cursor, int E_alloc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= E_alloc) cursor[i] = offsets[i];
}

__global__ void scatter_atomic_kernel(const int32_t* __restrict__ topk_ids,
                                      int32_t* __restrict__ cursor,
                                      int32_t* __restrict__ sorted_assignment,
                                      int32_t* __restrict__ inverse,
                                      int R, int E_alloc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= R) return;
  const int e = topk_ids[idx];
  if (e < 0 || e >= E_alloc) return;
  const int pos = atomicAdd(cursor + e, 1);
  sorted_assignment[pos] = idx;
  inverse[idx] = pos;
}

// G4: deterministic compact token/expert assignment mapping in ascending
// assignment order within each expert. One block per expert, block scan.
__global__ void gather_compact_kernel(
    const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets, int32_t* __restrict__ sorted_assignment,
    int32_t* __restrict__ inverse, int R, int E_alloc) {
  __shared__ int32_t sv[256];
  const int e = blockIdx.x;
  const int tid = threadIdx.x;
  if (e >= E_alloc) return;
  const int c = counts[e];
  if (c <= 0) return;
  int written = 0;
  for (int base = 0; base < R; base += 256) {
    const int idx = base + tid;
    const int flag = (idx < R && topk_ids[idx] == e) ? 1 : 0;
    sv[tid] = flag;
    __syncthreads();
    for (int sh = 1; sh < 256; sh <<= 1) {
      const int v = (tid >= sh) ? sv[tid - sh] : 0;
      __syncthreads();
      sv[tid] += v;
      __syncthreads();
    }
    const int total = sv[255];
    const int rank = sv[tid] - flag;
    if (flag) {
      const int pos = offsets[e] + written + rank;
      sorted_assignment[pos] = idx;
      inverse[idx] = pos;
    }
    written += total;
    __syncthreads();
    if (base + 256 >= R) break;
    if (written >= c) break;
  }
}

// G5: build padded sorted_ids and expert_ids for one layout (s or m).
__global__ void build_tiles_kernel(
    const int32_t* __restrict__ sorted_assignment,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tile_off_s, const int32_t* __restrict__ tile_off_m,
    int32_t* __restrict__ eids_s, int32_t* __restrict__ sids_s,
    int32_t* __restrict__ eids_m, int32_t* __restrict__ sids_m,
    int E_alloc, int mtile_s, int mma_bm, int thresh, int use_hybrid) {
  const int e = blockIdx.x;
  const int tid = threadIdx.x;
  if (e >= E_alloc) return;
  const int c = counts[e];
  if (c <= 0) return;
  auto write_layout = [&](int mt, int base_tile, int32_t* eids, int32_t* sids) {
    const int nt = ceil_div_i(c, mt);
    if (tid < nt) eids[base_tile + tid] = e;
    const int total = nt * mt;
    for (int idx = tid; idx < total; idx += blockDim.x) {
      const int t = idx / mt;
      const int r = idx - t * mt;
      const int p = t * mt + r;
      const int aid = (p < c) ? sorted_assignment[offsets[e] + p] : -1;
      sids[(base_tile + t) * mt + r] = aid;
    }
  };
  if (use_hybrid == 2) {
    write_layout(mtile_s, tile_off_s[e], eids_s, sids_s);
    write_layout(mma_bm, tile_off_m[e], eids_m, sids_m);
    return;
  }
  bool use_m = false;
  if (use_hybrid) use_m = (c > thresh);
  if (use_m) write_layout(mma_bm, tile_off_m[e], eids_m, sids_m);
  else write_layout(mtile_s, tile_off_s[e], eids_s, sids_s);
}

// G6: small-M single-kernel grouping (one thread builds all metadata; R<=256).
__global__ void group_small_kernel(
    const int32_t* __restrict__ topk_ids, int R, int E_alloc,
    int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_off_s, int32_t* __restrict__ tile_off_m,
    int32_t* __restrict__ sorted_assignment, int32_t* __restrict__ inverse,
    int32_t* __restrict__ eids_s, int32_t* __restrict__ sids_s,
    int32_t* __restrict__ eids_m, int32_t* __restrict__ sids_m,
    int max_tiles_s, int max_tiles_m, int32_t* __restrict__ meta,
    int mtile_s, int mma_bm, int thresh, int use_hybrid) {
  __shared__ int32_t sc[256];
  __shared__ int32_t so[257];
  __shared__ int32_t sts[257];
  __shared__ int32_t stm[257];
  const int tid = threadIdx.x;
  for (int i = tid; i < 256; i += blockDim.x) sc[i] = 0;
  __syncthreads();
  if (tid != 0) return;
  // single thread deterministic build
  for (int i = 0; i < R; ++i) {
    const int e = topk_ids[i];
    if (e >= 0 && e < E_alloc) sc[e] += 1;
    inverse[i] = -1;
  }
  int off = 0, ts = 0, tm = 0, active = 0;
  int sdot_experts = 0, mma_experts = 0, sdot_rows = 0, mma_rows = 0;
  for (int e = 0; e < E_alloc; ++e) {
    const int c = sc[e];
    so[e] = off; sts[e] = ts; stm[e] = tm;
    off += c;
    if (c > 0) ++active;
    if (use_hybrid == 2) {
      ts += ceil_div_i(c, mtile_s);
      tm += ceil_div_i(c, mma_bm);
      if (c > 0) { ++sdot_experts; ++mma_experts; sdot_rows += c; mma_rows += c; }
    } else if (use_hybrid) {
      if (c <= thresh) {
        ts += ceil_div_i(c, mtile_s);
        if (c > 0) { ++sdot_experts; sdot_rows += c; }
      } else {
        tm += ceil_div_i(c, mma_bm);
        ++mma_experts; mma_rows += c;
      }
    } else {
      ts += ceil_div_i(c, mtile_s);
    }
  }
  so[E_alloc] = off; sts[E_alloc] = ts; stm[E_alloc] = tm;
  for (int e = 0; e < E_alloc; ++e) {
    counts[e] = sc[e];
    offsets[e] = so[e];
    tile_off_s[e] = sts[e];
    tile_off_m[e] = stm[e];
  }
  offsets[E_alloc] = off;
  tile_off_s[E_alloc] = ts;
  tile_off_m[E_alloc] = tm;
  for (int t = 0; t < max_tiles_s; ++t) eids_s[t] = -1;
  for (int t = 0; t < max_tiles_m; ++t) eids_m[t] = -1;
  meta[0] = ts; meta[1] = tm; meta[2] = active; meta[3] = R - off;
  meta[4] = ts + tm; meta[5] = ts * mtile_s; meta[6] = tm * mma_bm;
  meta[7] = sdot_experts; meta[8] = mma_experts;
  meta[9] = sdot_rows; meta[10] = mma_rows; meta[11] = use_hybrid;
  if (R > 0) {
    // build compact mapping using offsets as cursors
    for (int e = 0; e < E_alloc; ++e) sc[e] = so[e];
    for (int i = 0; i < R; ++i) {
      const int e = topk_ids[i];
      if (e >= 0 && e < E_alloc) {
        const int pos = sc[e]++;
        sorted_assignment[pos] = i;
        inverse[i] = pos;
      }
    }
  }
  for (int e = 0; e < E_alloc; ++e) {
    const int c = counts[e];
    if (c <= 0) continue;
    auto write_layout = [&](int mt, int base_tile, int32_t* eids, int32_t* sids) {
      const int nt = ceil_div_i(c, mt);
      for (int t = 0; t < nt; ++t) {
        eids[base_tile + t] = e;
        for (int r = 0; r < mt; ++r) {
          const int p = t * mt + r;
          const int aid = (p < c) ? sorted_assignment[so[e] + p] : -1;
          sids[(base_tile + t) * mt + r] = aid;
        }
      }
    };
    if (use_hybrid == 2) {
      write_layout(mtile_s, sts[e], eids_s, sids_s);
      write_layout(mma_bm, stm[e], eids_m, sids_m);
      continue;
    }
    bool use_m = false;
    if (use_hybrid) use_m = (c > thresh);
    if (use_m) write_layout(mma_bm, stm[e], eids_m, sids_m);
    else write_layout(mtile_s, sts[e], eids_s, sids_s);
  }
}

// G7: single-block parallel grouping for all R<=16384 (shared atomics for
// compact/tile positions; expert order ascending, within-expert order arbitrary).
__global__ void group_fast_kernel(
    const int32_t* __restrict__ topk_ids, int R, int E_alloc,
    int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_off_s, int32_t* __restrict__ tile_off_m,
    int32_t* __restrict__ sorted_assignment, int32_t* __restrict__ inverse,
    int32_t* __restrict__ eids_s, int32_t* __restrict__ sids_s,
    int32_t* __restrict__ eids_m, int32_t* __restrict__ sids_m,
    int max_tiles_s, int max_tiles_m, int32_t* __restrict__ meta,
    int mtile_s, int mma_bm, int thresh, int use_hybrid) {
  __shared__ int32_t sc[256];
  __shared__ int32_t so[257];
  __shared__ int32_t sts[257];
  __shared__ int32_t stm[257];
  __shared__ int32_t cur[256];
  const int tid = threadIdx.x;
  sc[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += blockDim.x) {
    const int e = topk_ids[i];
    if (e >= 0 && e < E_alloc) atomicAdd(&sc[e], 1);
    inverse[i] = -1;
  }
  __syncthreads();
  if (tid == 0) {
    int off = 0, ts = 0, tm = 0, active = 0;
    int sdot_experts = 0, mma_experts = 0, sdot_rows = 0, mma_rows = 0;
    for (int e = 0; e < E_alloc; ++e) {
      const int c = sc[e];
      so[e] = off; sts[e] = ts; stm[e] = tm;
      off += c;
      if (c > 0) ++active;
      if (use_hybrid == 2) {
        ts += ceil_div_i(c, mtile_s); tm += ceil_div_i(c, mma_bm);
        if (c > 0) { ++sdot_experts; ++mma_experts; sdot_rows += c; mma_rows += c; }
      } else if (use_hybrid) {
        if (c <= thresh) {
          ts += ceil_div_i(c, mtile_s);
          if (c > 0) { ++sdot_experts; sdot_rows += c; }
        } else {
          tm += ceil_div_i(c, mma_bm);
          ++mma_experts; mma_rows += c;
        }
      } else {
        ts += ceil_div_i(c, mtile_s);
      }
    }
    so[E_alloc] = off; sts[E_alloc] = ts; stm[E_alloc] = tm;
    meta[0] = ts; meta[1] = tm; meta[2] = active; meta[3] = R - off;
    meta[4] = ts + tm; meta[5] = ts * mtile_s; meta[6] = tm * mma_bm;
    meta[7] = sdot_experts; meta[8] = mma_experts;
    meta[9] = sdot_rows; meta[10] = mma_rows; meta[11] = use_hybrid;
  }
  __syncthreads();
  cur[tid] = so[tid];
  if (tid < E_alloc) {
    counts[tid] = sc[tid];
    offsets[tid] = so[tid];
    tile_off_s[tid] = sts[tid];
    tile_off_m[tid] = stm[tid];
  }
  if (tid == 0) {
    offsets[E_alloc] = so[E_alloc];
    tile_off_s[E_alloc] = sts[E_alloc];
    tile_off_m[E_alloc] = stm[E_alloc];
  }
  // clear tile metadata in parallel (eids and padded slots)
  for (int t = tid; t < max_tiles_s; t += blockDim.x) eids_s[t] = -1;
  for (int i = tid; i < max_tiles_s * mtile_s; i += blockDim.x) sids_s[i] = -1;
  for (int t = tid; t < max_tiles_m; t += blockDim.x) eids_m[t] = -1;
  for (int i = tid; i < max_tiles_m * mma_bm; i += blockDim.x) sids_m[i] = -1;
  __syncthreads();
  // parallel atomic scatter into compact array and tile layouts
  for (int i = tid; i < R; i += blockDim.x) {
    const int e = topk_ids[i];
    if (e < 0 || e >= E_alloc) continue;
    const int pos = atomicAdd(&cur[e], 1);
    sorted_assignment[pos] = i;
    inverse[i] = pos;
    const int p = pos - so[e];
    const int c = sc[e];
    auto write_one = [&](int mt, int base_tile, int32_t* eids, int32_t* sids) {
      const int t = p / mt;
      const int r = p - t * mt;
      const int tile = base_tile + t;
      sids[tile * mt + r] = i;
      if (r == 0) eids[tile] = e;
    };
    if (use_hybrid == 2) {
      write_one(mtile_s, sts[e], eids_s, sids_s);
      write_one(mma_bm, stm[e], eids_m, sids_m);
    } else if (use_hybrid == 1) {
      if (c <= thresh) write_one(mtile_s, sts[e], eids_s, sids_s);
      else write_one(mma_bm, stm[e], eids_m, sids_m);
    } else {
      write_one(mtile_s, sts[e], eids_s, sids_s);
    }
  }
}

}  // namespace

extern "C" {

int launch_group_hist_clear(const void* topk_ids, int R, int E_alloc,
                            void* counts, void* inverse, void* eids_s, void* eids_m,
                            int max_tiles_s, int max_tiles_m, void* meta, void* stream_ptr) {
  if (R < 0 || E_alloc <= 0 || E_alloc > 256 || R > 16384) return -1;
  if (max_tiles_s < 0 || max_tiles_m < 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  hist_clear_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(topk_ids), R, E_alloc,
      reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(inverse),
      reinterpret_cast<int32_t*>(eids_s), reinterpret_cast<int32_t*>(eids_m),
      max_tiles_s, max_tiles_m, reinterpret_cast<int32_t*>(meta));
  return static_cast<int>(mcGetLastError());
}

int launch_group_prefix(const void* counts, void* offsets, void* tile_off_s, void* tile_off_m,
                        void* meta, int E_alloc, int R, int mtile_s, int mma_bm,
                        int thresh, int use_hybrid, void* stream_ptr) {
  if (E_alloc <= 0 || E_alloc > 256 || mtile_s <= 0 || mma_bm <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  prefix_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<const int32_t*>(counts), reinterpret_cast<int32_t*>(offsets),
      reinterpret_cast<int32_t*>(tile_off_s), reinterpret_cast<int32_t*>(tile_off_m),
      reinterpret_cast<int32_t*>(meta), E_alloc, R, mtile_s, mma_bm, thresh, use_hybrid);
  return static_cast<int>(mcGetLastError());
}

int launch_group_copy_offsets(const void* offsets, void* cursor, int E_alloc, void* stream_ptr) {
  if (E_alloc <= 0 || E_alloc > 256) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  copy_offsets_kernel<<<1, 512, 0, stream>>>(
      reinterpret_cast<const int32_t*>(offsets), reinterpret_cast<int32_t*>(cursor), E_alloc);
  return static_cast<int>(mcGetLastError());
}

int launch_group_scatter_atomic(const void* topk_ids, void* cursor,
                                void* sorted_assignment, void* inverse,
                                int R, int E_alloc, void* stream_ptr) {
  if (R < 0 || E_alloc <= 0 || E_alloc > 256) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  const unsigned blocks = static_cast<unsigned>((R + 255) / 256);
  scatter_atomic_kernel<<<blocks > 0 ? blocks : 1, 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(topk_ids), reinterpret_cast<int32_t*>(cursor),
      reinterpret_cast<int32_t*>(sorted_assignment), reinterpret_cast<int32_t*>(inverse),
      R, E_alloc);
  return static_cast<int>(mcGetLastError());
}

int launch_group_gather_compact(const void* topk_ids, const void* counts, const void* offsets,
                                void* sorted_assignment, void* inverse, int R, int E_alloc,
                                void* stream_ptr) {
  if (R < 0 || E_alloc <= 0 || E_alloc > 256) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  gather_compact_kernel<<<static_cast<unsigned>(E_alloc), 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(topk_ids), reinterpret_cast<const int32_t*>(counts),
      reinterpret_cast<const int32_t*>(offsets), reinterpret_cast<int32_t*>(sorted_assignment),
      reinterpret_cast<int32_t*>(inverse), R, E_alloc);
  return static_cast<int>(mcGetLastError());
}

int launch_group_build_tiles(const void* sorted_assignment, const void* counts, const void* offsets,
                             const void* tile_off_s, const void* tile_off_m,
                             void* eids_s, void* sids_s, void* eids_m, void* sids_m,
                             int E_alloc, int mtile_s, int mma_bm, int thresh,
                             int use_hybrid, void* stream_ptr) {
  if (E_alloc <= 0 || E_alloc > 256 || mtile_s <= 0 || mma_bm <= 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  build_tiles_kernel<<<static_cast<unsigned>(E_alloc), 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(sorted_assignment), reinterpret_cast<const int32_t*>(counts),
      reinterpret_cast<const int32_t*>(offsets), reinterpret_cast<const int32_t*>(tile_off_s),
      reinterpret_cast<const int32_t*>(tile_off_m), reinterpret_cast<int32_t*>(eids_s),
      reinterpret_cast<int32_t*>(sids_s), reinterpret_cast<int32_t*>(eids_m),
      reinterpret_cast<int32_t*>(sids_m), E_alloc, mtile_s, mma_bm, thresh, use_hybrid);
  return static_cast<int>(mcGetLastError());
}

int launch_group_fast(const void* topk_ids, int R, int E_alloc,
                      void* counts, void* offsets, void* tile_off_s, void* tile_off_m,
                      void* sorted_assignment, void* inverse,
                      void* eids_s, void* sids_s, void* eids_m, void* sids_m,
                      int max_tiles_s, int max_tiles_m, void* meta,
                      int mtile_s, int mma_bm, int thresh, int use_hybrid, void* stream_ptr) {
  if (R < 0 || R > 16384 || E_alloc <= 0 || E_alloc > 256) return -1;
  if (mtile_s <= 0 || mma_bm <= 0 || max_tiles_s < 0 || max_tiles_m < 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  group_fast_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(topk_ids), R, E_alloc,
      reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(offsets),
      reinterpret_cast<int32_t*>(tile_off_s), reinterpret_cast<int32_t*>(tile_off_m),
      reinterpret_cast<int32_t*>(sorted_assignment), reinterpret_cast<int32_t*>(inverse),
      reinterpret_cast<int32_t*>(eids_s), reinterpret_cast<int32_t*>(sids_s),
      reinterpret_cast<int32_t*>(eids_m), reinterpret_cast<int32_t*>(sids_m),
      max_tiles_s, max_tiles_m, reinterpret_cast<int32_t*>(meta),
      mtile_s, mma_bm, thresh, use_hybrid);
  return static_cast<int>(mcGetLastError());
}

int launch_group_small(const void* topk_ids, int R, int E_alloc,
                       void* counts, void* offsets, void* tile_off_s, void* tile_off_m,
                       void* sorted_assignment, void* inverse,
                       void* eids_s, void* sids_s, void* eids_m, void* sids_m,
                       int max_tiles_s, int max_tiles_m, void* meta,
                       int mtile_s, int mma_bm, int thresh, int use_hybrid, void* stream_ptr) {
  if (R < 0 || R > 256 || E_alloc <= 0 || E_alloc > 256) return -1;
  if (mtile_s <= 0 || mma_bm <= 0 || max_tiles_s < 0 || max_tiles_m < 0) return -1;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  group_small_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(topk_ids), R, E_alloc,
      reinterpret_cast<int32_t*>(counts), reinterpret_cast<int32_t*>(offsets),
      reinterpret_cast<int32_t*>(tile_off_s), reinterpret_cast<int32_t*>(tile_off_m),
      reinterpret_cast<int32_t*>(sorted_assignment), reinterpret_cast<int32_t*>(inverse),
      reinterpret_cast<int32_t*>(eids_s), reinterpret_cast<int32_t*>(sids_s),
      reinterpret_cast<int32_t*>(eids_m), reinterpret_cast<int32_t*>(sids_m),
      max_tiles_s, max_tiles_m, reinterpret_cast<int32_t*>(meta),
      mtile_s, mma_bm, thresh, use_hybrid);
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
