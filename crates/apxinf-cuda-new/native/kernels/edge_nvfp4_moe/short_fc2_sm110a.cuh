// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace short_fc2 {

// One full K=512 operand slot is 72 KiB, so two slots would exceed the
// two-CTA budget. Separate long-store scratch lets TMA refill the slot
// as soon as MMA finishes reading it, without waiting for the epilogue.
struct alignas(1024) Stage {
  unsigned char a[32768], b[32768], as[4096], bs[4096];
};
template<bool Long>
struct Shared {
  Stage data;
  uint4 scratch[Long ? 8 * 256 : 1];
  unsigned long long loaded, done, free;
  unsigned base;
};
static_assert(sizeof(Shared<true>) <= 114 * 1024);
static_assert(sizeof(Shared<false>) <= 114 * 1024);

__device__ __forceinline__ unsigned sm(const void* p) {
  return __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void init(void* p, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(sm(p)), "r"(n) : "memory");
}

__device__ __forceinline__ void wait(void* p, int phase) {
  asm volatile("{ .reg .pred ready;\n"
               "Lwait: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
               "@!ready bra Lwait; }"
               :: "r"(sm(p)), "r"(phase) : "memory");
}

__device__ __forceinline__ void load(unsigned dest, const CUtensorMap* map,
                                     int x, int y, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2,%3}], [%4];"
               :: "r"(dest), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

__device__ __forceinline__ void scales(unsigned dest, const unsigned char* src,
                                       unsigned bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1], 4096, [%2];"
               :: "r"(dest), "l"(src), "r"(bar) : "memory");
}

__device__ __forceinline__ void issue(Stage& t, unsigned acc, unsigned bar) {
  // Offsets are relative to the CTA's allocation, which need not start at zero.
  // Columns [0,128) hold the accumulator, [128,160) and [160,192) the scales.
  const unsigned sa = acc + 128, sb = acc + 160;
  // Each K64 step consumes a contiguous 512-byte scale block per operand.
  constexpr unsigned long long version = 1ull << 46;
  constexpr auto sf_desc = version | (8ull << 32) | (16ull << 16);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto da = sf_desc + (sm(t.as) >> 4) + 32 * i;
    const auto db = sf_desc + (sm(t.bs) >> 4) + 32 * i;
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 :: "r"(sa + 4 * i), "l"(da));
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 :: "r"(sb + 4 * i), "l"(db));
  }
  // K-major E2M1 operands, 128-byte swizzle, strides in 16-byte units.
  constexpr auto desc = version | (2ull << 61) | (64ull << 32) | (1ull << 16);
  constexpr unsigned mma = (8u << 24) | (16u << 17) | (1u << 10) | (1u << 7);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int offset = (i / 4) * 1024 + (i % 4) * 2;
    const auto da = desc + (sm(t.a) >> 4) + offset;
    const auto db = desc + (sm(t.b) >> 4) + offset;
    asm volatile("{ .reg .pred accumulate; setp.ne.b32 accumulate,%6,0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0], %1, %2, %3, [%4], [%5], accumulate; }"
                 :: "r"(acc), "l"(da), "l"(db), "r"(mma), "r"(sa + 4 * i),
                    "r"(sb + 4 * i), "r"(i));
  }
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar) : "memory");
}

template<bool Long>
__device__ __forceinline__ void store(unsigned src, __half* dst, float scale,
                                      int row, int column_half, uint4* temp) {
  const int lane = threadIdx.x % 32;
  const int column_base = 64 * column_half;
#pragma unroll
  for (int j = 0; j < 64; j += 32) {
    float r[32];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
                   "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]),
                   "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]),
                   "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
                   "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
                   "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
                   "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
                   "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
                 : "r"(src + column_base + j));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (Long || dst) {
      // Exactly one writer per expanded route/channel. Retain the original
      // atomic add to +0 locally, including its treatment of negative zero.
#pragma unroll
      for (int v = 0; v < 32; v += 8) {
        unsigned words[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = v + 2 * k;
          __half2 h = __floats2half2_rn(__fmul_rn(scale, r[i]), __fmul_rn(scale, r[i+1]));
          h = __hadd2_rn(h, __float2half2_rn(0.f));
          words[k] = __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
        }
        uint4 packed = make_uint4(words[0], words[1], words[2], words[3]);
        if constexpr (Long) {
          temp[lane * 8 + (((j + v) / 8) ^ (lane & 7))] = packed;
        } else {
          *reinterpret_cast<uint4*>(dst + column_base + j + v) = packed;
        }
      }
    }
  }
  if constexpr (Long) {
    // Each warp has 4 KiB for its 32 rows, swizzled in 16-byte units.
    // Each iteration writes four 128-byte row halves.
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const int r = i + (lane >> 3);
      const int target = __shfl_sync(0xffffffffu, row, r);
      const int col = lane & 7;
      if (target >= 0) {
        reinterpret_cast<uint4*>(dst)[size_t(target) * 256 + 8 * column_half + col] =
            temp[r * 8 + (col ^ (r & 7))];
      }
    }
  }
}

template<bool Long>
__global__ void project(const __grid_constant__ CUtensorMap a,
                        const __grid_constant__ CUtensorMap b,
                        const unsigned char* as, const unsigned char* bs,
                        __half* out, const float* alpha, const float* down,
                        const int* groups, const int* limits, const int* perm,
                        const int* nt, const float* weights,
                        const float* permuted_weights,
                        const int* ids = nullptr, int routes = 0) {
  const int first = blockIdx.x, grid = gridDim.x;
  if constexpr (Long) {
    // Parallel routing omits invalid IDs, so no MMA tile writes these rows.
    // Cover every route before the live-tile check, including empty replays.
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
         row < static_cast<unsigned>(routes); row += stride) {
      if (static_cast<unsigned>(ids[row]) >= 256u) {
        auto* dst = reinterpret_cast<uint4*>(out) + size_t(row) * 256;
        for (int c = 0; c < 256; ++c) dst[c] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  const int tiles = *nt * 16;
  // Routing can shrink the live tile count on each graph replay. This
  // block-uniform exit must precede barrier setup and TMEM allocation.
  if (first >= tiles) return;

  extern __shared__ __align__(1024) unsigned char buf[];
  auto& s = *reinterpret_cast<Shared<Long>*>(buf);
  const int tid = threadIdx.x, warp = tid / 32;
  if (tid == 0) {
    init(&s.loaded, 1);
    init(&s.done, 1);
    init(&s.free, 8);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (warp == 0) {
    // 192 live columns round up to 256; leave the other 256 for a second CTA.
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                 :: "r"(sm(&s.base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  int phase = 0;
  const unsigned acc = s.base;
  Stage& t = s.data;
  for (int tile = first; tile < tiles; tile += grid, phase ^= 1) {
    const int g = tile / 16, c = tile % 16;
    if (warp == 8) {
      if (tid == 256) {
        const int w = groups[g] * 16 + c;
        const int stripes = Long ? 8 : (limits[g] - 128 * g + 15) / 16;
        // MMA completion releases the operand slot, not the accumulator.
        if (tile != first) {
          wait(&s.done, phase ^ 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
        const unsigned bar = sm(&s.loaded);
        // Both scale blocks and the full weight tile are always consumed.
        // Unmapped rows after the last stripe have no output or reduction
        // dependency. Each live row reads both 128-byte halves of K.
        const int bytes = sizeof(t.b) + sizeof(t.as) + sizeof(t.bs) + stripes * 4096;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(bar), "r"(bytes) : "memory");
        load(sm(t.b), &b, 0, 128 * w, bar);
        load(sm(t.b) + 16384, &b, 128, 128 * w, bar);
        scales(sm(t.bs), bs + 4096 * w, bar);
        // Long FC1 reserves complete 128-row padded tiles. Read each
        // half in one transaction. Padding never has a live permutation.
        for (int j = 0; j < (Long ? 1 : stripes); ++j) {
          load(sm(t.a) + 2048 * j, &a, 0, 128 * g + 16 * j, bar);
          load(sm(t.a) + 16384 + 2048 * j, &a, 128, 128 * g + 16 * j, bar);
        }
        scales(sm(t.as), as + size_t(4096) * g, bar);
      }
    } else if (warp == 9) {
      if (tid == 288) {
        wait(&s.loaded, phase);
        // All eight store warps must retire their previous TMEM loads.
        if (tile != first) wait(&s.free, phase ^ 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        issue(t, acc, sm(&s.done));
      }
    } else {
      // Both store warpgroups cover the same rows but disjoint column halves.
      const int row_warp = warp & 3;
      const int column_half = warp >> 2;
      const int position = g * 128 + row_warp * 32 + tid % 32;
      const int row = perm[position];
      const int e = groups[g];
      float scale = 0.f;
      if (row >= 0) {
        const float weight = Long && permuted_weights ? permuted_weights[position] : weights[row];
        scale = __fmul_rn(__fmul_rn(alpha[e], weight), down[e]);
      }
      const int count = limits[g] - 128 * g;
      wait(&s.done, phase);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if (row_warp * 32 < count) {
        __half* dst = Long ? out + c * 128
                           : (row >= 0 ? out + row * 2048 + c * 128 : nullptr);
        store<Long>(acc + (row_warp << 21), dst, scale, row, column_half,
                    s.scratch + (Long ? 256 * warp : 0));
      }
      asm volatile("tcgen05.fence::before_thread_sync;");
      __syncwarp();
      if (tid % 32 == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"(sm(&s.free)) : "memory");
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(acc));
  }
}

inline int project_grid(int padded, int sms) {
  // Only the row capacity is host-visible; nt remains device-side so the
  // captured launch can be reused with different routing results.
  const int tile_capacity = (padded / 128 + (padded % 128 != 0)) * 16;
  const int resident_ctas = 2 * sms;
  return resident_ctas < tile_capacity ? resident_ctas : tile_capacity;
}

inline CUresult map(CUtensorMap* desc, const void* ptr, int rows, unsigned height) {
  cuuint64_t shape[] = {256, static_cast<cuuint64_t>(rows)}, stride[] = {256};
  cuuint32_t box[] = {128, height}, step[] = {1, 1};
  return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
      const_cast<void*>(ptr), shape, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace short_fc2

extern "C" int apxinf_moe_short_fc2_sm110a(
    const void* a, const void* b, const void* as, const void* bs, void* out,
    const float* alpha, const float* down, const int* groups, const int* limits,
    const int* perm, const int* nt, const float* weights, int padded, int sms,
    cudaStream_t stream) {
  CUtensorMap ma, mb;
  if (short_fc2::map(&ma, a, padded, 16) != CUDA_SUCCESS ||
      short_fc2::map(&mb, b, 256 * 2048, 128) != CUDA_SUCCESS) return -1;
  constexpr int bytes = sizeof(short_fc2::Shared<false>);
  if (cudaFuncSetAttribute(short_fc2::project<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) != cudaSuccess) return -2;
  short_fc2::project<false><<<short_fc2::project_grid(padded, sms), 320, bytes, stream>>>(
      ma, mb, static_cast<const unsigned char*>(as), static_cast<const unsigned char*>(bs),
      static_cast<__half*>(out), alpha, down, groups, limits, perm, nt, weights, nullptr);
  return 0;
}

extern "C" int apxinf_moe_long_fc2_sm110a(
    const int* ids, int routes, const void* a, const void* b, const void* as, const void* bs,
    void* out, const float* alpha, const float* down, const int* groups, const int* limits,
    const int* perm, const int* nt, const float* weights, const float* permuted_weights,
    int padded, int sms, cudaStream_t stream) {
  CUtensorMap ma, mb;
  if (short_fc2::map(&ma, a, padded, 128) != CUDA_SUCCESS ||
      short_fc2::map(&mb, b, 256 * 2048, 128) != CUDA_SUCCESS) return -1;
  constexpr int bytes = sizeof(short_fc2::Shared<true>);
  if (cudaFuncSetAttribute(short_fc2::project<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) != cudaSuccess) return -2;
  short_fc2::project<true><<<short_fc2::project_grid(padded, sms), 320, bytes, stream>>>(
      ma, mb, static_cast<const unsigned char*>(as), static_cast<const unsigned char*>(bs),
      static_cast<__half*>(out), alpha, down, groups, limits, perm, nt, weights, permuted_weights,
      ids, routes);
  return 0;
}
