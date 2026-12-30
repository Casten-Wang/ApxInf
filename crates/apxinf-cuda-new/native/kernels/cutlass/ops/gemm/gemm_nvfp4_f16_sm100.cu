// Copyright 2026 ApxInf contributors.
#define APXINF_BLOCK_GEMM_NAMESPACE cutlass_ops_f16
#define APXINF_BLOCK_GEMM_STORAGE __half
#define APXINF_BLOCK_GEMM_OUTPUT cutlass::half_t
#include "gemm_nvfp4_sm100_storage.cuh"
#include "../../../../framework/runtime_internal.h"

#include <cmath>

namespace apxinf::cuda_new::cutlass_ops_f16 {
namespace {

constexpr int kHidden = 2048;
constexpr int kIntermediate = 512;
constexpr int kScaleVec = 16;
constexpr int kScaleAtomRows = 128;
constexpr int kNormThreads = 128;
constexpr int kDecodeRoutedSlots = 8;
constexpr int kSwiGluThreads = 256;
constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;
static_assert(kNormThreads * 16 == kHidden);

__device__ __forceinline__ float unpack_half(uint32_t pair, int half) {
  return Precision::load(Precision::from_bits(
      static_cast<unsigned short>(pair >> (half * 16))));
}

__device__ __forceinline__ uint32_t half_bits(float value) {
  return Precision::bits(Precision::round(value));
}

__device__ __forceinline__ uint32_t add_half_pair(uint32_t a, uint32_t b) {
  return half_bits(__fadd_rn(unpack_half(a, 0), unpack_half(b, 0))) |
         (half_bits(__fadd_rn(unpack_half(a, 1), unpack_half(b, 1))) << 16);
}

__device__ __forceinline__ uint32_t normalize_half_pair(
    uint32_t values, uint32_t weights, float scale) {
  uint32_t result = 0;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float scaled = Precision::load(Precision::round(
        __fmul_rn(unpack_half(values, half), scale)));
    const float gain = Precision::load(Precision::round(
        __fadd_rn(1.0f, unpack_half(weights, half))));
    result |= half_bits(__fmul_rn(scaled, gain)) << (half * 16);
  }
  return result;
}

__device__ __forceinline__ float moe_warp_sum(float value) {
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
    value = __fadd_rn(value, __shfl_down_sync(kFullWarp, value, offset));
  }
  return value;
}

__device__ __forceinline__ float routed_reciprocal_approx(float value) {
  float result;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

template <int Copies>
__device__ __forceinline__ void pack_routed_input_half_block(
    const float (&values)[8], float maximum, int vector, int row,
    float global_scale, float inverse_global, uint32_t* packed, uint8_t* scales) {
  // Match quantize_f16_sm110a.cu::quantize_row, not the GemmAtom arithmetic.
  const __nv_fp8_e4m3 sf(inverse_global * (maximum * routed_reciprocal_approx(6.0f)));
  const float sf_back = static_cast<float>(sf);
  const float scale = maximum != 0.0f ? routed_reciprocal_approx(sf_back * global_scale) : 0.0f;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x = values[2 * i] * scale;
    const float y = values[2 * i + 1] * scale;
#if defined(__CUDA_ARCH_FEAT_SM110_ALL)
    unsigned short native;
    asm("{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, %2, %1; mov.b16 %0, {packed, 0}; }"
        : "=h"(native) : "f"(x), "f"(y));
#else
    // Keep the TU buildable for other Blackwell images.
    const auto native = __nv_cvt_float2_to_fp4x2(make_float2(x, y), __NV_E2M1, cudaRoundNearest);
#endif
    const uint32_t signs = ((__float_as_uint(x) >> 28) & 8) |
                           ((__float_as_uint(y) >> 24) & 128);
    result |= ((static_cast<uint32_t>(native) & 0x77) | signs) << (8 * i);
  }
#pragma unroll
  for (int copy = 0; copy < Copies; ++copy) {
    packed[static_cast<int64_t>(row + copy) * (kHidden / 8) + vector] = result;
    if ((vector & 1) == 0) {
      scales[static_cast<int64_t>(row + copy) * (kHidden / kScaleVec) + vector / 2] = sf.__x;
    }
  }
}

// Two adjacent lanes own one scale block. Each packs eight values and
// the even lane writes the UE4M3 scale for each requested layout.
template <bool WriteRouted, int RoutedCopies>
__device__ __forceinline__ void pack_gate_input_half_block(
    const uint32_t (&words)[4], int vector, int row, float input_scale,
    uint32_t* packed, uint8_t* scales, CanonicalSfConfig::LayoutSF layout,
    uint32_t* routed_packed, uint8_t* routed_scales,
    float routed_input_scale, float routed_inverse_global) {
  float values[8];
  float amax = 0.0f;
  if constexpr (WriteRouted) {
    // Use the same packed-half max sequence as quantize_row, including its
    // handling of non-finite values, then reuse the maximum for GemmAtom.
    __half2 local;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 pair = __halves2half2(
          Precision::from_bits(static_cast<unsigned short>(words[i])),
          Precision::from_bits(static_cast<unsigned short>(words[i] >> 16)));
      const float2 unpacked = Precision::pair(pair);
      values[2 * i] = unpacked.x;
      values[2 * i + 1] = unpacked.y;
      const __half2 magnitude = __habs2(pair);
      local = i == 0 ? magnitude : __hmax2(local, magnitude);
    }
    local = __hmax2(local, __shfl_xor_sync(kFullWarp, local, 1));
    const float maximum = Precision::load(__hmax(local.x, local.y));
    pack_routed_input_half_block<RoutedCopies>(values, maximum, vector, row, routed_input_scale,
                                               routed_inverse_global, routed_packed, routed_scales);
    amax = fmaxf(0.0f, maximum);  // Keep the original zero seed for GemmAtom.
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = unpack_half(words[i / 2], i % 2);
      values[i] = value;
      amax = fmaxf(amax, fabsf(value));
    }
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 1));
  }
  // Same scale, reciprocal and signed E2M1 conversion as emit_nvfp4_block.
  const uint8_t code = quantize_e4m3_nonnegative(amax / 6.0f / input_scale);
  const float effective = dequantize_e4m3_nonnegative(code) * input_scale;
  const float inverse = effective > 0.0f ? 1.0f / effective : 0.0f;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    result |= static_cast<uint32_t>(quantize_e2m1(values[i] * inverse)) << (i * 4);
  }
  packed[static_cast<int64_t>(row) * (kHidden / 8) + vector] = result;
  if ((vector & 1) == 0) {
    store_block_scale(scales, layout, false, row, vector / 2, kScaleVec,
                      kHidden / kScaleVec, code);
  }
}

template <bool WriteRouted, bool Decode = false>
__global__ void add_rms_norm_nvfp4_f16_kernel(
    const uint4* __restrict__ addend, uint4* __restrict__ residual,
    const uint4* __restrict__ norm_weight, uint4* __restrict__ normalized,
    uint32_t* __restrict__ packed, uint8_t* __restrict__ scales,
    int rows, float epsilon, float input_scale, CanonicalSfConfig::LayoutSF layout,
    uint32_t* __restrict__ routed_packed, uint8_t* __restrict__ routed_scales,
    float routed_input_scale) {
  const int row = Decode ? 0 : blockIdx.x;
  const int tid = threadIdx.x;
  if constexpr (Decode) {
    // Clear the dense 128-row scale atom with coalesced vector stores. The
    // existing RMSNorm barriers separate the clear from the row-zero writes.
    constexpr int kScaleVectors = kScaleAtomRows * (kHidden / kScaleVec) / sizeof(uint4);
    auto* vectors = reinterpret_cast<uint4*>(scales);
#pragma unroll
    for (int offset = 0; offset < kScaleVectors; offset += kNormThreads) {
      vectors[offset + tid] = make_uint4(0, 0, 0, 0);
    }
  } else if (row >= rows) {
    // K is atom-aligned; only the final M atom may contain padding.
    store_block_scale(scales, layout, false, row, tid, kScaleVec,
                      kHidden / kScaleVec, 0);
    return;
  }
  __shared__ float partials[kWarp + 1];
  const int hi = tid + kNormThreads;
  const int64_t base = static_cast<int64_t>(row) * (kHidden / 8);
  const uint4 a0 = addend[base + tid], a1 = addend[base + hi];
  const uint4 b0 = residual[base + tid], b1 = residual[base + hi];
  uint32_t low[4] = {add_half_pair(b0.x, a0.x), add_half_pair(b0.y, a0.y),
                     add_half_pair(b0.z, a0.z), add_half_pair(b0.w, a0.w)};
  uint32_t high[4] = {add_half_pair(b1.x, a1.x), add_half_pair(b1.y, a1.y),
                      add_half_pair(b1.z, a1.z), add_half_pair(b1.w, a1.w)};
  residual[base + tid] = make_uint4(low[0], low[1], low[2], low[3]);
  residual[base + hi] = make_uint4(high[0], high[1], high[2], high[3]);
  // Reproduce add_rms_norm_kernel's 32 virtual lanes with four lanes.
  float squares[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = unpack_half(low[i / 2], i % 2);
    const float b = unpack_half(high[i / 2], i % 2);
    float sum = __fmaf_rn(b, b, __fmul_rn(a, a));
    sum = __fadd_rn(sum, __shfl_down_sync(kFullWarp, sum, 2, 4));
    squares[i] = __fadd_rn(sum, __shfl_down_sync(kFullWarp, sum, 1, 4));
  }
  if ((tid & 3) == 0) {
    const float even = __fadd_rn(__fadd_rn(squares[0], squares[4]),
                                 __fadd_rn(squares[2], squares[6]));
    const float odd = __fadd_rn(__fadd_rn(squares[1], squares[5]),
                                __fadd_rn(squares[3], squares[7]));
    partials[tid / 4] = __fadd_rn(even, odd);
  }
  __syncthreads();
  if (tid < kWarp) {
    const float total = moe_warp_sum(partials[tid]);
    if (tid == 0) {
      const float mean = __fmul_rn(total, 1.0f / kHidden);
      partials[kWarp] = rsqrtf(__fadd_rn(mean, epsilon));
    }
  }
  __syncthreads();
  const float scale = partials[kWarp];
  const uint4 w0 = norm_weight[tid], w1 = norm_weight[hi];
  const uint32_t wl[4] = {w0.x, w0.y, w0.z, w0.w};
  const uint32_t wh[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    low[word] = normalize_half_pair(low[word], wl[word], scale);
    high[word] = normalize_half_pair(high[word], wh[word], scale);
  }
  normalized[base + tid] = make_uint4(low[0], low[1], low[2], low[3]);
  normalized[base + hi] = make_uint4(high[0], high[1], high[2], high[3]);

  const float routed_inverse_global = WriteRouted ? 1.0f / fmaxf(routed_input_scale, 1.0e-20f) : 0.0f;
  constexpr int kRoutedCopies = Decode ? kDecodeRoutedSlots : 1;
  pack_gate_input_half_block<WriteRouted, kRoutedCopies>(
      low, tid, row, input_scale, packed, scales, layout, routed_packed, routed_scales,
      routed_input_scale, routed_inverse_global);
  pack_gate_input_half_block<WriteRouted, kRoutedCopies>(
      high, hi, row, input_scale, packed, scales, layout, routed_packed, routed_scales,
      routed_input_scale, routed_inverse_global);
}

__global__ void swiglu_split_nvfp4_prefill_f16_kernel(
    const uint4* __restrict__ gate, const uint4* __restrict__ up,
    uint64_t* __restrict__ packed, uint8_t* __restrict__ scales,
    int rows, float input_scale, CanonicalSfConfig::LayoutSF layout) {
  constexpr int kBlocks = kIntermediate / kScaleVec;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = index / kBlocks;
  const int block = index % kBlocks;
  // The launch covers the full M atom, including any padded rows.
  uint8_t code = 0;
  if (row < rows) {
    const uint4 g0 = gate[index * 2], g1 = gate[index * 2 + 1];
    const uint4 u0 = up[index * 2], u1 = up[index * 2 + 1];
    const uint32_t g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const uint32_t u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float values[kScaleVec];
#pragma unroll
    for (int i = 0; i < kScaleVec; ++i) {
      const float x = unpack_half(g[i / 2], i % 2);
      const float y = unpack_half(u[i / 2], i % 2);
      const float activated = Precision::load(Precision::round(x / (1.0f + __expf(-x))));
      values[i] = Precision::load(Precision::round(activated * y));
    }
    uint64_t out;
    emit_nvfp4_block(values, kScaleVec, input_scale,
                     reinterpret_cast<uint8_t*>(&out), code);
    packed[index] = out;
  }
  store_block_scale(scales, layout, false, row, block, kScaleVec, kBlocks, code);
}

int padded_scale_rows(int rows, int width) {
  // Keep the scale layout's int offsets within range, including M padding.
  const int max_rows = INT32_MAX / (width / kScaleVec) / kScaleAtomRows * kScaleAtomRows;
  if (rows <= 4 || rows > max_rows) {
    throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                     "invalid FP16 MoE prefill row count");
  }
  return (rows + kScaleAtomRows - 1) / kScaleAtomRows * kScaleAtomRows;
}

}  // namespace
}  // namespace apxinf::cuda_new::cutlass_ops_f16

extern "C" apxinf_status_t apxinf_add_rms_norm_nvfp4_f16(
    const void* addend, void* residual, const void* norm_weight, void* normalized,
    void* packed, void* scales, void* routed_packed, void* routed_scales,
    int32_t rows, float epsilon, float input_scale, float routed_input_scale,
    cudaStream_t stream) {
  using namespace apxinf::cuda_new::cutlass_ops_f16;
  return apxinf::framework::abi_boundary([&] {
    const bool decode = rows == 1;
    const int padded_rows = decode ? 1 : padded_scale_rows(rows, kHidden);
    if (decode && (reinterpret_cast<uintptr_t>(scales) & 15) != 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "unaligned decode NVFP4 scales");
    }
    const auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
        cute::make_shape(1, rows, kHidden, 1));
    const bool write_routed = routed_packed != nullptr || routed_scales != nullptr;
    if (write_routed) {
      if (routed_packed == nullptr || routed_scales == nullptr ||
          ((reinterpret_cast<uintptr_t>(routed_packed) |
            reinterpret_cast<uintptr_t>(routed_scales)) & 15) != 0 ||
          !std::isfinite(routed_input_scale) || routed_input_scale <= 0.0f) {
        throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                         "invalid routed FP16 NVFP4 quantization bindings");
      }
    }
    if (decode) {
      if (write_routed) {
        add_rms_norm_nvfp4_f16_kernel<true, true><<<1, kNormThreads, 0, stream>>>(
            static_cast<const uint4*>(addend), static_cast<uint4*>(residual),
            static_cast<const uint4*>(norm_weight), static_cast<uint4*>(normalized),
            static_cast<uint32_t*>(packed), static_cast<uint8_t*>(scales),
            rows, epsilon, input_scale, layout, static_cast<uint32_t*>(routed_packed),
            static_cast<uint8_t*>(routed_scales), routed_input_scale);
      } else {
        add_rms_norm_nvfp4_f16_kernel<false, true><<<1, kNormThreads, 0, stream>>>(
            static_cast<const uint4*>(addend), static_cast<uint4*>(residual),
            static_cast<const uint4*>(norm_weight), static_cast<uint4*>(normalized),
            static_cast<uint32_t*>(packed), static_cast<uint8_t*>(scales),
            rows, epsilon, input_scale, layout, nullptr, nullptr, 0.0f);
      }
    } else if (write_routed) {
      add_rms_norm_nvfp4_f16_kernel<true><<<padded_rows, kNormThreads, 0, stream>>>(
          static_cast<const uint4*>(addend), static_cast<uint4*>(residual),
          static_cast<const uint4*>(norm_weight), static_cast<uint4*>(normalized),
          static_cast<uint32_t*>(packed), static_cast<uint8_t*>(scales),
          rows, epsilon, input_scale, layout, static_cast<uint32_t*>(routed_packed),
          static_cast<uint8_t*>(routed_scales), routed_input_scale);
    } else {
      add_rms_norm_nvfp4_f16_kernel<false><<<padded_rows, kNormThreads, 0, stream>>>(
          static_cast<const uint4*>(addend), static_cast<uint4*>(residual),
          static_cast<const uint4*>(norm_weight), static_cast<uint4*>(normalized),
          static_cast<uint32_t*>(packed), static_cast<uint8_t*>(scales),
          rows, epsilon, input_scale, layout, nullptr, nullptr, 0.0f);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_swiglu_split_nvfp4_prefill_f16(
    const void* gate, const void* up, void* packed, void* scales,
    int32_t rows, float input_scale, cudaStream_t stream) {
  using namespace apxinf::cuda_new::cutlass_ops_f16;
  return apxinf::framework::abi_boundary([&] {
    const int padded_rows = padded_scale_rows(rows, kIntermediate);
    const auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
        cute::make_shape(1, rows, kIntermediate, 1));
    constexpr int kRowsPerCta = kSwiGluThreads / (kIntermediate / kScaleVec);
    static_assert(kScaleAtomRows % kRowsPerCta == 0);
    swiglu_split_nvfp4_prefill_f16_kernel<<<padded_rows / kRowsPerCta, kSwiGluThreads, 0, stream>>>(
        static_cast<const uint4*>(gate), static_cast<const uint4*>(up),
        static_cast<uint64_t*>(packed), static_cast<uint8_t*>(scales),
        rows, input_scale, layout);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}
