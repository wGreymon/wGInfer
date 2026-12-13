#include "wginfer.h"
#include "rms_norm_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"
#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T local_val) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        local_val += __shfl_xor_sync(0xffffffff, local_val, stride);
    }
    return local_val;
}

template <typename T, const int BLOCK_SIZE = 256>
__device__ __forceinline__ T block_reduce_sum(T local_val) {
    constexpr int warp_per_block = CEIL(BLOCK_SIZE, 32);
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    __shared__ T shared_val[warp_per_block];

    local_val = warp_reduce_sum(local_val);
    if (lane_id == 0) {
        shared_val[warp_id] = local_val;
    }
    __syncthreads();

    T lane_val = lane_id < warp_per_block ? shared_val[lane_id] : 0;
    return warp_reduce_sum(lane_val);
}

template <typename T> __device__ __forceinline__ float to_float_t(T v) {
    return static_cast<float>(v);
}
template <> __device__ __forceinline__ float to_float_t(half v) {
    return __half2float(v);
}
template <> __device__ __forceinline__ float to_float_t(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T> __device__ __forceinline__ T from_float_t(float v) {
    return static_cast<T>(v);
}
template <> __device__ __forceinline__ half from_float_t<half>(float v) {
    return __float2half(v);
}
template <> __device__ __forceinline__ __nv_bfloat16 from_float_t<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <typename T, bool FUSED, int BLOCK_SIZE = 256>
__global__ void rms_norm_scalar_kernel(T *out, T *residual, const T *addend,
                                       const T *weight, size_t M, size_t N, float eps) {
    const size_t row_id = blockIdx.x;
    if (row_id >= M) return;

    const int tid = threadIdx.x;
    T *res_row = residual + row_id * N;
    const T *add_row = FUSED ? (addend + row_id * N) : nullptr;
    T *out_row = out + row_id * N;

    float sum_thread = 0.0f;
    for (size_t i = tid; i < N; i += BLOCK_SIZE) {
        float v = to_float_t(res_row[i]);
        if constexpr (FUSED) {
            T updated = from_float_t<T>(v + to_float_t(add_row[i]));
            res_row[i] = updated;
            v = to_float_t(updated);
        }
        sum_thread += v * v;
    }

    const float sum_block = block_reduce_sum<float, BLOCK_SIZE>(sum_thread);
    const float scale_rms = rsqrtf(sum_block / static_cast<float>(N) + eps);
    if constexpr (FUSED) {
        // Ensure all residual updates are visible when out == residual or in two-pass reads.
        __syncthreads();
    }

    for (size_t i = tid; i < N; i += BLOCK_SIZE) {
        const float x = to_float_t(res_row[i]);
        const float w = to_float_t(weight[i]);
        out_row[i] = from_float_t<T>(x * w * scale_rms);
    }
}

template <typename T, bool FUSED, bool SINGLE_PASS, int BLOCK_SIZE = 256>
__global__ void rms_norm_vec_kernel(T *out, T *residual, const T *addend,
                                    const T *weight, size_t M, size_t N, float eps) {
    const size_t row_id = blockIdx.x;
    if (row_id >= M) return;

    constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
    const size_t num_packs = N / VEC;
    const int tid = threadIdx.x;

    T *res_row = residual + row_id * N;
    const T *add_row = FUSED ? (addend + row_id * N) : nullptr;
    T *out_row = out + row_id * N;

    auto *res_packs = reinterpret_cast<uint4 *>(res_row);
    const auto *add_packs = FUSED ? reinterpret_cast<const uint4 *>(add_row) : nullptr;
    const auto *w_packs = reinterpret_cast<const uint4 *>(weight);
    auto *out_packs = reinterpret_cast<uint4 *>(out_row);

    if constexpr (SINGLE_PASS) {
        float vals[VEC] = {};
        float sum_thread = 0.0f;
        if (static_cast<size_t>(tid) < num_packs) {
            uint4 r_u4 = res_packs[tid];
            T *r_elems = reinterpret_cast<T *>(&r_u4);
            if constexpr (FUSED) {
                uint4 a_u4 = add_packs[tid];
                const T *a_elems = reinterpret_cast<const T *>(&a_u4);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    const T updated = from_float_t<T>(to_float_t(r_elems[j]) + to_float_t(a_elems[j]));
                    r_elems[j] = updated;
                    vals[j] = to_float_t(updated);
                    sum_thread += vals[j] * vals[j];
                }
                res_packs[tid] = r_u4;
            } else {
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    vals[j] = to_float_t(r_elems[j]);
                    sum_thread += vals[j] * vals[j];
                }
            }
        }

        const float sum_block = block_reduce_sum<float, BLOCK_SIZE>(sum_thread);
        const float scale_rms = rsqrtf(sum_block / static_cast<float>(N) + eps);

        if (static_cast<size_t>(tid) < num_packs) {
            const uint4 w_u4 = w_packs[tid];
            const T *w_elems = reinterpret_cast<const T *>(&w_u4);
            uint4 out_u4;
            T *out_elems = reinterpret_cast<T *>(&out_u4);
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                out_elems[j] = from_float_t<T>(vals[j] * to_float_t(w_elems[j]) * scale_rms);
            }
            out_packs[tid] = out_u4;
        }
    } else {
        float sum_thread = 0.0f;
        for (size_t p = tid; p < num_packs; p += BLOCK_SIZE) {
            uint4 r_u4 = res_packs[p];
            T *r_elems = reinterpret_cast<T *>(&r_u4);
            if constexpr (FUSED) {
                const uint4 a_u4 = add_packs[p];
                const T *a_elems = reinterpret_cast<const T *>(&a_u4);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    const T updated = from_float_t<T>(to_float_t(r_elems[j]) + to_float_t(a_elems[j]));
                    r_elems[j] = updated;
                    const float v = to_float_t(updated);
                    sum_thread += v * v;
                }
                res_packs[p] = r_u4;
            } else {
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    const float v = to_float_t(r_elems[j]);
                    sum_thread += v * v;
                }
            }
        }

        const float sum_block = block_reduce_sum<float, BLOCK_SIZE>(sum_thread);
        const float scale_rms = rsqrtf(sum_block / static_cast<float>(N) + eps);
        if constexpr (FUSED) {
            __syncthreads();
        }

        for (size_t p = tid; p < num_packs; p += BLOCK_SIZE) {
            const uint4 r_u4 = res_packs[p];
            const uint4 w_u4 = w_packs[p];
            const T *r_elems = reinterpret_cast<const T *>(&r_u4);
            const T *w_elems = reinterpret_cast<const T *>(&w_u4);
            uint4 out_u4;
            T *out_elems = reinterpret_cast<T *>(&out_u4);
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                out_elems[j] = from_float_t<T>(to_float_t(r_elems[j]) * to_float_t(w_elems[j]) * scale_rms);
            }
            out_packs[p] = out_u4;
        }
    }
}

template <typename T, bool FUSED>
void launch_rms_norm_typed(T *out, T *residual, const T *addend, const T *weight,
                           size_t M, size_t N, float eps, cudaStream_t stream) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>(M);
    constexpr int vec = static_cast<int>(sizeof(uint4) / sizeof(T));
    uintptr_t mask = reinterpret_cast<uintptr_t>(out) |
                     reinterpret_cast<uintptr_t>(residual) |
                     reinterpret_cast<uintptr_t>(weight);
    if constexpr (FUSED) {
        mask |= reinterpret_cast<uintptr_t>(addend);
    }
    const bool aligned_16 = (mask & 0xF) == 0 && (N % vec) == 0;
    if (aligned_16) {
        const size_t num_packs = N / vec;
        if (num_packs <= block_size) {
            rms_norm_vec_kernel<T, FUSED, true, block_size><<<grid_size, block_size, 0, stream>>>(
                out, residual, addend, weight, M, N, eps);
        } else {
            rms_norm_vec_kernel<T, FUSED, false, block_size><<<grid_size, block_size, 0, stream>>>(
                out, residual, addend, weight, M, N, eps);
        }
    } else {
        rms_norm_scalar_kernel<T, FUSED, block_size><<<grid_size, block_size, 0, stream>>>(
            out, residual, addend, weight, M, N, eps);
    }
}

} // namespace

namespace wginfer::ops::nvidia {

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              wginferDataType_t type, size_t M, size_t N, float eps,
              wginferStream_t stream) {
    if (M == 0 || N == 0) return;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (type) {
    case WGINFER_DTYPE_F32:
        launch_rms_norm_typed<float, false>(
            reinterpret_cast<float *>(out),
            const_cast<float *>(reinterpret_cast<const float *>(in)),
            nullptr, reinterpret_cast<const float *>(weight), M, N, eps, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_rms_norm_typed<half, false>(
            reinterpret_cast<half *>(out),
            const_cast<half *>(reinterpret_cast<const half *>(in)),
            nullptr, reinterpret_cast<const half *>(weight), M, N, eps, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_rms_norm_typed<__nv_bfloat16, false>(
            reinterpret_cast<__nv_bfloat16 *>(out),
            const_cast<__nv_bfloat16 *>(reinterpret_cast<const __nv_bfloat16 *>(in)),
            nullptr, reinterpret_cast<const __nv_bfloat16 *>(weight), M, N, eps, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_add_rms_norm(std::byte *out, std::byte *residual, const std::byte *addend,
                        const std::byte *weight, wginferDataType_t type,
                        size_t M, size_t N, float eps, wginferStream_t stream) {
    if (M == 0 || N == 0) return;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (type) {
    case WGINFER_DTYPE_F32:
        launch_rms_norm_typed<float, true>(
            reinterpret_cast<float *>(out), reinterpret_cast<float *>(residual),
            reinterpret_cast<const float *>(addend), reinterpret_cast<const float *>(weight),
            M, N, eps, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_rms_norm_typed<half, true>(
            reinterpret_cast<half *>(out), reinterpret_cast<half *>(residual),
            reinterpret_cast<const half *>(addend), reinterpret_cast<const half *>(weight),
            M, N, eps, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_rms_norm_typed<__nv_bfloat16, true>(
            reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<__nv_bfloat16 *>(residual),
            reinterpret_cast<const __nv_bfloat16 *>(addend),
            reinterpret_cast<const __nv_bfloat16 *>(weight), M, N, eps, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
