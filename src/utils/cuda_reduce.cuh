#pragma once

#if defined(ENABLE_NVIDIA_API)

#include "gpu_utils.hpp"
#include "wginfer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace wginfer::cuda {

template <typename T = float>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    }
    return val;
}

template <int BLOCK_SIZE = 256, typename T = float>
__device__ __forceinline__ T block_reduce_sum(T val) {
    static_assert(BLOCK_SIZE > 0 && BLOCK_SIZE <= 1024);
    constexpr int kWarps = CEIL(BLOCK_SIZE, 32);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    __shared__ T smem[kWarps];

    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    T sum = (lane_id < kWarps) ? smem[lane_id] : T(0);
    sum = warp_reduce_sum(sum);
    __syncthreads();
    return sum;
}

__device__ __forceinline__ bool is_better(float val, int64_t idx, float best_val, int64_t best_idx) {
    if (idx < 0) {
        return false;
    }
    return best_idx < 0 || val > best_val || (val == best_val && idx < best_idx);
}

__device__ __forceinline__ void warp_argmax(float local_val, int64_t local_idx, float &max_val, int64_t &max_idx) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, local_val, stride);
        const int64_t other_idx = __shfl_down_sync(0xffffffffu, local_idx, stride);
        if (is_better(other_val, other_idx, local_val, local_idx)) {
            local_val = other_val;
            local_idx = other_idx;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        max_val = local_val;
        max_idx = local_idx;
    }
}

template <int BLOCK_SIZE>
__device__ __forceinline__ void block_argmax_reduce(
    float thread_val,
    int64_t thread_idx,
    float &out_val,
    int64_t &out_idx) {
    constexpr int warps = BLOCK_SIZE / 32;
    const int warp_id = static_cast<int>(threadIdx.x) / 32;
    const int lane_id = static_cast<int>(threadIdx.x) % 32;
    __shared__ float vals_shared[warps];
    __shared__ int64_t idxs_shared[warps];

    float warp_val = thread_val;
    int64_t warp_idx = thread_idx;
    warp_argmax(thread_val, thread_idx, warp_val, warp_idx);

    if (lane_id == 0) {
        vals_shared[warp_id] = warp_val;
        idxs_shared[warp_id] = warp_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float lane_val = lane_id < warps ? vals_shared[lane_id] : -INFINITY;
        const int64_t lane_idx = lane_id < warps ? idxs_shared[lane_id] : -1;
        warp_argmax(lane_val, lane_idx, out_val, out_idx);
    }
    __syncthreads();
}

__device__ __forceinline__ float softplus_stable(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return expf(x);
    }
    return log1pf(expf(x));
}

__device__ __forceinline__ float read_scalar_as_float(const std::byte *data, wginferDataType_t dtype, size_t idx) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        return reinterpret_cast<const float *>(data)[idx];
    case WGINFER_DTYPE_F16:
        return __half2float(reinterpret_cast<const half *>(data)[idx]);
    case WGINFER_DTYPE_BF16:
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(data)[idx]);
    default:
        return 0.0f;
    }
}

} // namespace wginfer::cuda

#endif // ENABLE_NVIDIA_API
