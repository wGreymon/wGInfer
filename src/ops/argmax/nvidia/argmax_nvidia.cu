#include "../../../core/context/context.hpp"
#include "../../../tensor/tensor.hpp"
#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"
#include "argmax_nvidia.cuh"
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kMaxArgmaxBlocks = 128;
constexpr int kSingleBlockThreshold = 4096;

__device__ __forceinline__ bool is_better(float val, int64_t idx, float best_val, int64_t best_idx) {
    if (idx < 0) return false;
    return best_idx < 0 || val > best_val || (val == best_val && idx < best_idx);
}

__device__ __forceinline__ void warp_argmax(float local_val, int64_t local_idx, float &max_val, int64_t &max_idx) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffff, local_val, stride);
        const int64_t other_idx = __shfl_down_sync(0xffffffff, local_idx, stride);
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
__device__ __forceinline__ void block_argmax_reduce(float thread_val, int64_t thread_idx,
                                                    float &out_val, int64_t &out_idx) {
    constexpr int warps = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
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
}

template <typename T, int BLOCK_SIZE>
__global__ void argmax_single_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    float best_val = -INFINITY;
    int64_t best_idx = -1;
    for (size_t i = threadIdx.x; i < numel; i += BLOCK_SIZE) {
        const float v = to_float(vals[i]);
        const int64_t idx = static_cast<int64_t>(i);
        if (is_better(v, idx, best_val, best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }
    float final_val = 0.0f;
    int64_t final_idx = 0;
    block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        *max_idx = final_idx;
        *max_val = from_float<T>(final_val);
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void argmax_stage1_kernel(float *block_vals, int64_t *block_idxs,
                                     const T *vals, size_t numel) {
    const size_t tid_global = static_cast<size_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    const size_t total_threads = static_cast<size_t>(gridDim.x) * BLOCK_SIZE;

    float best_val = -INFINITY;
    int64_t best_idx = -1;

    if ((reinterpret_cast<uintptr_t>(vals) & 0xF) == 0) {
        constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
        const size_t n_packs = numel / VEC;
        const uint4 *vec_vals = reinterpret_cast<const uint4 *>(vals);
        for (size_t p = tid_global; p < n_packs; p += total_threads) {
            const uint4 u = vec_vals[p];
            const T *elems = reinterpret_cast<const T *>(&u);
            const size_t base = p * VEC;
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                const float v = to_float(elems[j]);
                const int64_t idx = static_cast<int64_t>(base + j);
                if (is_better(v, idx, best_val, best_idx)) {
                    best_val = v;
                    best_idx = idx;
                }
            }
        }
        const size_t tail_start = n_packs * VEC;
        for (size_t i = tail_start + tid_global; i < numel; i += total_threads) {
            const float v = to_float(vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    } else {
        for (size_t i = tid_global; i < numel; i += total_threads) {
            const float v = to_float(vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    }

    float final_val = -INFINITY;
    int64_t final_idx = -1;
    block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        block_vals[blockIdx.x] = final_val;
        block_idxs[blockIdx.x] = final_idx;
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void argmax_stage2_kernel(int64_t *max_idx, T *max_val,
                                     const float *block_vals, const int64_t *block_idxs,
                                     size_t count) {
    const float best_val = static_cast<size_t>(threadIdx.x) < count ? block_vals[threadIdx.x] : -INFINITY;
    const int64_t best_idx = static_cast<size_t>(threadIdx.x) < count ? block_idxs[threadIdx.x] : -1;

    float final_val = 0.0f;
    int64_t final_idx = 0;
    block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        *max_idx = final_idx;
        *max_val = from_float<T>(final_val);
    }
}

} // namespace

namespace wginfer::ops::nvidia {

size_t argmax_workspace_bytes(size_t numel) {
    if (numel <= static_cast<size_t>(kSingleBlockThreshold)) {
        return 0;
    }
    return static_cast<size_t>(kMaxArgmaxBlocks) * (sizeof(int64_t) + sizeof(float));
}

void argmax(int64_t *max_idx, std::byte *max_val, const std::byte *vals, wginferDataType_t type, size_t numel,
            wginferStream_t stream, std::byte *workspace) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (numel == 0) {
        CUDA_CHECK(cudaMemsetAsync(max_idx, 0, sizeof(int64_t), cuda_stream));
        size_t elem_bytes = 0;
        switch (type) {
        case WGINFER_DTYPE_F32: elem_bytes = sizeof(float); break;
        case WGINFER_DTYPE_F16: elem_bytes = sizeof(half); break;
        case WGINFER_DTYPE_BF16: elem_bytes = sizeof(__nv_bfloat16); break;
        default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
        CUDA_CHECK(cudaMemsetAsync(max_val, 0, elem_bytes, cuda_stream));
        return;
    }

    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        if (numel <= static_cast<size_t>(kSingleBlockThreshold)) {
            argmax_single_kernel<T, 256><<<1, 256, 0, cuda_stream>>>(
                max_idx, reinterpret_cast<T *>(max_val), reinterpret_cast<const T *>(vals), numel);
            return;
        }
        constexpr int stage1_block = 256;
        constexpr int stage2_block = 128;
        const size_t blocks = std::min<size_t>(kMaxArgmaxBlocks, CEIL(numel, static_cast<size_t>(stage1_block) * 8));
        std::byte *ws = workspace;
        if (!ws) {
            static thread_local TensorBuffer ws_buf;
            auto scratch = ws_buf.get({argmax_workspace_bytes(numel)}, WGINFER_DTYPE_BYTE,
                                      WGINFER_DEVICE_NVIDIA, core::context().runtime().deviceId());
            ws = scratch->data();
        }
        int64_t *block_idxs = reinterpret_cast<int64_t *>(ws);
        float *block_vals = reinterpret_cast<float *>(block_idxs + kMaxArgmaxBlocks);
        argmax_stage1_kernel<T, stage1_block><<<static_cast<unsigned>(blocks), stage1_block, 0, cuda_stream>>>(
            block_vals, block_idxs, reinterpret_cast<const T *>(vals), numel);
        argmax_stage2_kernel<T, stage2_block><<<1, stage2_block, 0, cuda_stream>>>(
            max_idx, reinterpret_cast<T *>(max_val), block_vals, block_idxs, blocks);
    };

    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
