#include "../../../core/context/context.hpp"
#include "../../../tensor/tensor.hpp"
#include "../../../utils.hpp"
#include "../../../utils/cuda_reduce.cuh"
#include "../../../utils/gpu_utils.hpp"
#include "argmax_nvidia.cuh"
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kMaxArgmaxBlocks = 128;
constexpr int kSingleBlockThreshold = 4096;

template <typename T, int BLOCK_SIZE>
__global__ void argmax_single_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    float best_val = -INFINITY;
    int64_t best_idx = -1;
    for (size_t i = threadIdx.x; i < numel; i += BLOCK_SIZE) {
        const float v = to_float(vals[i]);
        const int64_t idx = static_cast<int64_t>(i);
        if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }
    float final_val = 0.0f;
    int64_t final_idx = 0;
    wginfer::cuda::block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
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
                if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                    best_val = v;
                    best_idx = idx;
                }
            }
        }
        const size_t tail_start = n_packs * VEC;
        for (size_t i = tail_start + tid_global; i < numel; i += total_threads) {
            const float v = to_float(vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    } else {
        for (size_t i = tid_global; i < numel; i += total_threads) {
            const float v = to_float(vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    }

    float final_val = -INFINITY;
    int64_t final_idx = -1;
    wginfer::cuda::block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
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
    wginfer::cuda::block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        *max_idx = final_idx;
        *max_val = from_float<T>(final_val);
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void argmax_rows_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t cols) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (cols == 0) {
        if (threadIdx.x == 0) {
            max_idx[row] = 0;
            max_val[row] = from_float<T>(0.0f);
        }
        return;
    }
    const T *row_vals = vals + row * cols;
    float best_val = -INFINITY;
    int64_t best_idx = -1;

    if ((reinterpret_cast<uintptr_t>(row_vals) & 0xF) == 0) {
        constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
        const size_t n_packs = cols / VEC;
        const uint4 *vec_vals = reinterpret_cast<const uint4 *>(row_vals);
        for (size_t p = threadIdx.x; p < n_packs; p += BLOCK_SIZE) {
            const uint4 u = vec_vals[p];
            const T *elems = reinterpret_cast<const T *>(&u);
            const size_t base = p * VEC;
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                const float v = to_float(elems[j]);
                const int64_t idx = static_cast<int64_t>(base + j);
                if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                    best_val = v;
                    best_idx = idx;
                }
            }
        }
        const size_t tail_start = n_packs * VEC;
        for (size_t i = tail_start + threadIdx.x; i < cols; i += BLOCK_SIZE) {
            const float v = to_float(row_vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    } else {
        for (size_t i = threadIdx.x; i < cols; i += BLOCK_SIZE) {
            const float v = to_float(row_vals[i]);
            const int64_t idx = static_cast<int64_t>(i);
            if (wginfer::cuda::is_better(v, idx, best_val, best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    }

    float final_val = -INFINITY;
    int64_t final_idx = -1;
    wginfer::cuda::block_argmax_reduce<BLOCK_SIZE>(best_val, best_idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        max_idx[row] = final_idx;
        max_val[row] = from_float<T>(final_val);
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

void argmax_rows(int64_t *max_idx, std::byte *max_val, const std::byte *vals,
                 wginferDataType_t type, size_t rows, size_t cols, wginferStream_t stream) {
    if (rows == 0) return;
    if (rows == 1) {
        argmax(max_idx, max_val, vals, type, cols, stream);
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        argmax_rows_kernel<T, 256><<<static_cast<unsigned>(rows), 256, 0, cuda_stream>>>(
            max_idx, reinterpret_cast<T *>(max_val), reinterpret_cast<const T *>(vals), cols);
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
