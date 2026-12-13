#include "swiglu_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"
#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__device__ __forceinline__ T compute_swiglu(T gate_t, T up_t) {
    const float gate_val = to_float(gate_t);
    const float up_val = to_float(up_t);
    const float out_val = up_val * gate_val / (1.0f + __expf(-gate_val));
    return from_float<T>(out_val);
}

template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = compute_swiglu(gate[idx], up[idx]);
    }
}

template <typename T>
__global__ void swiglu_vec_kernel(T *out, const T *gate, const T *up, size_t n_packs) {
    constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_packs) return;

    const uint4 g_u4 = reinterpret_cast<const uint4 *>(gate)[tid];
    const uint4 u_u4 = reinterpret_cast<const uint4 *>(up)[tid];
    const T *g_elems = reinterpret_cast<const T *>(&g_u4);
    const T *u_elems = reinterpret_cast<const T *>(&u_u4);
    uint4 o_u4;
    T *o_elems = reinterpret_cast<T *>(&o_u4);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        o_elems[j] = compute_swiglu(g_elems[j], u_elems[j]);
    }
    reinterpret_cast<uint4 *>(out)[tid] = o_u4;
}

template <typename T>
__global__ void swiglu_packed_scalar_kernel(T *out, const T *gate_up, size_t rows, size_t di) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = rows * di;
    if (idx >= total) return;

    const size_t row = idx / di;
    const size_t col = idx % di;
    const T *row_ptr = gate_up + row * 2 * di;
    out[idx] = compute_swiglu(row_ptr[col], row_ptr[di + col]);
}

template <typename T>
__global__ void swiglu_packed_vec_kernel(T *out, const T *gate_up, size_t rows, size_t packs_per_row) {
    constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_packs = rows * packs_per_row;
    if (tid >= total_packs) return;

    const size_t row = tid / packs_per_row;
    const size_t pcol = tid % packs_per_row;
    const auto *gu_packs = reinterpret_cast<const uint4 *>(gate_up);
    const uint4 g_u4 = gu_packs[row * 2 * packs_per_row + pcol];
    const uint4 u_u4 = gu_packs[(row * 2 + 1) * packs_per_row + pcol];
    const T *g_elems = reinterpret_cast<const T *>(&g_u4);
    const T *u_elems = reinterpret_cast<const T *>(&u_u4);
    uint4 o_u4;
    T *o_elems = reinterpret_cast<T *>(&o_u4);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        o_elems[j] = compute_swiglu(g_elems[j], u_elems[j]);
    }
    reinterpret_cast<uint4 *>(out)[tid] = o_u4;
}

} // namespace

namespace wginfer::ops::nvidia {

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            wginferDataType_t type, size_t numel, wginferStream_t stream) {
    if (numel == 0) return;
    constexpr int block_size = 256;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
        const uintptr_t align = reinterpret_cast<uintptr_t>(out) |
                                reinterpret_cast<uintptr_t>(gate) |
                                reinterpret_cast<uintptr_t>(up);
        if ((align & 0xF) == 0 && (numel % VEC) == 0) {
            const size_t n_packs = numel / VEC;
            const int grid_size = static_cast<int>(CEIL(n_packs, block_size));
            swiglu_vec_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate),
                reinterpret_cast<const T *>(up), n_packs);
        } else {
            const int grid_size = static_cast<int>(CEIL(numel, block_size));
            swiglu_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate),
                reinterpret_cast<const T *>(up), numel);
        }
    };

    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

void swiglu_packed(std::byte *out, const std::byte *gate_up,
                   wginferDataType_t type, size_t rows, size_t di,
                   wginferStream_t stream) {
    if (rows == 0 || di == 0) return;
    constexpr int block_size = 256;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
        const uintptr_t align = reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(gate_up);
        if ((align & 0xF) == 0 && (di % VEC) == 0) {
            const size_t packs_per_row = di / VEC;
            const size_t total_packs = rows * packs_per_row;
            const int grid_size = static_cast<int>(CEIL(total_packs, block_size));
            swiglu_packed_vec_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate_up), rows, packs_per_row);
        } else {
            const size_t total = rows * di;
            const int grid_size = static_cast<int>(CEIL(total, block_size));
            swiglu_packed_scalar_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate_up), rows, di);
        }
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
