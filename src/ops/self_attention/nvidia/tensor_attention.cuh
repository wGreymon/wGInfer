#pragma once

#include "../../../utils/cuda_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace wginfer::ops::nvidia::attention {

constexpr int row_padding = 8;
bool has_tensor_cores();

// All rows start on a 16-byte boundary. Pad the last tile with zeros.
template <int Threads, typename T>
__device__ void stage_rows(T *tile, const T *src, int width, int count, int capacity,
                           const size_t *rows, size_t first_row = 0, size_t stride = 1) {
    constexpr int elements = sizeof(uint4) / sizeof(T);
    const int vectors = width / elements;
    for (int i = threadIdx.x; i < capacity * vectors; i += Threads) {
        const int row = i / vectors;
        const int col = (i % vectors) * elements;
        uint4 value{};
        if (row < count) {
            const size_t index = rows ? rows[row] : first_row + row * stride;
            value = *reinterpret_cast<const uint4 *>(src + index * width + col);
        }
        *reinterpret_cast<uint4 *>(tile + row * (width + row_padding) + col) = value;
    }
}

#if __CUDA_ARCH__ >= 800
using wginfer::cuda::cp_async_16;
using wginfer::cuda::cp_async_commit;
using wginfer::cuda::cp_async_wait;
using wginfer::cuda::load_a_fragment;
using wginfer::cuda::load_b_fragment;
using wginfer::cuda::mma_tile;
#endif

} // namespace wginfer::ops::nvidia::attention
