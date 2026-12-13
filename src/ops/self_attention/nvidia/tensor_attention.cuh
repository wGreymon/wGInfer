#pragma once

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
template <typename T>
__device__ __forceinline__ void mma_tile(float (&sum)[4], uint4 a, uint2 b) {
    if constexpr (std::is_same_v<T, half>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
}

template <typename T>
__device__ __forceinline__ uint4 load_a_fragment(const T *row) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    uint4 result;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
        : "r"(address) : "memory");
    return result;
}

template <bool TRANSPOSE, typename T>
__device__ __forceinline__ uint2 load_b_fragment(const T *row) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    uint2 result;
    if constexpr (TRANSPOSE) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(result.x), "=r"(result.y) : "r"(address) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(result.x), "=r"(result.y) : "r"(address) : "memory");
    }
    return result;
}

__device__ __forceinline__ void cp_async_16(void *smem_dst, const void *gmem_src) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

} // namespace wginfer::ops::nvidia::attention
