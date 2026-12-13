#pragma once

#if defined(ENABLE_NVIDIA_API)

#include "gpu_utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace wginfer::cuda {

inline bool has_sm80_tensor_cores(const void *kernel_func) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel_func));
    // PTX built for an older target can also be JIT-compiled on a newer GPU.
    return attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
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

template <typename T>
__device__ __forceinline__ uint4 load_a_fragment_trans(const T *row) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    uint4 result;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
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

} // namespace wginfer::cuda

#endif // ENABLE_NVIDIA_API
