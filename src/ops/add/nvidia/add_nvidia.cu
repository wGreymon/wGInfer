#include "add_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cstdint>

namespace {

template <typename T>
__device__ T add_values(T a, T b) {
    return a + b;
}

__device__ float4 add_values(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <typename T, typename Pack>
__global__ void add_kernel(T *out, const T *a, const T *b, size_t numel) {
    constexpr size_t width = sizeof(Pack) / sizeof(T);
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t packs = numel / width;
    if (index < packs) {
        const Pack lhs = reinterpret_cast<const Pack *>(a)[index];
        const Pack rhs = reinterpret_cast<const Pack *>(b)[index];
        reinterpret_cast<Pack *>(out)[index] = add_values(lhs, rhs);
    } else if (index == packs) {
        for (size_t lane = 0; lane < numel % width; ++lane) {
            const size_t i = packs * width + lane;
            out[i] = a[i] + b[i];
        }
    }
}

template <typename T, typename Pack>
void launch_add(std::byte *out, const std::byte *a, const std::byte *b, size_t numel, cudaStream_t stream) {
    constexpr unsigned int threads = 256;
    constexpr size_t width = sizeof(Pack) / sizeof(T);
    const auto addresses = reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(a)
                           | reinterpret_cast<std::uintptr_t>(b);
    auto *dst = reinterpret_cast<T *>(out);
    const auto *lhs = reinterpret_cast<const T *>(a);
    const auto *rhs = reinterpret_cast<const T *>(b);
    if (addresses % alignof(Pack) == 0) {
        const dim3 grid(1 + (numel - 1) / (threads * width));
        add_kernel<T, Pack><<<grid, threads, 0, stream>>>(dst, lhs, rhs, numel);
    } else {
        const dim3 grid(1 + (numel - 1) / threads);
        add_kernel<T, T><<<grid, threads, 0, stream>>>(dst, lhs, rhs, numel);
    }
}

} // namespace

namespace wginfer::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, wginferDataType_t type,
         size_t numel, wginferStream_t stream) {
    if (numel == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (type) {
    case WGINFER_DTYPE_F32:
        launch_add<float, float4>(c, a, b, numel, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_add<half, half2>(c, a, b, numel, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_add<__nv_bfloat16, __nv_bfloat162>(c, a, b, numel, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
