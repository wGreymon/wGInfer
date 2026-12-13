#include "mul_sigmoid_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cstdint>

namespace {

template <typename T>
__global__ void mul_sigmoid_kernel(T *out, const T *in, const T *gate, size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + static_cast<size_t>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const float x = to_float(in[idx]);
    const float g = to_float(gate[idx]);
    out[idx] = from_float<T>(x / (1.0f + expf(-g)));
}

template <typename T>
__global__ void mul_sigmoid_vec_kernel(
    T *__restrict__ out,
    const T *__restrict__ in,
    const T *__restrict__ gate,
    size_t vec_count) {
    constexpr size_t kVecElems = sizeof(uint4) / sizeof(T);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + static_cast<size_t>(threadIdx.x);
    if (idx >= vec_count) {
        return;
    }
    const uint4 x_vec = reinterpret_cast<const uint4 *>(in)[idx];
    const uint4 g_vec = reinterpret_cast<const uint4 *>(gate)[idx];
    const T *x_elems = reinterpret_cast<const T *>(&x_vec);
    const T *g_elems = reinterpret_cast<const T *>(&g_vec);
    uint4 out_vec;
    T *out_elems = reinterpret_cast<T *>(&out_vec);
#pragma unroll
    for (size_t i = 0; i < kVecElems; ++i) {
        const float x = to_float(x_elems[i]);
        const float g = to_float(g_elems[i]);
        out_elems[i] = from_float<T>(x / (1.0f + expf(-g)));
    }
    reinterpret_cast<uint4 *>(out)[idx] = out_vec;
}

template <typename T>
void launch_mul_sigmoid(std::byte *out, const std::byte *in, const std::byte *gate, size_t total, wginferStream_t stream) {
    constexpr int block_size = 256;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    constexpr size_t kVecElems = sizeof(uint4) / sizeof(T);
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(gate);
    if ((ptr_bits & 0xFULL) == 0 && (total % kVecElems) == 0) {
        const size_t vec_count = total / kVecElems;
        const int grid_size = static_cast<int>(CEIL(vec_count, static_cast<size_t>(block_size)));
        mul_sigmoid_vec_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
            reinterpret_cast<T *>(out),
            reinterpret_cast<const T *>(in),
            reinterpret_cast<const T *>(gate),
            vec_count);
        return;
    }
    const int grid_size = static_cast<int>(CEIL(total, static_cast<size_t>(block_size)));
    mul_sigmoid_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in), reinterpret_cast<const T *>(gate), total);
}

} // namespace

namespace wginfer::ops::nvidia {

void mul_sigmoid(std::byte *out, const std::byte *in, const std::byte *gate, wginferDataType_t dtype, size_t M, size_t N, wginferStream_t stream) {
    const size_t total = M * N;
    if (total == 0) {
        return;
    }
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_mul_sigmoid<float>(out, in, gate, total, stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_mul_sigmoid<half>(out, in, gate, total, stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_mul_sigmoid<__nv_bfloat16>(out, in, gate, total, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
