#include "gated_rms_norm_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cstddef>

namespace {

template <typename T>
__device__ __forceinline__ float warp_reduce_sum_float(float local_val) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        local_val += __shfl_xor_sync(0xffffffff, local_val, stride);
    }
    return local_val;
}

template <const int BLOCK_SIZE = 256>
__device__ __forceinline__ float block_reduce_sum_float(float local_val) {
    constexpr int warp_per_block = CEIL(BLOCK_SIZE, 32);
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    __shared__ float shared_val[warp_per_block];

    local_val = warp_reduce_sum_float<float>(local_val);
    if (lane_id == 0) {
        shared_val[warp_id] = local_val;
    }
    __syncthreads();

    float lane_val = lane_id < warp_per_block ? shared_val[lane_id] : 0.0f;
    return warp_reduce_sum_float<float>(lane_val);
}

template <typename T>
__global__ void gated_rms_norm_kernel(
    T *out,
    const T *in,
    const T *gate,
    const T *weight,
    size_t M,
    size_t N,
    float eps,
    size_t gate_group_size,
    size_t gate_group_stride) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= M) {
        return;
    }

    const size_t gate_row_offset =
        (gate_group_size > 0 && gate_group_stride > 0)
            ? ((row / gate_group_size) * gate_group_stride + (row % gate_group_size) * N)
            : (row * N);

    float sum_thread = 0.0f;
    for (size_t col = static_cast<size_t>(threadIdx.x); col < N; col += static_cast<size_t>(blockDim.x)) {
        const float x = to_float(in[row * N + col]);
        sum_thread += x * x;
    }

    const float sum_block = block_reduce_sum_float<>(sum_thread);
    const float mean_sq = sum_block / static_cast<float>(N);
    const float scale_rms = rsqrtf(mean_sq + eps);

    for (size_t col = static_cast<size_t>(threadIdx.x); col < N; col += static_cast<size_t>(blockDim.x)) {
        const float x = to_float(in[row * N + col]);
        const float g = to_float(gate[gate_row_offset + col]);
        const float w = to_float(weight[col]);
        const float silu = g / (1.0f + expf(-g));
        const float y = x * scale_rms * w * silu;
        out[row * N + col] = from_float<T>(y);
    }
}

template <typename T>
__global__ void gated_rms_norm_n128_vec_kernel(
    T *__restrict__ out,
    const T *__restrict__ in,
    const T *__restrict__ gate,
    const T *__restrict__ weight,
    size_t M,
    float eps,
    size_t gate_group_size,
    size_t gate_group_stride) {
    constexpr size_t kN = 128;
    constexpr int kWarpsPerBlock = 4;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_id = static_cast<int>(threadIdx.x & 31);
    const size_t row = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + static_cast<size_t>(warp_id);
    if (row >= M) {
        return;
    }

    const size_t gate_row_offset =
        (gate_group_size > 0 && gate_group_stride > 0)
            ? ((row / gate_group_size) * gate_group_stride + (row % gate_group_size) * kN)
            : (row * kN);

    const size_t vec_col = static_cast<size_t>(lane_id);
    const uint2 x_vec = reinterpret_cast<const uint2 *>(in + row * kN)[vec_col];
    const T *x_elems = reinterpret_cast<const T *>(&x_vec);

    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float xf = to_float(x_elems[i]);
        sum_sq += xf * xf;
    }
    sum_sq = warp_reduce_sum_float<float>(sum_sq);
    const float scale_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    const uint2 g_vec = reinterpret_cast<const uint2 *>(gate + gate_row_offset)[vec_col];
    const uint2 w_vec = reinterpret_cast<const uint2 *>(weight)[vec_col];
    const T *g_elems = reinterpret_cast<const T *>(&g_vec);
    const T *w_elems = reinterpret_cast<const T *>(&w_vec);

    uint2 out_vec;
    T *out_elems = reinterpret_cast<T *>(&out_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float xf = to_float(x_elems[i]);
        const float gf = to_float(g_elems[i]);
        const float wf = to_float(w_elems[i]);
        const float silu = gf / (1.0f + expf(-gf));
        out_elems[i] = from_float<T>(xf * scale_rms * wf * silu);
    }
    reinterpret_cast<uint2 *>(out + row * kN)[vec_col] = out_vec;
}

template <typename T>
void launch_gated_rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *gate,
    const std::byte *weight,
    size_t M,
    size_t N,
    float eps,
    wginferStream_t stream,
    size_t gate_group_size,
    size_t gate_group_stride) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if constexpr (sizeof(T) == 2) {
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(out) |
                                   reinterpret_cast<uintptr_t>(in) |
                                   reinterpret_cast<uintptr_t>(gate) |
                                   reinterpret_cast<uintptr_t>(weight);
        const bool strided_aligned =
            (gate_group_size == 0 || gate_group_stride == 0) || (gate_group_stride % 4 == 0);
        if (N == 128 && (ptr_bits % alignof(uint2)) == 0 && strided_aligned) {
            constexpr int block_size = 128;
            const int grid_size = static_cast<int>(CEIL(M, static_cast<size_t>(4)));
            gated_rms_norm_n128_vec_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
                reinterpret_cast<T *>(out),
                reinterpret_cast<const T *>(in),
                reinterpret_cast<const T *>(gate),
                reinterpret_cast<const T *>(weight),
                M,
                eps,
                gate_group_size,
                gate_group_stride);
            return;
        }
    }

    constexpr int block_size = 256;
    const int grid_size = static_cast<int>(M);
    gated_rms_norm_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(
        reinterpret_cast<T *>(out),
        reinterpret_cast<const T *>(in),
        reinterpret_cast<const T *>(gate),
        reinterpret_cast<const T *>(weight),
        M,
        N,
        eps,
        gate_group_size,
        gate_group_stride);
}

} // namespace

namespace wginfer::ops::nvidia {

void gated_rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *gate,
    const std::byte *weight,
    wginferDataType_t dtype,
    size_t M,
    size_t N,
    float eps,
    wginferStream_t stream,
    size_t gate_group_size,
    size_t gate_group_stride) {
    if (M == 0 || N == 0) {
        return;
    }

    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_gated_rms_norm<float>(out, in, gate, weight, M, N, eps, stream, gate_group_size, gate_group_stride);
        break;
    case WGINFER_DTYPE_F16:
        launch_gated_rms_norm<half>(out, in, gate, weight, M, N, eps, stream, gate_group_size, gate_group_stride);
        break;
    case WGINFER_DTYPE_BF16:
        launch_gated_rms_norm<__nv_bfloat16>(out, in, gate, weight, M, N, eps, stream, gate_group_size, gate_group_stride);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
