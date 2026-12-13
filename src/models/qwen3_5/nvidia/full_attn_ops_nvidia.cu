#include "qwen3_5_ops_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/cuda_reduce.cuh"
#include "../../../utils/gpu_utils.hpp"

#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ void full_attn_prep_head(
    T *__restrict__ q_out,
    T *__restrict__ gate_out,
    T *__restrict__ k_cache,
    T *__restrict__ v_cache,
    const T *__restrict__ q_proj,
    const T *__restrict__ k_proj,
    const T *__restrict__ v_proj,
    const T *__restrict__ q_norm_w,
    const T *__restrict__ k_norm_w,
    size_t seq,
    size_t h,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    size_t start_pos,
    float eps,
    float theta,
    size_t packed_qkv_stride) {
    extern __shared__ float norm_smem[];

    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t half = rotary_dim / 2;
    const float pos = static_cast<float>(start_pos + seq);

    const T *norm_src = nullptr;
    const T *norm_w = nullptr;
    T *rope_dst = nullptr;

    if (h < nh) {
        const size_t head_idx = seq * nh + h;
        const size_t q_off = packed_qkv_stride > 0
            ? (seq * packed_qkv_stride + h * (2 * dh))
            : (head_idx * (2 * dh));
        const T *q_row = q_proj + q_off;
        T *gate_dst = gate_out + head_idx * dh;
        for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
            gate_dst[d] = q_row[dh + d];
        }
        norm_src = q_row;
        norm_w = q_norm_w;
        rope_dst = q_out + head_idx * dh;
    } else {
        const size_t kh = h - nh;
        const size_t src_off = packed_qkv_stride > 0
            ? (seq * packed_qkv_stride + kh * dh)
            : ((seq * nkvh + kh) * dh);
        const size_t dst_head_idx = (start_pos + seq) * nkvh + kh;
        const T *v_src = v_proj + src_off;
        T *v_dst = v_cache + dst_head_idx * dh;
        for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
            v_dst[d] = v_src[d];
        }
        norm_src = k_proj + src_off;
        norm_w = k_norm_w;
        rope_dst = k_cache + dst_head_idx * dh;
    }

    float sum_sq = 0.0f;
    for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
        const float x = to_float(norm_src[d]);
        norm_smem[d] = x;
        sum_sq += x * x;
    }
    const float total_sq = wginfer::cuda::block_reduce_sum<256>(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dh) + eps);

    for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
        const float y = norm_smem[d] * inv_rms * to_float(norm_w[d]);
        // Match unfused rms_norm -> rope_partial rounding to T.
        norm_smem[d] = to_float(from_float<T>(y));
    }
    __syncthreads();

    for (size_t j = tid; j < half; j += static_cast<size_t>(blockDim.x)) {
        const float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(rotary_dim);
        const float phi = pos / powf(theta, exponent);
        const float sinv = sinf(phi);
        const float cosv = cosf(phi);
        const float a = norm_smem[j];
        const float b = norm_smem[j + half];
        rope_dst[j] = from_float<T>(a * cosv - b * sinv);
        rope_dst[j + half] = from_float<T>(b * cosv + a * sinv);
    }
    for (size_t j = rotary_dim + tid; j < dh; j += static_cast<size_t>(blockDim.x)) {
        rope_dst[j] = from_float<T>(norm_smem[j]);
    }
}

template <typename T>
__global__ void full_attn_prep_kernel(
    T *__restrict__ q_out,
    T *__restrict__ gate_out,
    T *__restrict__ k_cache,
    T *__restrict__ v_cache,
    const T *__restrict__ q_proj,
    const T *__restrict__ k_proj,
    const T *__restrict__ v_proj,
    const T *__restrict__ q_norm_w,
    const T *__restrict__ k_norm_w,
    size_t seqlen,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    size_t start_pos,
    float eps,
    float theta,
    size_t packed_qkv_stride) {
    const size_t total_heads = nh + nkvh;
    const size_t bid = static_cast<size_t>(blockIdx.x);
    if (bid >= seqlen * total_heads) {
        return;
    }
    full_attn_prep_head<T>(
        q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
        bid / total_heads, bid % total_heads, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, packed_qkv_stride);
}

template <typename T>
__global__ void full_attn_prep_decode_device_kernel(
    T *__restrict__ q_out,
    T *__restrict__ gate_out,
    T *__restrict__ k_cache,
    T *__restrict__ v_cache,
    const T *__restrict__ q_proj,
    const T *__restrict__ k_proj,
    const T *__restrict__ v_proj,
    const T *__restrict__ q_norm_w,
    const T *__restrict__ k_norm_w,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    const size_t *start_pos_ptr,
    float eps,
    float theta) {
    const size_t h = static_cast<size_t>(blockIdx.x);
    if (h >= nh + nkvh) {
        return;
    }
    full_attn_prep_head<T>(
        q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
        0, h, nh, nkvh, dh, rotary_dim, *start_pos_ptr, eps, theta, 0);
}

template <typename T>
void launch_full_attn_prep(
    std::byte *q_out,
    std::byte *gate_out,
    std::byte *k_cache,
    std::byte *v_cache,
    const std::byte *q_proj,
    const std::byte *k_proj,
    const std::byte *v_proj,
    const std::byte *q_norm_w,
    const std::byte *k_norm_w,
    size_t seqlen,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    size_t start_pos,
    float eps,
    float theta,
    size_t packed_qkv_stride,
    cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(seqlen * (nh + nkvh));
    const size_t smem_bytes = dh * sizeof(float);
    full_attn_prep_kernel<T><<<grid, kBlock, smem_bytes, stream>>>(
        reinterpret_cast<T *>(q_out),
        reinterpret_cast<T *>(gate_out),
        reinterpret_cast<T *>(k_cache),
        reinterpret_cast<T *>(v_cache),
        reinterpret_cast<const T *>(q_proj),
        reinterpret_cast<const T *>(k_proj),
        reinterpret_cast<const T *>(v_proj),
        reinterpret_cast<const T *>(q_norm_w),
        reinterpret_cast<const T *>(k_norm_w),
        seqlen,
        nh,
        nkvh,
        dh,
        rotary_dim,
        start_pos,
        eps,
        theta,
        packed_qkv_stride);
}

template <typename T>
void launch_full_attn_prep_decode_device(
    std::byte *q_out,
    std::byte *gate_out,
    std::byte *k_cache,
    std::byte *v_cache,
    const std::byte *q_proj,
    const std::byte *k_proj,
    const std::byte *v_proj,
    const std::byte *q_norm_w,
    const std::byte *k_norm_w,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    const size_t *start_pos_ptr,
    float eps,
    float theta,
    cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(nh + nkvh);
    const size_t smem_bytes = dh * sizeof(float);
    full_attn_prep_decode_device_kernel<T><<<grid, kBlock, smem_bytes, stream>>>(
        reinterpret_cast<T *>(q_out),
        reinterpret_cast<T *>(gate_out),
        reinterpret_cast<T *>(k_cache),
        reinterpret_cast<T *>(v_cache),
        reinterpret_cast<const T *>(q_proj),
        reinterpret_cast<const T *>(k_proj),
        reinterpret_cast<const T *>(v_proj),
        reinterpret_cast<const T *>(q_norm_w),
        reinterpret_cast<const T *>(k_norm_w),
        nh,
        nkvh,
        dh,
        rotary_dim,
        start_pos_ptr,
        eps,
        theta);
}

} // namespace

namespace wginfer::models::qwen3_5::nvidia {

void full_attn_prep(
    std::byte *q_out,
    std::byte *gate_out,
    std::byte *k_cache,
    std::byte *v_cache,
    const std::byte *q_proj,
    const std::byte *k_proj,
    const std::byte *v_proj,
    const std::byte *q_norm_w,
    const std::byte *k_norm_w,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    size_t start_pos,
    float eps,
    float theta,
    size_t packed_qkv_stride,
    wginferStream_t stream) {
    if (seqlen == 0 || (nh == 0 && nkvh == 0) || dh == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_full_attn_prep<float>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, packed_qkv_stride, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_full_attn_prep<half>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, packed_qkv_stride, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_full_attn_prep<__nv_bfloat16>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, packed_qkv_stride, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void full_attn_prep_decode_device(
    std::byte *q_out,
    std::byte *gate_out,
    std::byte *k_cache,
    std::byte *v_cache,
    const std::byte *q_proj,
    const std::byte *k_proj,
    const std::byte *v_proj,
    const std::byte *q_norm_w,
    const std::byte *k_norm_w,
    wginferDataType_t dtype,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    const size_t *start_pos_ptr,
    float eps,
    float theta,
    wginferStream_t stream) {
    if ((nh == 0 && nkvh == 0) || dh == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_full_attn_prep_decode_device<float>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            nh, nkvh, dh, rotary_dim, start_pos_ptr, eps, theta, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_full_attn_prep_decode_device<half>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            nh, nkvh, dh, rotary_dim, start_pos_ptr, eps, theta, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_full_attn_prep_decode_device<__nv_bfloat16>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            nh, nkvh, dh, rotary_dim, start_pos_ptr, eps, theta, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::models::qwen3_5::nvidia
