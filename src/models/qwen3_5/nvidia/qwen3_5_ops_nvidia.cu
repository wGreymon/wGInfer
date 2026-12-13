#include "qwen3_5_ops_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cmath>

namespace {

template <typename T>
__global__ void causal_conv1d_init_state_kernel(
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_in,
    size_t seqlen,
    size_t channels,
    size_t state_rows,
    size_t keep,
    size_t zero_rows) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = state_rows * channels;
    if (idx >= total) {
        return;
    }
    const size_t r = idx / channels;
    const size_t c = idx % channels;
    if (r < zero_rows) {
        conv_state[idx] = from_float<T>(0.0f);
    } else {
        const size_t src_seq = (seqlen - keep) + (r - zero_rows);
        conv_state[idx] = qkv_in[src_seq * channels + c];
    }
}

template <typename T>
__global__ void causal_conv1d_step_kernel(
    T *__restrict__ out,
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_cur,
    const T *__restrict__ weight,
    size_t channels,
    size_t kernel_size) {
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const T cur_raw = qkv_cur[c];
    const float cur = to_float(cur_raw);
    const T *w_row = weight + c * kernel_size;

    if (kernel_size == 4) {
        const T s0_raw = conv_state[c];
        const T s1_raw = conv_state[channels + c];
        const T s2_raw = conv_state[2 * channels + c];
        const float acc = to_float(s0_raw) * to_float(w_row[0]) +
                          to_float(s1_raw) * to_float(w_row[1]) +
                          to_float(s2_raw) * to_float(w_row[2]) +
                          cur * to_float(w_row[3]);
        out[c] = from_float<T>(acc / (1.0f + expf(-acc)));
        conv_state[c] = s1_raw;
        conv_state[channels + c] = s2_raw;
        conv_state[2 * channels + c] = cur_raw;
        return;
    }

    const size_t state_rows = kernel_size - 1;
    float acc = 0.0f;
    for (size_t k = 0; k < state_rows; ++k) {
        acc += to_float(conv_state[k * channels + c]) * to_float(w_row[k]);
    }
    acc += cur * to_float(w_row[state_rows]);
    out[c] = from_float<T>(acc / (1.0f + expf(-acc)));

    for (size_t k = 0; k + 1 < state_rows; ++k) {
        conv_state[k * channels + c] = conv_state[(k + 1) * channels + c];
    }
    if (state_rows > 0) {
        conv_state[(state_rows - 1) * channels + c] = cur_raw;
    }
}

template <const int BLOCK_SIZE = 256>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int warps = BLOCK_SIZE / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smem[warps];

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    float sum = (lane < warps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int offset = warps / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    __syncthreads();
    return __shfl_sync(0xffffffff, sum, 0);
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
    float theta) {
    const size_t total_heads = nh + nkvh;
    const size_t bid = static_cast<size_t>(blockIdx.x);
    if (bid >= seqlen * total_heads) {
        return;
    }

    extern __shared__ float norm_smem[];

    const size_t seq = bid / total_heads;
    const size_t h = bid % total_heads;
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t half = rotary_dim / 2;
    const float pos = static_cast<float>(start_pos + seq);

    const T *norm_src = nullptr;
    const T *norm_w = nullptr;
    T *rope_dst = nullptr;

    if (h < nh) {
        const size_t head_idx = seq * nh + h;
        const T *q_row = q_proj + head_idx * (2 * dh);
        T *gate_dst = gate_out + head_idx * dh;
        for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
            gate_dst[d] = q_row[dh + d];
        }
        norm_src = q_row;
        norm_w = q_norm_w;
        rope_dst = q_out + head_idx * dh;
    } else {
        const size_t kh = h - nh;
        const size_t src_head_idx = seq * nkvh + kh;
        const size_t dst_head_idx = (start_pos + seq) * nkvh + kh;
        const T *v_src = v_proj + src_head_idx * dh;
        T *v_dst = v_cache + dst_head_idx * dh;
        for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
            v_dst[d] = v_src[d];
        }
        norm_src = k_proj + src_head_idx * dh;
        norm_w = k_norm_w;
        rope_dst = k_cache + dst_head_idx * dh;
    }

    float sum_sq = 0.0f;
    for (size_t d = tid; d < dh; d += static_cast<size_t>(blockDim.x)) {
        const float x = to_float(norm_src[d]);
        norm_smem[d] = x;
        sum_sq += x * x;
    }
    const float total_sq = block_reduce_sum<256>(sum_sq);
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
void launch_init_state(
    std::byte *conv_state,
    const std::byte *qkv_in,
    size_t seqlen,
    size_t channels,
    size_t kernel_size,
    cudaStream_t stream) {
    const size_t state_rows = kernel_size - 1;
    const size_t keep = seqlen < state_rows ? seqlen : state_rows;
    const size_t zero_rows = state_rows - keep;
    const size_t total = state_rows * channels;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(CEIL(total, static_cast<size_t>(kBlock)));
    causal_conv1d_init_state_kernel<T><<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<T *>(conv_state),
        reinterpret_cast<const T *>(qkv_in),
        seqlen,
        channels,
        state_rows,
        keep,
        zero_rows);
}

template <typename T>
void launch_conv_step(
    std::byte *out,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *weight,
    size_t channels,
    size_t kernel_size,
    cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(CEIL(channels, static_cast<size_t>(kBlock)));
    causal_conv1d_step_kernel<T><<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<T *>(out),
        reinterpret_cast<T *>(conv_state),
        reinterpret_cast<const T *>(qkv_cur),
        reinterpret_cast<const T *>(weight),
        channels,
        kernel_size);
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
        theta);
}

} // namespace

namespace wginfer::models::qwen3_5::nvidia {

void causal_conv1d_init_state(
    std::byte *conv_state,
    const std::byte *qkv_in,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t channels,
    size_t kernel_size,
    wginferStream_t stream) {
    if (kernel_size <= 1 || channels == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_init_state<float>(conv_state, qkv_in, seqlen, channels, kernel_size, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_init_state<half>(conv_state, qkv_in, seqlen, channels, kernel_size, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_init_state<__nv_bfloat16>(conv_state, qkv_in, seqlen, channels, kernel_size, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_step(
    std::byte *out,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *weight,
    wginferDataType_t dtype,
    size_t channels,
    size_t kernel_size,
    wginferStream_t stream) {
    if (channels == 0 || kernel_size == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_conv_step<float>(out, conv_state, qkv_cur, weight, channels, kernel_size, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_conv_step<half>(out, conv_state, qkv_cur, weight, channels, kernel_size, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_conv_step<__nv_bfloat16>(out, conv_state, qkv_cur, weight, channels, kernel_size, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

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
    wginferStream_t stream) {
    if (seqlen == 0 || (nh == 0 && nkvh == 0) || dh == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_full_attn_prep<float>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_full_attn_prep<half>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_full_attn_prep<__nv_bfloat16>(
            q_out, gate_out, k_cache, v_cache, q_proj, k_proj, v_proj, q_norm_w, k_norm_w,
            seqlen, nh, nkvh, dh, rotary_dim, start_pos, eps, theta, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::models::qwen3_5::nvidia
