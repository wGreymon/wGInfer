#include "qwen3_5_ops_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__global__ void causal_conv1d_init_state_kernel(
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_in,
    size_t seqlen,
    size_t channels,
    size_t state_rows,
    size_t keep,
    size_t zero_rows,
    size_t row_stride) {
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
        conv_state[idx] = qkv_in[src_seq * row_stride + c];
    }
}

template <typename T>
__device__ __forceinline__ T conv_step_channel(
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_cur,
    const T *__restrict__ weight,
    size_t channels,
    size_t kernel_size,
    size_t c) {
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
        conv_state[c] = s1_raw;
        conv_state[channels + c] = s2_raw;
        conv_state[2 * channels + c] = cur_raw;
        return from_float<T>(acc / (1.0f + expf(-acc)));
    }

    const size_t state_rows = kernel_size - 1;
    float acc = 0.0f;
    for (size_t k = 0; k < state_rows; ++k) {
        acc += to_float(conv_state[k * channels + c]) * to_float(w_row[k]);
    }
    acc += cur * to_float(w_row[state_rows]);
    for (size_t k = 0; k + 1 < state_rows; ++k) {
        conv_state[k * channels + c] = conv_state[(k + 1) * channels + c];
    }
    if (state_rows > 0) {
        conv_state[(state_rows - 1) * channels + c] = cur_raw;
    }
    return from_float<T>(acc / (1.0f + expf(-acc)));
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
    out[c] = conv_step_channel<T>(conv_state, qkv_cur, weight, channels, kernel_size, c);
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
void launch_init_state(
    std::byte *conv_state,
    const std::byte *qkv_in,
    size_t seqlen,
    size_t channels,
    size_t kernel_size,
    size_t row_stride,
    cudaStream_t stream) {
    const size_t state_rows = kernel_size - 1;
    const size_t keep = seqlen < state_rows ? seqlen : state_rows;
    const size_t zero_rows = state_rows - keep;
    const size_t total = state_rows * channels;
    const size_t in_stride = (row_stride > 0) ? row_stride : channels;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(CEIL(total, static_cast<size_t>(kBlock)));
    causal_conv1d_init_state_kernel<T><<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<T *>(conv_state),
        reinterpret_cast<const T *>(qkv_in),
        seqlen,
        channels,
        state_rows,
        keep,
        zero_rows,
        in_stride);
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

template <typename T>
__global__ void split_linear_qkvzab_kernel(
    T *__restrict__ qkv_out,
    T *__restrict__ z_out,
    T *__restrict__ a_out,
    T *__restrict__ b_out,
    const T *__restrict__ packed,
    size_t seqlen,
    size_t qkv_dim,
    size_t z_dim,
    size_t a_dim,
    size_t b_dim) {
    const size_t total_cols = qkv_dim + z_dim + a_dim + b_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + static_cast<size_t>(threadIdx.x);
    if (idx >= seqlen * total_cols) {
        return;
    }
    const size_t row = idx / total_cols;
    const size_t col = idx % total_cols;
    const T val = packed[idx];
    if (col < qkv_dim) {
        qkv_out[row * qkv_dim + col] = val;
    } else if (col < qkv_dim + z_dim) {
        z_out[row * z_dim + (col - qkv_dim)] = val;
    } else if (col < qkv_dim + z_dim + a_dim) {
        a_out[row * a_dim + (col - qkv_dim - z_dim)] = val;
    } else {
        b_out[row * b_dim + (col - qkv_dim - z_dim - a_dim)] = val;
    }
}

template <typename T>
void launch_split_linear_qkvzab(
    std::byte *qkv_out,
    std::byte *z_out,
    std::byte *a_out,
    std::byte *b_out,
    const std::byte *packed,
    size_t seqlen,
    size_t qkv_dim,
    size_t z_dim,
    size_t a_dim,
    size_t b_dim,
    cudaStream_t stream) {
    const size_t total = seqlen * (qkv_dim + z_dim + a_dim + b_dim);
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(CEIL(total, static_cast<size_t>(kBlock)));
    split_linear_qkvzab_kernel<T><<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<T *>(qkv_out),
        reinterpret_cast<T *>(z_out),
        reinterpret_cast<T *>(a_out),
        reinterpret_cast<T *>(b_out),
        reinterpret_cast<const T *>(packed),
        seqlen,
        qkv_dim,
        z_dim,
        a_dim,
        b_dim);
}

__device__ __forceinline__ float softplus_stable(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return expf(x);
    }
    return log1pf(expf(x));
}

__device__ __forceinline__ float read_param(const std::byte *data, wginferDataType_t dtype, size_t idx) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        return reinterpret_cast<const float *>(data)[idx];
    case WGINFER_DTYPE_F16:
        return __half2float(reinterpret_cast<const half *>(data)[idx]);
    case WGINFER_DTYPE_BF16:
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(data)[idx]);
    default:
        return 0.0f;
    }
}

template <typename T>
__global__ void linear_attn_decode_prep_kernel(
    T *__restrict__ out_q,
    T *__restrict__ out_k,
    T *__restrict__ out_v,
    float *__restrict__ out_g,
    float *__restrict__ out_beta,
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_cur,
    const T *__restrict__ a_cur,
    const T *__restrict__ b_cur,
    const T *__restrict__ conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float eps,
    float q_scale) {
    const size_t bid = static_cast<size_t>(blockIdx.x);
    const size_t key_total_dim = key_heads * key_dim;
    const size_t qkv_dim = 2 * key_total_dim + value_heads * value_dim;

    if (bid < key_heads) {
        extern __shared__ float qk_smem[];
        const size_t repeat_factor = value_heads / key_heads;
        const size_t q_base = bid * key_dim;
        const size_t k_base = key_total_dim + bid * key_dim;
        float q_sum_sq = 0.0f;
        float k_sum_sq = 0.0f;
        for (size_t d = static_cast<size_t>(threadIdx.x); d < key_dim; d += static_cast<size_t>(blockDim.x)) {
            const float qv = to_float(conv_step_channel<T>(conv_state, qkv_cur, conv_w, qkv_dim, kernel_size, q_base + d));
            const float kv = to_float(conv_step_channel<T>(conv_state, qkv_cur, conv_w, qkv_dim, kernel_size, k_base + d));
            qk_smem[d] = qv;
            qk_smem[key_dim + d] = kv;
            q_sum_sq += qv * qv;
            k_sum_sq += kv * kv;
        }
        q_sum_sq = block_reduce_sum<256>(q_sum_sq);
        k_sum_sq = block_reduce_sum<256>(k_sum_sq);
        const float q_inv_norm = q_scale * rsqrtf(q_sum_sq + eps);
        const float k_inv_norm = rsqrtf(k_sum_sq + eps);
        for (size_t d = static_cast<size_t>(threadIdx.x); d < key_dim; d += static_cast<size_t>(blockDim.x)) {
            const T q_val = from_float<T>(qk_smem[d] * q_inv_norm);
            const T k_val = from_float<T>(qk_smem[key_dim + d] * k_inv_norm);
            for (size_t rep = 0; rep < repeat_factor; ++rep) {
                const size_t vh = bid * repeat_factor + rep;
                const size_t dst = vh * key_dim + d;
                out_q[dst] = q_val;
                out_k[dst] = k_val;
            }
        }
        return;
    }

    if (bid < key_heads + value_heads) {
        const size_t vh = bid - key_heads;
        const size_t v_base = 2 * key_total_dim + vh * value_dim;
        const size_t dst_base = vh * value_dim;
        for (size_t d = static_cast<size_t>(threadIdx.x); d < value_dim; d += static_cast<size_t>(blockDim.x)) {
            out_v[dst_base + d] = conv_step_channel<T>(
                conv_state, qkv_cur, conv_w, qkv_dim, kernel_size, v_base + d);
        }
        return;
    }

    if (bid == key_heads + value_heads) {
        for (size_t h = static_cast<size_t>(threadIdx.x); h < value_heads; h += static_cast<size_t>(blockDim.x)) {
            const float a_val = to_float(a_cur[h]);
            const float b_val = to_float(b_cur[h]);
            const float a_log_val = read_param(a_log, a_log_dtype, h);
            const float dt_val = read_param(dt_bias, dt_bias_dtype, h);
            out_g[h] = -expf(a_log_val) * softplus_stable(a_val + dt_val);
            out_beta[h] = 1.0f / (1.0f + expf(-b_val));
        }
    }
}

template <typename T>
void launch_linear_attn_decode_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float eps,
    float q_scale,
    cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(key_heads + value_heads + 1);
    const size_t smem_bytes = 2 * key_dim * sizeof(float);
    linear_attn_decode_prep_kernel<T><<<grid, kBlock, smem_bytes, stream>>>(
        reinterpret_cast<T *>(out_q),
        reinterpret_cast<T *>(out_k),
        reinterpret_cast<T *>(out_v),
        reinterpret_cast<float *>(out_g),
        reinterpret_cast<float *>(out_beta),
        reinterpret_cast<T *>(conv_state),
        reinterpret_cast<const T *>(qkv_cur),
        reinterpret_cast<const T *>(a_cur),
        reinterpret_cast<const T *>(b_cur),
        reinterpret_cast<const T *>(conv_w),
        a_log,
        dt_bias,
        a_log_dtype,
        dt_bias_dtype,
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        kernel_size,
        eps,
        q_scale);
}

template <typename T>
__device__ __forceinline__ float conv_step_k4_fast(
    T *__restrict__ conv_state,
    const T *__restrict__ qkv_cur,
    const T *__restrict__ conv_w,
    size_t qkv_dim,
    size_t c) {
    const uint2 w_pack = *reinterpret_cast<const uint2 *>(conv_w + c * 4);
    const T *w = reinterpret_cast<const T *>(&w_pack);
    const T s0_raw = conv_state[c];
    const T s1_raw = conv_state[qkv_dim + c];
    const T s2_raw = conv_state[2 * qkv_dim + c];
    const T cur_raw = qkv_cur[c];
    conv_state[c] = s1_raw;
    conv_state[qkv_dim + c] = s2_raw;
    conv_state[2 * qkv_dim + c] = cur_raw;
    const float acc = to_float(s0_raw) * to_float(w[0]) +
                      to_float(s1_raw) * to_float(w[1]) +
                      to_float(s2_raw) * to_float(w[2]) +
                      to_float(cur_raw) * to_float(w[3]);
    return to_float(from_float<T>(acc / (1.0f + expf(-acc))));
}

// Fused decode pipeline per value head for kdim == 128, vdim == 128, kernel_size == 4:
// conv1d + SiLU + Q/K L2 norm + g/beta prep + float4 recurrent state update + gated RMSNorm.
template <typename T>
__global__ void linear_attn_decode_fused_k128_v128_kernel(
    T *__restrict__ out_gated,
    T *__restrict__ conv_state,
    float *__restrict__ recurrent_state,
    const T *__restrict__ qkv_cur,
    const T *__restrict__ z_cur,
    const T *__restrict__ a_cur,
    const T *__restrict__ b_cur,
    const T *__restrict__ conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    const T *__restrict__ norm_w,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t value_heads,
    float qk_eps,
    float q_scale,
    float norm_eps) {
    constexpr int kDim = 128;
    constexpr int kWarps = 16;
    const size_t h = static_cast<size_t>(blockIdx.x);
    if (h >= value_heads) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t key_total_dim = value_heads * kDim;
    const size_t qkv_dim = 3 * key_total_dim;

    __shared__ float q_smem[kDim];
    __shared__ float k_smem[kDim];
    __shared__ float v_smem[kDim];
    __shared__ float qk_warp_sq[8];
    __shared__ float scalar_smem[2];
    __shared__ float red_buf[4][kWarps][32];
    __shared__ float delta_smem[4][32];

    if (tid < 128) {
        const float qv = conv_step_k4_fast<T>(conv_state, qkv_cur, conv_w, qkv_dim, h * kDim + static_cast<size_t>(tid));
        q_smem[tid] = qv;
        float sq = qv * qv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, off);
        }
        if (lane == 0) {
            qk_warp_sq[warp] = sq;
        }
    } else if (tid < 256) {
        const int d = tid - 128;
        const float kv = conv_step_k4_fast<T>(
            conv_state, qkv_cur, conv_w, qkv_dim, key_total_dim + h * kDim + static_cast<size_t>(d));
        k_smem[d] = kv;
        float sq = kv * kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, off);
        }
        if (lane == 0) {
            qk_warp_sq[warp] = sq;
        }
    } else if (tid < 384) {
        const int d = tid - 256;
        v_smem[d] = conv_step_k4_fast<T>(
            conv_state, qkv_cur, conv_w, qkv_dim, 2 * key_total_dim + h * kDim + static_cast<size_t>(d));
    } else if (tid == 384) {
        const float a_val = to_float(a_cur[h]);
        const float b_val = to_float(b_cur[h]);
        const float a_log_val = read_param(a_log, a_log_dtype, h);
        const float dt_val = read_param(dt_bias, dt_bias_dtype, h);
        const float g_val = -expf(a_log_val) * softplus_stable(a_val + dt_val);
        scalar_smem[0] = expf(g_val);
        scalar_smem[1] = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    if (tid < 128) {
        const float q_sum_sq = qk_warp_sq[0] + qk_warp_sq[1] + qk_warp_sq[2] + qk_warp_sq[3];
        const float q_inv_norm = q_scale * rsqrtf(q_sum_sq + qk_eps);
        q_smem[tid] = to_float(from_float<T>(q_smem[tid] * q_inv_norm));
    } else if (tid < 256) {
        const int d = tid - 128;
        const float k_sum_sq = qk_warp_sq[4] + qk_warp_sq[5] + qk_warp_sq[6] + qk_warp_sq[7];
        const float k_inv_norm = rsqrtf(k_sum_sq + qk_eps);
        k_smem[d] = to_float(from_float<T>(k_smem[d] * k_inv_norm));
    }
    __syncthreads();

    const float g_scale = scalar_smem[0];
    const float beta_scale = scalar_smem[1];
    float4 *state_f4 = reinterpret_cast<float4 *>(recurrent_state + h * kDim * kDim);

    float4 s[8];
    float kv0 = 0.0f;
    float kv1 = 0.0f;
    float kv2 = 0.0f;
    float kv3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int ki = warp * 8 + r;
        const float k_val = k_smem[ki];
        float4 st = state_f4[ki * 32 + lane];
        st.x *= g_scale;
        st.y *= g_scale;
        st.z *= g_scale;
        st.w *= g_scale;
        s[r] = st;
        kv0 = fmaf(st.x, k_val, kv0);
        kv1 = fmaf(st.y, k_val, kv1);
        kv2 = fmaf(st.z, k_val, kv2);
        kv3 = fmaf(st.w, k_val, kv3);
    }
    red_buf[0][warp][lane] = kv0;
    red_buf[1][warp][lane] = kv1;
    red_buf[2][warp][lane] = kv2;
    red_buf[3][warp][lane] = kv3;
    __syncthreads();

    if (warp < 4) {
        float total_kv = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total_kv += red_buf[warp][w][lane];
        }
        const float v_val = v_smem[lane * 4 + warp];
        delta_smem[warp][lane] = (v_val - total_kv) * beta_scale;
    }
    __syncthreads();

    const float d0 = delta_smem[0][lane];
    const float d1 = delta_smem[1][lane];
    const float d2 = delta_smem[2][lane];
    const float d3 = delta_smem[3][lane];
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int ki = warp * 8 + r;
        const float k_val = k_smem[ki];
        const float q_val = q_smem[ki];
        float4 st = s[r];
        st.x = fmaf(k_val, d0, st.x);
        st.y = fmaf(k_val, d1, st.y);
        st.z = fmaf(k_val, d2, st.z);
        st.w = fmaf(k_val, d3, st.w);
        state_f4[ki * 32 + lane] = st;
        o0 = fmaf(st.x, q_val, o0);
        o1 = fmaf(st.y, q_val, o1);
        o2 = fmaf(st.z, q_val, o2);
        o3 = fmaf(st.w, q_val, o3);
    }
    red_buf[0][warp][lane] = o0;
    red_buf[1][warp][lane] = o1;
    red_buf[2][warp][lane] = o2;
    red_buf[3][warp][lane] = o3;
    __syncthreads();

    if (warp == 0) {
        float vals[4];
        float sum_sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float total_o = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total_o += red_buf[c][w][lane];
            }
            const float x = to_float(from_float<T>(total_o));
            vals[c] = x;
            sum_sq += x * x;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        }
        const float scale_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + norm_eps);
        const uint2 g_vec = reinterpret_cast<const uint2 *>(z_cur + h * kDim)[lane];
        const uint2 w_vec = reinterpret_cast<const uint2 *>(norm_w)[lane];
        const T *g_elems = reinterpret_cast<const T *>(&g_vec);
        const T *w_elems = reinterpret_cast<const T *>(&w_vec);
        uint2 out_vec;
        T *out_elems = reinterpret_cast<T *>(&out_vec);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gf = to_float(g_elems[c]);
            const float wf = to_float(w_elems[c]);
            const float silu = gf / (1.0f + expf(-gf));
            out_elems[c] = from_float<T>(vals[c] * scale_rms * wf * silu);
        }
        reinterpret_cast<uint2 *>(out_gated + h * kDim)[lane] = out_vec;
    }
}

template <typename T>
void launch_linear_attn_decode_fused_k128(
    std::byte *out_gated,
    std::byte *conv_state,
    std::byte *recurrent_state,
    const std::byte *qkv_cur,
    const std::byte *z_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    const std::byte *norm_w,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t value_heads,
    float qk_eps,
    float q_scale,
    float norm_eps,
    cudaStream_t stream) {
    linear_attn_decode_fused_k128_v128_kernel<T><<<dim3(static_cast<unsigned int>(value_heads)), 512, 0, stream>>>(
        reinterpret_cast<T *>(out_gated),
        reinterpret_cast<T *>(conv_state),
        reinterpret_cast<float *>(recurrent_state),
        reinterpret_cast<const T *>(qkv_cur),
        reinterpret_cast<const T *>(z_cur),
        reinterpret_cast<const T *>(a_cur),
        reinterpret_cast<const T *>(b_cur),
        reinterpret_cast<const T *>(conv_w),
        a_log,
        dt_bias,
        reinterpret_cast<const T *>(norm_w),
        a_log_dtype,
        dt_bias_dtype,
        value_heads,
        qk_eps,
        q_scale,
        norm_eps);
}

template <typename T>
__global__ void linear_attn_prefill_qk_k4_d128_kernel(
    T *__restrict__ out_q,
    T *__restrict__ out_k,
    const T *__restrict__ qkv_in,
    const T *__restrict__ conv_w,
    size_t seqlen,
    size_t key_heads,
    size_t value_heads,
    size_t row_stride,
    float eps,
    float q_scale) {
    constexpr size_t kKeyDim = 128;
    constexpr size_t kTileTokens = 16;
    const size_t t_base = static_cast<size_t>(blockIdx.x) * kTileTokens;
    const size_t kh = static_cast<size_t>(blockIdx.y);
    if (t_base >= seqlen || kh >= key_heads) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t d = static_cast<size_t>(tid);
    const size_t key_total_dim = key_heads * kKeyDim;
    const size_t repeat_factor = value_heads / key_heads;
    const size_t q_col = kh * kKeyDim + d;
    const size_t k_col = key_total_dim + q_col;

    const float wq0 = to_float(conv_w[q_col * 4 + 0]);
    const float wq1 = to_float(conv_w[q_col * 4 + 1]);
    const float wq2 = to_float(conv_w[q_col * 4 + 2]);
    const float wq3 = to_float(conv_w[q_col * 4 + 3]);

    const float wk0 = to_float(conv_w[k_col * 4 + 0]);
    const float wk1 = to_float(conv_w[k_col * 4 + 1]);
    const float wk2 = to_float(conv_w[k_col * 4 + 2]);
    const float wk3 = to_float(conv_w[k_col * 4 + 3]);

    auto load_elem = [&](ptrdiff_t t_idx, size_t col) -> float {
        return (t_idx >= 0 && static_cast<size_t>(t_idx) < seqlen)
            ? to_float(qkv_in[static_cast<size_t>(t_idx) * row_stride + col])
            : 0.0f;
    };

    const ptrdiff_t t_start = static_cast<ptrdiff_t>(t_base);
    float q0 = load_elem(t_start - 3, q_col);
    float q1 = load_elem(t_start - 2, q_col);
    float q2 = load_elem(t_start - 1, q_col);

    float k0 = load_elem(t_start - 3, k_col);
    float k1 = load_elem(t_start - 2, k_col);
    float k2 = load_elem(t_start - 1, k_col);

    __shared__ float s_q_red[4][4];
    __shared__ float s_k_red[4][4];

    for (size_t g = 0; g < 4; ++g) {
        float qv_reg[4];
        float kv_reg[4];

#pragma unroll
        for (size_t m = 0; m < 4; ++m) {
            const size_t t = t_base + g * 4 + m;
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            float qv = 0.0f;
            float kv = 0.0f;
            if (t < seqlen) {
                const float q3 = to_float(qkv_in[t * row_stride + q_col]);
                const float k3 = to_float(qkv_in[t * row_stride + k_col]);
                const float q_acc = q0 * wq0 + q1 * wq1 + q2 * wq2 + q3 * wq3;
                const float k_acc = k0 * wk0 + k1 * wk1 + k2 * wk2 + k3 * wk3;
                q0 = q1;
                q1 = q2;
                q2 = q3;
                k0 = k1;
                k1 = k2;
                k2 = k3;
                qv = to_float(from_float<T>(q_acc / (1.0f + expf(-q_acc))));
                kv = to_float(from_float<T>(k_acc / (1.0f + expf(-k_acc))));
                q_sq = qv * qv;
                k_sq = kv * kv;
            }
            qv_reg[m] = qv;
            kv_reg[m] = kv;

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
                k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
            }
            if (lane == 0) {
                s_q_red[m][warp] = q_sq;
                s_k_red[m][warp] = k_sq;
            }
        }
        __syncthreads();

#pragma unroll
        for (size_t m = 0; m < 4; ++m) {
            const size_t t = t_base + g * 4 + m;
            if (t < seqlen) {
                const float q_sum_sq = s_q_red[m][0] + s_q_red[m][1] + s_q_red[m][2] + s_q_red[m][3];
                const float k_sum_sq = s_k_red[m][0] + s_k_red[m][1] + s_k_red[m][2] + s_k_red[m][3];
                const float q_inv_norm = q_scale * rsqrtf(q_sum_sq + eps);
                const float k_inv_norm = rsqrtf(k_sum_sq + eps);
                const T q_val = from_float<T>(qv_reg[m] * q_inv_norm);
                const T k_val = from_float<T>(kv_reg[m] * k_inv_norm);
                for (size_t rep = 0; rep < repeat_factor; ++rep) {
                    const size_t vh = kh * repeat_factor + rep;
                    const size_t dst = (t * value_heads + vh) * kKeyDim + d;
                    out_q[dst] = q_val;
                    out_k[dst] = k_val;
                }
            }
        }
        __syncthreads();
    }
}

template <typename T>
__global__ void linear_attn_prefill_qk_general_kernel(
    T *__restrict__ out_q,
    T *__restrict__ out_k,
    const T *__restrict__ qkv_in,
    const T *__restrict__ conv_w,
    size_t seqlen,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t kernel_size,
    size_t row_stride,
    float eps,
    float q_scale) {
    const size_t t = static_cast<size_t>(blockIdx.x);
    const size_t kh = static_cast<size_t>(blockIdx.y);
    if (t >= seqlen || kh >= key_heads) {
        return;
    }

    extern __shared__ float qk_smem[];
    const size_t key_total_dim = key_heads * key_dim;
    const size_t repeat_factor = value_heads / key_heads;
    const size_t q_base = kh * key_dim;
    const size_t k_base = key_total_dim + q_base;
    const size_t state_rows = kernel_size - 1;

    float q_sum_sq = 0.0f;
    float k_sum_sq = 0.0f;
    for (size_t d = static_cast<size_t>(threadIdx.x); d < key_dim; d += static_cast<size_t>(blockDim.x)) {
        const size_t qc = q_base + d;
        const size_t kc = k_base + d;
        const T *wq = conv_w + qc * kernel_size;
        const T *wk = conv_w + kc * kernel_size;
        float q_acc = 0.0f;
        float k_acc = 0.0f;
        for (size_t k = 0; k < kernel_size; ++k) {
            const ptrdiff_t src_t = static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(state_rows - k);
            if (src_t >= 0) {
                const size_t row_off = static_cast<size_t>(src_t) * row_stride;
                q_acc += to_float(qkv_in[row_off + qc]) * to_float(wq[k]);
                k_acc += to_float(qkv_in[row_off + kc]) * to_float(wk[k]);
            }
        }
        const float qv = to_float(from_float<T>(q_acc / (1.0f + expf(-q_acc))));
        const float kv = to_float(from_float<T>(k_acc / (1.0f + expf(-k_acc))));
        qk_smem[d] = qv;
        qk_smem[key_dim + d] = kv;
        q_sum_sq += qv * qv;
        k_sum_sq += kv * kv;
    }

    q_sum_sq = block_reduce_sum<256>(q_sum_sq);
    k_sum_sq = block_reduce_sum<256>(k_sum_sq);
    const float q_inv_norm = q_scale * rsqrtf(q_sum_sq + eps);
    const float k_inv_norm = rsqrtf(k_sum_sq + eps);

    for (size_t d = static_cast<size_t>(threadIdx.x); d < key_dim; d += static_cast<size_t>(blockDim.x)) {
        const T q_val = from_float<T>(qk_smem[d] * q_inv_norm);
        const T k_val = from_float<T>(qk_smem[key_dim + d] * k_inv_norm);
        for (size_t rep = 0; rep < repeat_factor; ++rep) {
            const size_t vh = kh * repeat_factor + rep;
            const size_t dst = (t * value_heads + vh) * key_dim + d;
            out_q[dst] = q_val;
            out_k[dst] = k_val;
        }
    }
}

template <typename T>
__global__ void linear_attn_prefill_v_kernel(
    T *__restrict__ out_v,
    const T *__restrict__ qkv_in,
    const T *__restrict__ conv_w,
    size_t seqlen,
    size_t key_total_dim,
    size_t value_total_dim,
    size_t kernel_size,
    size_t row_stride) {
    constexpr size_t kTileTokens = 16;
    const size_t t_base = static_cast<size_t>(blockIdx.x) * kTileTokens;
    const size_t vc = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (t_base >= seqlen || vc >= value_total_dim) {
        return;
    }

    const size_t v_in_col = 2 * key_total_dim + vc;
    const T *wv = conv_w + v_in_col * kernel_size;

    if (kernel_size == 4) {
        const float w0 = to_float(wv[0]);
        const float w1 = to_float(wv[1]);
        const float w2 = to_float(wv[2]);
        const float w3 = to_float(wv[3]);

        auto load_v = [&](ptrdiff_t t_idx) -> float {
            return (t_idx >= 0 && static_cast<size_t>(t_idx) < seqlen)
                ? to_float(qkv_in[static_cast<size_t>(t_idx) * row_stride + v_in_col])
                : 0.0f;
        };

        const ptrdiff_t t_start = static_cast<ptrdiff_t>(t_base);
        float v0 = load_v(t_start - 3);
        float v1 = load_v(t_start - 2);
        float v2 = load_v(t_start - 1);

        const size_t t_end = min(t_base + kTileTokens, seqlen);
        for (size_t t = t_base; t < t_end; ++t) {
            const float v3 = to_float(qkv_in[t * row_stride + v_in_col]);
            const float acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
            v0 = v1;
            v1 = v2;
            v2 = v3;
            out_v[t * value_total_dim + vc] = from_float<T>(acc / (1.0f + expf(-acc)));
        }
        return;
    }

    const size_t state_rows = kernel_size - 1;
    const size_t t_end = min(t_base + kTileTokens, seqlen);
    for (size_t t = t_base; t < t_end; ++t) {
        float acc = 0.0f;
        for (size_t k = 0; k < kernel_size; ++k) {
            const ptrdiff_t src_t = static_cast<ptrdiff_t>(t) - static_cast<ptrdiff_t>(state_rows - k);
            if (src_t >= 0) {
                acc += to_float(qkv_in[static_cast<size_t>(src_t) * row_stride + v_in_col]) * to_float(wv[k]);
            }
        }
        out_v[t * value_total_dim + vc] = from_float<T>(acc / (1.0f + expf(-acc)));
    }
}

template <typename T>
__global__ void linear_attn_prefill_gates_kernel(
    float *__restrict__ out_g,
    float *__restrict__ out_beta,
    const T *__restrict__ a_in,
    const T *__restrict__ b_in,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t seqlen,
    size_t value_heads,
    size_t a_stride,
    size_t b_stride) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = seqlen * value_heads;
    if (idx >= total) {
        return;
    }
    const size_t t = idx / value_heads;
    const size_t vh = idx % value_heads;
    const float a_val = to_float(a_in[t * a_stride + vh]);
    const float b_val = to_float(b_in[t * b_stride + vh]);
    const float a_log_val = read_param(a_log, a_log_dtype, vh);
    const float dt_val = read_param(dt_bias, dt_bias_dtype, vh);
    out_g[idx] = -expf(a_log_val) * softplus_stable(a_val + dt_val);
    out_beta[idx] = 1.0f / (1.0f + expf(-b_val));
}

template <typename T>
void launch_linear_attn_prefill_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_in,
    const std::byte *a_in,
    const std::byte *b_in,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t seqlen,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    size_t row_stride,
    float eps,
    float q_scale,
    cudaStream_t stream) {
    const size_t key_total_dim = key_heads * key_dim;
    const size_t value_total_dim = value_heads * value_dim;
    const size_t qkv_dim = 2 * key_total_dim + value_total_dim;
    const size_t qkv_stride = (row_stride > 0) ? row_stride : qkv_dim;
    const size_t a_stride = (row_stride > 0) ? row_stride : value_heads;
    const size_t b_stride = (row_stride > 0) ? row_stride : value_heads;

    if (kernel_size == 4 && key_dim == 128) {
        const dim3 qk_grid(
            static_cast<unsigned int>(CEIL(seqlen, static_cast<size_t>(16))),
            static_cast<unsigned int>(key_heads));
        linear_attn_prefill_qk_k4_d128_kernel<T><<<qk_grid, 128, 0, stream>>>(
            reinterpret_cast<T *>(out_q),
            reinterpret_cast<T *>(out_k),
            reinterpret_cast<const T *>(qkv_in),
            reinterpret_cast<const T *>(conv_w),
            seqlen,
            key_heads,
            value_heads,
            qkv_stride,
            eps,
            q_scale);
    } else {
        const dim3 qk_grid(
            static_cast<unsigned int>(seqlen),
            static_cast<unsigned int>(key_heads));
        const size_t qk_smem_bytes = 2 * key_dim * sizeof(float);
        linear_attn_prefill_qk_general_kernel<T><<<qk_grid, 256, qk_smem_bytes, stream>>>(
            reinterpret_cast<T *>(out_q),
            reinterpret_cast<T *>(out_k),
            reinterpret_cast<const T *>(qkv_in),
            reinterpret_cast<const T *>(conv_w),
            seqlen,
            key_heads,
            value_heads,
            key_dim,
            kernel_size,
            qkv_stride,
            eps,
            q_scale);
    }

    const dim3 v_grid(
        static_cast<unsigned int>(CEIL(seqlen, static_cast<size_t>(16))),
        static_cast<unsigned int>(CEIL(value_total_dim, static_cast<size_t>(128))));
    linear_attn_prefill_v_kernel<T><<<v_grid, 128, 0, stream>>>(
        reinterpret_cast<T *>(out_v),
        reinterpret_cast<const T *>(qkv_in),
        reinterpret_cast<const T *>(conv_w),
        seqlen,
        key_total_dim,
        value_total_dim,
        kernel_size,
        qkv_stride);

    if (conv_state != nullptr && kernel_size > 1) {
        launch_init_state<T>(
            conv_state,
            qkv_in,
            seqlen,
            qkv_dim,
            kernel_size,
            qkv_stride,
            stream);
    }

    const size_t gates_total = seqlen * value_heads;
    const int gates_grid = static_cast<int>(CEIL(gates_total, static_cast<size_t>(256)));
    linear_attn_prefill_gates_kernel<T><<<gates_grid, 256, 0, stream>>>(
        reinterpret_cast<float *>(out_g),
        reinterpret_cast<float *>(out_beta),
        reinterpret_cast<const T *>(a_in),
        reinterpret_cast<const T *>(b_in),
        a_log,
        dt_bias,
        a_log_dtype,
        dt_bias_dtype,
        seqlen,
        value_heads,
        a_stride,
        b_stride);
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
    size_t row_stride,
    wginferStream_t stream) {
    if (kernel_size <= 1 || channels == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_init_state<float>(conv_state, qkv_in, seqlen, channels, kernel_size, row_stride, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_init_state<half>(conv_state, qkv_in, seqlen, channels, kernel_size, row_stride, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_init_state<__nv_bfloat16>(conv_state, qkv_in, seqlen, channels, kernel_size, row_stride, cuda_stream);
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

void split_linear_qkvzab(
    std::byte *qkv_out,
    std::byte *z_out,
    std::byte *a_out,
    std::byte *b_out,
    const std::byte *packed,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t qkv_dim,
    size_t z_dim,
    size_t a_dim,
    size_t b_dim,
    wginferStream_t stream) {
    if (seqlen == 0 || (qkv_dim + z_dim + a_dim + b_dim) == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_split_linear_qkvzab<float>(
            qkv_out, z_out, a_out, b_out, packed, seqlen, qkv_dim, z_dim, a_dim, b_dim, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_split_linear_qkvzab<half>(
            qkv_out, z_out, a_out, b_out, packed, seqlen, qkv_dim, z_dim, a_dim, b_dim, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_split_linear_qkvzab<__nv_bfloat16>(
            qkv_out, z_out, a_out, b_out, packed, seqlen, qkv_dim, z_dim, a_dim, b_dim, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void linear_attn_decode_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float eps,
    float q_scale,
    wginferStream_t stream) {
    if (key_heads == 0 || value_heads == 0 || kernel_size == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_linear_attn_decode_prep<float>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_cur, a_cur, b_cur,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            key_heads, value_heads, key_dim, value_dim, kernel_size, eps, q_scale, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_linear_attn_decode_prep<half>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_cur, a_cur, b_cur,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            key_heads, value_heads, key_dim, value_dim, kernel_size, eps, q_scale, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_linear_attn_decode_prep<__nv_bfloat16>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_cur, a_cur, b_cur,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            key_heads, value_heads, key_dim, value_dim, kernel_size, eps, q_scale, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void linear_attn_prefill_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_in,
    const std::byte *a_in,
    const std::byte *b_in,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t seqlen,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    size_t row_stride,
    float eps,
    float q_scale,
    wginferStream_t stream) {
    if (seqlen == 0 || key_heads == 0 || value_heads == 0 || kernel_size == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch_linear_attn_prefill_prep<float>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_in, a_in, b_in,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            seqlen, key_heads, value_heads, key_dim, value_dim, kernel_size,
            row_stride, eps, q_scale, cuda_stream);
        break;
    case WGINFER_DTYPE_F16:
        launch_linear_attn_prefill_prep<half>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_in, a_in, b_in,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            seqlen, key_heads, value_heads, key_dim, value_dim, kernel_size,
            row_stride, eps, q_scale, cuda_stream);
        break;
    case WGINFER_DTYPE_BF16:
        launch_linear_attn_prefill_prep<__nv_bfloat16>(
            out_q, out_k, out_v, out_g, out_beta, conv_state, qkv_in, a_in, b_in,
            conv_w, a_log, dt_bias, a_log_dtype, dt_bias_dtype,
            seqlen, key_heads, value_heads, key_dim, value_dim, kernel_size,
            row_stride, eps, q_scale, cuda_stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool try_linear_attn_decode_fused(
    std::byte *out_gated,
    std::byte *conv_state,
    std::byte *recurrent_state,
    const std::byte *qkv_cur,
    const std::byte *z_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    const std::byte *norm_w,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float qk_eps,
    float q_scale,
    float norm_eps,
    wginferStream_t stream) {
    if (dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) {
        return false;
    }
    if (key_heads == 0 || key_heads != value_heads || key_dim != 128 || value_dim != 128 || kernel_size != 4) {
        return false;
    }
    if (!out_gated || !conv_state || !recurrent_state || !qkv_cur || !z_cur || !a_cur || !b_cur ||
        !conv_w || !a_log || !dt_bias || !norm_w) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(recurrent_state) & 0xF) != 0) {
        return false;
    }
    const uintptr_t u2_bits =
        reinterpret_cast<uintptr_t>(out_gated) |
        reinterpret_cast<uintptr_t>(z_cur) |
        reinterpret_cast<uintptr_t>(norm_w) |
        reinterpret_cast<uintptr_t>(conv_w);
    if ((u2_bits & 0x7) != 0) {
        return false;
    }

    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == WGINFER_DTYPE_F16) {
        launch_linear_attn_decode_fused_k128<half>(
            out_gated, conv_state, recurrent_state, qkv_cur, z_cur, a_cur, b_cur,
            conv_w, a_log, dt_bias, norm_w, a_log_dtype, dt_bias_dtype,
            value_heads, qk_eps, q_scale, norm_eps, cuda_stream);
    } else {
        launch_linear_attn_decode_fused_k128<__nv_bfloat16>(
            out_gated, conv_state, recurrent_state, qkv_cur, z_cur, a_cur, b_cur,
            conv_w, a_log, dt_bias, norm_w, a_log_dtype, dt_bias_dtype,
            value_heads, qk_eps, q_scale, norm_eps, cuda_stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

namespace {

struct alignas(16) GemvNormSync {
    float sum_sq;
    unsigned int done_blocks;
};

struct alignas(16) GemvArgmaxSync {
    unsigned int done_blocks;
    unsigned int pad[3];
};

constexpr size_t kDecodeGemvAddNormMaxBlocks = 144;
constexpr size_t kDecodeGemvArgmaxMaxBlocks = 288;

__device__ __forceinline__ uint4 load_cg_u4(const uint4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    const volatile uint32_t *vp = reinterpret_cast<const volatile uint32_t *>(ptr);
    return make_uint4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ float load_cg_f32(const float *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const volatile float *>(ptr);
#endif
}

__device__ __forceinline__ int64_t load_cg_i64(const int64_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int64_t v;
    asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const volatile int64_t *>(ptr);
#endif
}

template <typename T>
__device__ __forceinline__ float dot_16bit_u4(uint4 a, uint4 b) {
    float acc = 0.0f;
    if constexpr (std::is_same_v<T, half>) {
        const half2 *ap = reinterpret_cast<const half2 *>(&a);
        const half2 *bp = reinterpret_cast<const half2 *>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 af = __half22float2(ap[i]);
            const float2 bf = __half22float2(bp[i]);
            acc = fmaf(af.x, bf.x, acc);
            acc = fmaf(af.y, bf.y, acc);
        }
    } else {
        const __nv_bfloat162 *ap = reinterpret_cast<const __nv_bfloat162 *>(&a);
        const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 af = __bfloat1622float2(ap[i]);
            const float2 bf = __bfloat1622float2(bp[i]);
            acc = fmaf(af.x, bf.x, acc);
            acc = fmaf(af.y, bf.y, acc);
        }
    }
    return acc;
}

template <int THREADS_PER_ROW>
__device__ __forceinline__ float subwarp_reduce_sum(float val) {
    static_assert(THREADS_PER_ROW > 0 && THREADS_PER_ROW <= 32 &&
                  (THREADS_PER_ROW & (THREADS_PER_ROW - 1)) == 0);
    unsigned int mask;
    if constexpr (THREADS_PER_ROW == 32) {
        mask = 0xffffffffu;
    } else {
        const unsigned int lane_in_warp = static_cast<unsigned int>(threadIdx.x) & 31u;
        const unsigned int subwarp_shift = lane_in_warp & ~static_cast<unsigned int>(THREADS_PER_ROW - 1);
        mask = ((1u << THREADS_PER_ROW) - 1u) << subwarp_shift;
    }
#pragma unroll
    for (int off = THREADS_PER_ROW / 2; off > 0; off >>= 1) {
        val += __shfl_xor_sync(mask, val, off, THREADS_PER_ROW);
    }
    return val;
}

template <typename T, int BLOCK_THREADS, int THREADS_PER_ROW, int UNROLL>
__global__ void decode_gemv_swiglu_kernel(
    T *__restrict__ out,
    const T *__restrict__ x,
    const T *__restrict__ gate_up_w,
    size_t di,
    size_t K) {
    constexpr int kGroups = BLOCK_THREADS / THREADS_PER_ROW;
    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / THREADS_PER_ROW;
    const int lane = tid % THREADS_PER_ROW;
    const size_t row = static_cast<size_t>(blockIdx.x) * kGroups + static_cast<size_t>(group);
    if (row >= di) {
        return;
    }

    const size_t k_u4 = K / 8;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x);
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(gate_up_w);
    const uint4 *w_gate_row = w_u4 + row * k_u4;
    const uint4 *w_up_row = w_u4 + (di + row) * k_u4;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    size_t p = static_cast<size_t>(lane);
    for (; p + static_cast<size_t>(UNROLL - 1) * THREADS_PER_ROW < k_u4; p += static_cast<size_t>(UNROLL) * THREADS_PER_ROW) {
        uint4 xv[UNROLL], gw[UNROLL], uw[UNROLL];
#pragma unroll
        for (int s = 0; s < UNROLL; ++s) {
            xv[s] = x_u4[p + static_cast<size_t>(s) * THREADS_PER_ROW];
        }
#pragma unroll
        for (int s = 0; s < UNROLL; ++s) {
            gw[s] = w_gate_row[p + static_cast<size_t>(s) * THREADS_PER_ROW];
            uw[s] = w_up_row[p + static_cast<size_t>(s) * THREADS_PER_ROW];
        }
#pragma unroll
        for (int s = 0; s < UNROLL; ++s) {
            g_acc += dot_16bit_u4<T>(xv[s], gw[s]);
            u_acc += dot_16bit_u4<T>(xv[s], uw[s]);
        }
    }
    for (; p < k_u4; p += THREADS_PER_ROW) {
        const uint4 xv = x_u4[p];
        g_acc += dot_16bit_u4<T>(xv, w_gate_row[p]);
        u_acc += dot_16bit_u4<T>(xv, w_up_row[p]);
    }

    g_acc = subwarp_reduce_sum<THREADS_PER_ROW>(g_acc);
    u_acc = subwarp_reduce_sum<THREADS_PER_ROW>(u_acc);
    if (lane == 0) {
        const float gr = to_float(from_float<T>(g_acc));
        const float ur = to_float(from_float<T>(u_acc));
        out[row] = from_float<T>(ur * gr / (1.0f + __expf(-gr)));
    }
}

template <typename T, int BLOCK_THREADS, int THREADS_PER_ROW, int UNROLL>
__global__ void decode_gemv_plain_kernel(
    T *__restrict__ out,
    const T *__restrict__ x,
    const T *__restrict__ weight,
    size_t N,
    size_t K) {
    constexpr int kGroups = BLOCK_THREADS / THREADS_PER_ROW;
    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / THREADS_PER_ROW;
    const int lane = tid % THREADS_PER_ROW;
    const size_t row = static_cast<size_t>(blockIdx.x) * kGroups + static_cast<size_t>(group);
    if (row >= N) {
        return;
    }

    const size_t k_u4 = K / 8;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x);
    const uint4 *w_row = reinterpret_cast<const uint4 *>(weight) + row * k_u4;

    float acc = 0.0f;
    size_t p = static_cast<size_t>(lane);
    for (; p + static_cast<size_t>(UNROLL - 1) * THREADS_PER_ROW < k_u4; p += static_cast<size_t>(UNROLL) * THREADS_PER_ROW) {
        uint4 xv[UNROLL], wv[UNROLL];
#pragma unroll
        for (int s = 0; s < UNROLL; ++s) {
            xv[s] = x_u4[p + static_cast<size_t>(s) * THREADS_PER_ROW];
            wv[s] = w_row[p + static_cast<size_t>(s) * THREADS_PER_ROW];
        }
#pragma unroll
        for (int s = 0; s < UNROLL; ++s) {
            acc += dot_16bit_u4<T>(xv[s], wv[s]);
        }
    }
    for (; p < k_u4; p += THREADS_PER_ROW) {
        acc += dot_16bit_u4<T>(x_u4[p], w_row[p]);
    }

    acc = subwarp_reduce_sum<THREADS_PER_ROW>(acc);
    if (lane == 0) {
        out[row] = from_float<T>(acc);
    }
}

template <typename T, int BLOCK_THREADS, int THREADS_PER_ROW, int UNROLL>
__global__ void decode_gemv_add_rms_norm_kernel(
    T *__restrict__ x_norm_out,
    T *__restrict__ residual,
    const T *__restrict__ x_in,
    const T *__restrict__ weight,
    const T *__restrict__ norm_w,
    GemvNormSync *__restrict__ sync,
    size_t N,
    size_t K,
    float eps) {
    constexpr int kGroups = BLOCK_THREADS / THREADS_PER_ROW;
    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / THREADS_PER_ROW;
    const int lane = tid % THREADS_PER_ROW;
    const size_t k_u4 = K / 8;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x_in);
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(weight);

    __shared__ float s_block_sq[kGroups];
    float local_sq = 0.0f;
    bool wrote = false;

    for (size_t row = static_cast<size_t>(blockIdx.x) * kGroups + static_cast<size_t>(group);
         row < N;
         row += static_cast<size_t>(gridDim.x) * kGroups) {
        const uint4 *w_row = w_u4 + row * k_u4;
        float acc = 0.0f;
        size_t p = static_cast<size_t>(lane);
        for (; p + static_cast<size_t>(UNROLL - 1) * THREADS_PER_ROW < k_u4;
             p += static_cast<size_t>(UNROLL) * THREADS_PER_ROW) {
            uint4 xv[UNROLL], wv[UNROLL];
#pragma unroll
            for (int s = 0; s < UNROLL; ++s) {
                xv[s] = x_u4[p + static_cast<size_t>(s) * THREADS_PER_ROW];
                wv[s] = w_row[p + static_cast<size_t>(s) * THREADS_PER_ROW];
            }
#pragma unroll
            for (int s = 0; s < UNROLL; ++s) {
                acc += dot_16bit_u4<T>(xv[s], wv[s]);
            }
        }
        for (; p < k_u4; p += THREADS_PER_ROW) {
            acc += dot_16bit_u4<T>(x_u4[p], w_row[p]);
        }
        acc = subwarp_reduce_sum<THREADS_PER_ROW>(acc);
        if (lane == 0) {
            const float proj = to_float(from_float<T>(acc));
            const T updated = from_float<T>(to_float(residual[row]) + proj);
            residual[row] = updated;
            const float uf = to_float(updated);
            local_sq += uf * uf;
            wrote = true;
        }
    }

    if (lane == 0) {
        s_block_sq[group] = local_sq;
        if (wrote) {
            __threadfence();
        }
    }
    __syncthreads();

    __shared__ bool is_last_block;
    __shared__ float s_inv_rms;
    if (tid == 0) {
        float block_sq = 0.0f;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            block_sq += s_block_sq[g];
        }
        atomicAdd(&sync->sum_sq, block_sq);
        __threadfence();
        const unsigned int done = atomicAdd(&sync->done_blocks, 1u) + 1u;
        const bool last = (done == gridDim.x);
        is_last_block = last;
        if (last) {
            const float total_sq = load_cg_f32(&sync->sum_sq);
            sync->sum_sq = 0.0f;
            sync->done_blocks = 0u;
            __threadfence();
            s_inv_rms = rsqrtf(total_sq / static_cast<float>(N) + eps);
        }
    }
    __syncthreads();

    if (is_last_block) {
        const float inv_rms = s_inv_rms;
        const size_t n_u4 = N / 8;
        const uint4 *res_u4 = reinterpret_cast<const uint4 *>(residual);
        const uint4 *nw_u4 = reinterpret_cast<const uint4 *>(norm_w);
        uint4 *out_u4 = reinterpret_cast<uint4 *>(x_norm_out);
        for (size_t p = static_cast<size_t>(tid); p < n_u4; p += BLOCK_THREADS) {
            const uint4 rv = load_cg_u4(res_u4 + p);
            const uint4 wv = nw_u4[p];
            const T *rp = reinterpret_cast<const T *>(&rv);
            const T *wp = reinterpret_cast<const T *>(&wv);
            uint4 ov;
            T *op = reinterpret_cast<T *>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                op[j] = from_float<T>(to_float(rp[j]) * to_float(wp[j]) * inv_rms);
            }
            out_u4[p] = ov;
        }
    }
}

} // namespace

namespace wginfer::models::qwen3_5::nvidia {

bool try_decode_gemv_swiglu(
    std::byte *out,
    const std::byte *x,
    const std::byte *gate_up_w,
    wginferDataType_t dtype,
    size_t di,
    size_t K,
    wginferStream_t stream) {
    if (dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) {
        return false;
    }
    if (!out || !x || !gate_up_w || di == 0 || (di % 4) != 0 || K < 256 || (K % 256) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(gate_up_w) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 0x1) != 0) {
        return false;
    }

    constexpr int kBlock = 128;
    constexpr int kThreadsPerRow = 16;
    constexpr int kGroups = kBlock / kThreadsPerRow;
    const int grid = static_cast<int>(CEIL(di, static_cast<size_t>(kGroups)));
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == WGINFER_DTYPE_F16) {
        decode_gemv_swiglu_kernel<half, kBlock, kThreadsPerRow, 4><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<half *>(out), reinterpret_cast<const half *>(x),
            reinterpret_cast<const half *>(gate_up_w), di, K);
    } else {
        decode_gemv_swiglu_kernel<__nv_bfloat16, kBlock, kThreadsPerRow, 4><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(x),
            reinterpret_cast<const __nv_bfloat16 *>(gate_up_w), di, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_decode_gemv_add_rms_norm(
    std::byte *x_norm_out,
    std::byte *residual,
    const std::byte *x_in,
    const std::byte *weight,
    const std::byte *norm_w,
    std::byte *sync_ws,
    wginferDataType_t dtype,
    size_t N,
    size_t K,
    float eps,
    wginferStream_t stream) {
    if (dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) {
        return false;
    }
    if (!x_norm_out || !residual || !x_in || !weight || !norm_w || !sync_ws) {
        return false;
    }
    if (N < 8 || (N % 8) != 0 || K < 256 || (K % 256) != 0) {
        return false;
    }
    const uintptr_t u4_bits =
        reinterpret_cast<uintptr_t>(x_norm_out) |
        reinterpret_cast<uintptr_t>(residual) |
        reinterpret_cast<uintptr_t>(x_in) |
        reinterpret_cast<uintptr_t>(weight) |
        reinterpret_cast<uintptr_t>(norm_w);
    if ((u4_bits & 0xF) != 0 || (reinterpret_cast<uintptr_t>(sync_ws) & 0x7) != 0) {
        return false;
    }

    constexpr int kBlock = 128;
    constexpr int kThreadsPerRow = 16;
    constexpr int kGroups = kBlock / kThreadsPerRow;
    const int grid = static_cast<int>(std::min<size_t>(N / kGroups, kDecodeGemvAddNormMaxBlocks));
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto *sync_ptr = reinterpret_cast<GemvNormSync *>(sync_ws);
    if (dtype == WGINFER_DTYPE_F16) {
        decode_gemv_add_rms_norm_kernel<half, kBlock, kThreadsPerRow, 4><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<half *>(x_norm_out), reinterpret_cast<half *>(residual),
            reinterpret_cast<const half *>(x_in), reinterpret_cast<const half *>(weight),
            reinterpret_cast<const half *>(norm_w), sync_ptr, N, K, eps);
    } else {
        decode_gemv_add_rms_norm_kernel<__nv_bfloat16, kBlock, kThreadsPerRow, 4><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(x_norm_out), reinterpret_cast<__nv_bfloat16 *>(residual),
            reinterpret_cast<const __nv_bfloat16 *>(x_in), reinterpret_cast<const __nv_bfloat16 *>(weight),
            reinterpret_cast<const __nv_bfloat16 *>(norm_w), sync_ptr, N, K, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_decode_gemv(
    std::byte *out,
    const std::byte *x,
    const std::byte *weight,
    wginferDataType_t dtype,
    size_t N,
    size_t K,
    wginferStream_t stream) {
    if (dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) {
        return false;
    }
    if (!out || !x || !weight || N == 0 || K < 256 || (K % 256) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(weight) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 0x1) != 0) {
        return false;
    }

    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (N <= 6144) {
        constexpr int kBlock = 256;
        constexpr int kThreadsPerRow = 16;
        constexpr int kGroups = kBlock / kThreadsPerRow;
        const int grid = static_cast<int>(CEIL(N, static_cast<size_t>(kGroups)));
        if (dtype == WGINFER_DTYPE_F16) {
            decode_gemv_plain_kernel<half, kBlock, kThreadsPerRow, 2><<<grid, kBlock, 0, cuda_stream>>>(
                reinterpret_cast<half *>(out), reinterpret_cast<const half *>(x),
                reinterpret_cast<const half *>(weight), N, K);
        } else {
            decode_gemv_plain_kernel<__nv_bfloat16, kBlock, kThreadsPerRow, 2><<<grid, kBlock, 0, cuda_stream>>>(
                reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(x),
                reinterpret_cast<const __nv_bfloat16 *>(weight), N, K);
        }
    } else {
        constexpr int kBlock = 128;
        constexpr int kThreadsPerRow = 16;
        constexpr int kGroups = kBlock / kThreadsPerRow;
        const int grid = static_cast<int>(CEIL(N, static_cast<size_t>(kGroups)));
        if (dtype == WGINFER_DTYPE_F16) {
            decode_gemv_plain_kernel<half, kBlock, kThreadsPerRow, 2><<<grid, kBlock, 0, cuda_stream>>>(
                reinterpret_cast<half *>(out), reinterpret_cast<const half *>(x),
                reinterpret_cast<const half *>(weight), N, K);
        } else {
            decode_gemv_plain_kernel<__nv_bfloat16, kBlock, kThreadsPerRow, 2><<<grid, kBlock, 0, cuda_stream>>>(
                reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(x),
                reinterpret_cast<const __nv_bfloat16 *>(weight), N, K);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace wginfer::models::qwen3_5::nvidia

namespace {

__device__ __forceinline__ bool gemv_argmax_is_better(float val, int64_t idx, float best_val, int64_t best_idx) {
    if (idx < 0) {
        return false;
    }
    return best_idx < 0 || val > best_val || (val == best_val && idx < best_idx);
}

__device__ __forceinline__ void gemv_warp_argmax(float local_val, int64_t local_idx, float &max_val, int64_t &max_idx) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffff, local_val, stride);
        const int64_t other_idx = __shfl_down_sync(0xffffffff, local_idx, stride);
        if (gemv_argmax_is_better(other_val, other_idx, local_val, local_idx)) {
            local_val = other_val;
            local_idx = other_idx;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        max_val = local_val;
        max_idx = local_idx;
    }
}

template <int BLOCK_SIZE>
__device__ __forceinline__ void gemv_block_argmax_reduce(
    float thread_val,
    int64_t thread_idx,
    float &out_val,
    int64_t &out_idx) {
    constexpr int warps = BLOCK_SIZE / 32;
    const int warp_id = static_cast<int>(threadIdx.x) / 32;
    const int lane_id = static_cast<int>(threadIdx.x) % 32;
    __shared__ float vals_shared[warps];
    __shared__ int64_t idxs_shared[warps];

    float warp_val = thread_val;
    int64_t warp_idx = thread_idx;
    gemv_warp_argmax(thread_val, thread_idx, warp_val, warp_idx);

    if (lane_id == 0) {
        vals_shared[warp_id] = warp_val;
        idxs_shared[warp_id] = warp_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float lane_val = (lane_id < warps) ? vals_shared[lane_id] : -INFINITY;
        const int64_t lane_idx = (lane_id < warps) ? idxs_shared[lane_id] : -1;
        gemv_warp_argmax(lane_val, lane_idx, out_val, out_idx);
    }
}

template <typename T, int BLOCK_THREADS, int THREADS_PER_ROW, int ROWS_PER_GROUP, int UNROLL>
__global__ void decode_gemv_argmax_1stage_kernel(
    int64_t *__restrict__ max_idx_out,
    const T *__restrict__ x,
    const T *__restrict__ weight,
    std::byte *__restrict__ workspace,
    size_t vocab,
    size_t K) {
    constexpr int kGroups = BLOCK_THREADS / THREADS_PER_ROW;
    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / THREADS_PER_ROW;
    const int lane = tid % THREADS_PER_ROW;
    const size_t k_u4 = K / 8;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x);
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(weight);

    float local_best_val = -INFINITY;
    int64_t local_best_idx = -1;

    const size_t stride_rows = static_cast<size_t>(gridDim.x) * kGroups * ROWS_PER_GROUP;
    for (size_t row_base = (static_cast<size_t>(blockIdx.x) * kGroups + static_cast<size_t>(group)) * ROWS_PER_GROUP;
         row_base < vocab;
         row_base += stride_rows) {
        if (row_base + ROWS_PER_GROUP <= vocab) {
            float acc[ROWS_PER_GROUP] = {};
            size_t p = static_cast<size_t>(lane);
            for (; p + static_cast<size_t>(UNROLL - 1) * THREADS_PER_ROW < k_u4;
                 p += static_cast<size_t>(UNROLL) * THREADS_PER_ROW) {
                uint4 xv[UNROLL];
#pragma unroll
                for (int s = 0; s < UNROLL; ++s) {
                    xv[s] = x_u4[p + static_cast<size_t>(s) * THREADS_PER_ROW];
                }
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    const uint4 *w_row = w_u4 + (row_base + r) * k_u4;
                    uint4 wv[UNROLL];
#pragma unroll
                    for (int s = 0; s < UNROLL; ++s) {
                        wv[s] = w_row[p + static_cast<size_t>(s) * THREADS_PER_ROW];
                    }
#pragma unroll
                    for (int s = 0; s < UNROLL; ++s) {
                        acc[r] += dot_16bit_u4<T>(xv[s], wv[s]);
                    }
                }
            }
            for (; p < k_u4; p += THREADS_PER_ROW) {
                const uint4 xv = x_u4[p];
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    acc[r] += dot_16bit_u4<T>(xv, w_u4[(row_base + r) * k_u4 + p]);
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                acc[r] = subwarp_reduce_sum<THREADS_PER_ROW>(acc[r]);
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    const float v = to_float(from_float<T>(acc[r]));
                    const int64_t idx = static_cast<int64_t>(row_base + r);
                    if (gemv_argmax_is_better(v, idx, local_best_val, local_best_idx)) {
                        local_best_val = v;
                        local_best_idx = idx;
                    }
                }
            }
        } else {
            for (size_t row = row_base; row < vocab; ++row) {
                const uint4 *w_row = w_u4 + row * k_u4;
                float acc = 0.0f;
                for (size_t p = static_cast<size_t>(lane); p < k_u4; p += THREADS_PER_ROW) {
                    acc += dot_16bit_u4<T>(x_u4[p], w_row[p]);
                }
                acc = subwarp_reduce_sum<THREADS_PER_ROW>(acc);
                if (lane == 0) {
                    const float v = to_float(from_float<T>(acc));
                    const int64_t idx = static_cast<int64_t>(row);
                    if (gemv_argmax_is_better(v, idx, local_best_val, local_best_idx)) {
                        local_best_val = v;
                        local_best_idx = idx;
                    }
                }
            }
        }
    }

    float block_val = -INFINITY;
    int64_t block_idx = -1;
    gemv_block_argmax_reduce<BLOCK_THREADS>(
        (lane == 0) ? local_best_val : -INFINITY,
        (lane == 0) ? local_best_idx : -1,
        block_val,
        block_idx);

    auto *sync = reinterpret_cast<GemvArgmaxSync *>(workspace);
    int64_t *ws_idxs = reinterpret_cast<int64_t *>(workspace + sizeof(GemvArgmaxSync));
    float *ws_vals = reinterpret_cast<float *>(ws_idxs + gridDim.x);

    __shared__ bool is_last_block;
    if (tid == 0) {
        ws_idxs[blockIdx.x] = block_idx;
        ws_vals[blockIdx.x] = block_val;
        __threadfence();
        const unsigned int done = atomicAdd(&sync->done_blocks, 1u) + 1u;
        const bool last = (done == gridDim.x);
        is_last_block = last;
        if (last) {
            sync->done_blocks = 0u;
            __threadfence();
        }
    }
    __syncthreads();

    if (is_last_block) {
        float final_best_val = -INFINITY;
        int64_t final_best_idx = -1;
        for (unsigned int b = static_cast<unsigned int>(tid); b < gridDim.x; b += BLOCK_THREADS) {
            const float v = load_cg_f32(ws_vals + b);
            const int64_t idx = load_cg_i64(ws_idxs + b);
            if (gemv_argmax_is_better(v, idx, final_best_val, final_best_idx)) {
                final_best_val = v;
                final_best_idx = idx;
            }
        }
        float out_v = -INFINITY;
        int64_t out_i = -1;
        gemv_block_argmax_reduce<BLOCK_THREADS>(final_best_val, final_best_idx, out_v, out_i);
        if (tid == 0) {
            *max_idx_out = out_i;
        }
    }
}

} // namespace

namespace wginfer::models::qwen3_5::nvidia {

size_t decode_gemv_argmax_workspace_bytes() {
    return sizeof(GemvArgmaxSync) + kDecodeGemvArgmaxMaxBlocks * (sizeof(int64_t) + sizeof(float));
}

bool try_decode_gemv_argmax(
    int64_t *max_idx_out,
    const std::byte *x,
    const std::byte *weight,
    std::byte *workspace,
    wginferDataType_t dtype,
    size_t vocab,
    size_t K,
    wginferStream_t stream) {
    if (dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) {
        return false;
    }
    if (!max_idx_out || !x || !weight || !workspace || vocab == 0 || K < 256 || (K % 256) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(weight) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(workspace) & 0xF) != 0 ||
        (reinterpret_cast<uintptr_t>(max_idx_out) & 0x7) != 0) {
        return false;
    }

    constexpr int kBlock = 256;
    constexpr int kThreadsPerRow = 16;
    constexpr int kRowsPerGroup = 2;
    constexpr int kGroups = kBlock / kThreadsPerRow;
    const size_t total_blocks = CEIL(vocab, static_cast<size_t>(kGroups * kRowsPerGroup));
    const int grid = static_cast<int>(std::min<size_t>(total_blocks, kDecodeGemvArgmaxMaxBlocks));
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == WGINFER_DTYPE_F16) {
        decode_gemv_argmax_1stage_kernel<half, kBlock, kThreadsPerRow, kRowsPerGroup, 4><<<grid, kBlock, 0, cuda_stream>>>(
            max_idx_out, reinterpret_cast<const half *>(x), reinterpret_cast<const half *>(weight),
            workspace, vocab, K);
    } else {
        decode_gemv_argmax_1stage_kernel<__nv_bfloat16, kBlock, kThreadsPerRow, kRowsPerGroup, 4><<<grid, kBlock, 0, cuda_stream>>>(
            max_idx_out, reinterpret_cast<const __nv_bfloat16 *>(x), reinterpret_cast<const __nv_bfloat16 *>(weight),
            workspace, vocab, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace wginfer::models::qwen3_5::nvidia
