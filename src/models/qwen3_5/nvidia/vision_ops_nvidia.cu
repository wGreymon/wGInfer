#include "vision_ops_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/cuda_mma.cuh"
#include "../../../utils/cuda_reduce.cuh"
#include "../../../utils/gpu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__global__ void vision_add_pos_embed_kernel(
    T *__restrict__ hidden,
    const T *__restrict__ pos_embed_w,
    const int32_t *__restrict__ interp_indices,
    const float *__restrict__ interp_weights,
    size_t num_patches,
    size_t hidden_size) {
    const size_t total = num_patches * hidden_size;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const size_t p = idx / hidden_size;
        const size_t c = idx % hidden_size;
        const size_t tap_base = p * 4;
        float pe = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const size_t row = static_cast<size_t>(interp_indices[tap_base + k]);
            pe += to_float(pos_embed_w[row * hidden_size + c]) * interp_weights[tap_base + k];
        }
        const float pe_cast = to_float(from_float<T>(pe));
        hidden[idx] = from_float<T>(to_float(hidden[idx]) + pe_cast);
    }
}

template <typename T>
__global__ void vision_layer_norm_kernel(
    T *__restrict__ out,
    const T *__restrict__ in,
    const T *__restrict__ weight,
    const T *__restrict__ bias,
    size_t rows,
    size_t cols,
    float eps) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T *in_row = in + row * cols;
    T *out_row = out + row * cols;

    float sum_x = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += static_cast<size_t>(blockDim.x)) {
        sum_x += to_float(in_row[c]);
    }
    const float mean = wginfer::cuda::block_reduce_sum<256>(sum_x) / static_cast<float>(cols);

    float sum_sq = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += static_cast<size_t>(blockDim.x)) {
        const float dx = to_float(in_row[c]) - mean;
        sum_sq += dx * dx;
    }
    const float inv_std = rsqrtf(wginfer::cuda::block_reduce_sum<256>(sum_sq) / static_cast<float>(cols) + eps);

    for (size_t c = threadIdx.x; c < cols; c += static_cast<size_t>(blockDim.x)) {
        const float dx = to_float(in_row[c]) - mean;
        const float y = dx * inv_std * to_float(weight[c]) + (bias != nullptr ? to_float(bias[c]) : 0.0f);
        out_row[c] = from_float<T>(y);
    }
}

template <typename T>
__global__ void vision_qkv_rope_kernel(
    T *__restrict__ q_out,
    T *__restrict__ k_out,
    T *__restrict__ v_out,
    const T *__restrict__ qkv_in,
    const float *__restrict__ cos_half,
    const float *__restrict__ sin_half,
    size_t seqlen,
    size_t num_heads,
    size_t head_dim) {
    const size_t half = head_dim / 2;
    const size_t hidden_size = num_heads * head_dim;
    const size_t total = seqlen * num_heads * half;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const size_t j = idx % half;
        const size_t head_flat = idx / half;
        const size_t s = head_flat / num_heads;
        const size_t h = head_flat % num_heads;

        const size_t qkv_base = s * (3 * hidden_size) + h * head_dim;
        const size_t dst_base = (s * num_heads + h) * head_dim;
        const float cosv = cos_half[s * half + j];
        const float sinv = sin_half[s * half + j];

        const float qa = to_float(qkv_in[qkv_base + j]);
        const float qb = to_float(qkv_in[qkv_base + j + half]);
        q_out[dst_base + j] = from_float<T>(qa * cosv - qb * sinv);
        q_out[dst_base + j + half] = from_float<T>(qb * cosv + qa * sinv);

        const float ka = to_float(qkv_in[qkv_base + hidden_size + j]);
        const float kb = to_float(qkv_in[qkv_base + hidden_size + j + half]);
        k_out[dst_base + j] = from_float<T>(ka * cosv - kb * sinv);
        k_out[dst_base + j + half] = from_float<T>(kb * cosv + ka * sinv);

        v_out[dst_base + j] = qkv_in[qkv_base + 2 * hidden_size + j];
        v_out[dst_base + j + half] = qkv_in[qkv_base + 2 * hidden_size + j + half];
    }
}

template <typename T>
__global__ void vision_varlen_attention_kernel(
    T *__restrict__ out,
    const T *__restrict__ q,
    const T *__restrict__ k,
    const T *__restrict__ v,
    const int32_t *__restrict__ tile_seg_start,
    const int32_t *__restrict__ tile_seg_end,
    const int32_t *__restrict__ tile_q_start,
    size_t num_q_tiles,
    size_t num_heads,
    size_t head_dim,
    float scale) {
    constexpr int BQ = wginfer::models::qwen3_5::nvidia::kVisionAttnBQ;
    constexpr int BK = wginfer::models::qwen3_5::nvidia::kVisionAttnBK;
    static_assert(BK == 32);

    const size_t tile_idx = static_cast<size_t>(blockIdx.x);
    const size_t h = static_cast<size_t>(blockIdx.y);
    if (tile_idx >= num_q_tiles || h >= num_heads) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int32_t seg_start = tile_seg_start[tile_idx];
    const int32_t seg_end = tile_seg_end[tile_idx];
    const int32_t q_row = tile_q_start[tile_idx] + warp_id;
    const bool valid_q = (q_row < seg_end);

    extern __shared__ std::byte smem_raw[];
    float *s_scores = reinterpret_cast<float *>(smem_raw);
    T *smem_k = reinterpret_cast<T *>(smem_raw + static_cast<size_t>(BQ * BK) * sizeof(float));
    T *smem_v = smem_k + static_cast<size_t>(BK) * head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_q) {
        const T *q_ptr = q + (static_cast<size_t>(q_row) * num_heads + h) * head_dim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t d = static_cast<size_t>(lane_id + i * 32);
            if (d < head_dim) {
                q_reg[i] = to_float(q_ptr[d]) * scale;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int32_t kv_base = seg_start; kv_base < seg_end; kv_base += BK) {
        const int tile_len = min(BK, seg_end - kv_base);
        const size_t tile_elems = static_cast<size_t>(tile_len) * head_dim;

        for (size_t idx = static_cast<size_t>(tid); idx < tile_elems; idx += BQ * 32) {
            const size_t kv_row = static_cast<size_t>(kv_base) + (idx / head_dim);
            const size_t d = idx % head_dim;
            const size_t global_off = (kv_row * num_heads + h) * head_dim + d;
            smem_k[idx] = k[global_off];
            smem_v[idx] = v[global_off];
        }
        __syncthreads();

        if (valid_q) {
            for (int j = 0; j < tile_len; ++j) {
                const T *k_row = smem_k + static_cast<size_t>(j) * head_dim;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const size_t d = static_cast<size_t>(lane_id + i * 32);
                    if (d < head_dim) {
                        dot += q_reg[i] * to_float(k_row[d]);
                    }
                }
                dot = wginfer::cuda::warp_reduce_sum(dot);
                if (lane_id == 0) {
                    s_scores[warp_id * BK + j] = dot;
                }
            }
            __syncwarp();

            const float score_j = (lane_id < tile_len) ? s_scores[warp_id * BK + lane_id] : -INFINITY;
            float tile_max = score_j;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, stride));
            }
            const float new_max = fmaxf(m_i, tile_max);
            const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - new_max);
            const float p_j = (lane_id < tile_len) ? expf(score_j - new_max) : 0.0f;
            const float tile_sum = wginfer::cuda::warp_reduce_sum(p_j);

            if (lane_id < tile_len) {
                s_scores[warp_id * BK + lane_id] = p_j;
            }
            __syncwarp();

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_reg[i] *= alpha;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const size_t d = static_cast<size_t>(lane_id + i * 32);
                if (d < head_dim) {
                    float v_acc = 0.0f;
                    for (int j = 0; j < tile_len; ++j) {
                        v_acc += s_scores[warp_id * BK + j] * to_float(smem_v[static_cast<size_t>(j) * head_dim + d]);
                    }
                    o_reg[i] += v_acc;
                }
            }
            m_i = new_max;
            l_i = l_i * alpha + tile_sum;
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_i;
        T *out_ptr = out + (static_cast<size_t>(q_row) * num_heads + h) * head_dim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t d = static_cast<size_t>(lane_id + i * 32);
            if (d < head_dim) {
                out_ptr[d] = from_float<T>(o_reg[i] * inv_l);
            }
        }
    }
}

template <typename T>
__global__ void vision_varlen_attention_tc64_kernel(
    T *__restrict__ out,
    const T *__restrict__ q,
    const T *__restrict__ k,
    const T *__restrict__ v,
    const int32_t *__restrict__ tile_seg_start,
    const int32_t *__restrict__ tile_seg_end,
    const int32_t *__restrict__ tile_q_start,
    size_t num_q_tiles,
    size_t num_heads,
    float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int WIDTH = 64;
    constexpr int BQ = wginfer::models::qwen3_5::nvidia::kVisionAttnBQ;
    constexpr int BK = 64;
    constexpr int kThreads = 128;
    constexpr int stride = WIDTH + 8;
    constexpr int warp_cols = WIDTH / 4;
    constexpr int ntiles = warp_cols / 8;
    constexpr int elements = sizeof(uint4) / sizeof(T);
    constexpr int vectors_per_row = WIDTH / elements;
    constexpr float kLog2E = 1.4426950408889634f;
    static_assert(BQ == 16 && elements == 8 && vectors_per_row == 8 && ntiles == 2);

    const size_t tile_idx = static_cast<size_t>(blockIdx.x);
    const size_t h = static_cast<size_t>(blockIdx.y);
    if (tile_idx >= num_q_tiles || h >= num_heads) {
        return;
    }

    const int32_t seg_start = tile_seg_start[tile_idx];
    const int32_t seg_end = tile_seg_end[tile_idx];
    const int32_t q_start = tile_q_start[tile_idx];
    const int q_count = min(BQ, seg_end - q_start);
    if (q_count <= 0 || seg_end <= seg_start) {
        return;
    }

    __shared__ __align__(16) T query[BQ * stride];
    __shared__ __align__(16) T kv[BK * stride];
    __shared__ __align__(16) T weights[BQ * BK];
    __shared__ __align__(16) float scores_smem[BQ * BK];
    __shared__ float tile_rescale[BQ];
    __shared__ float row_sum_smem[BQ];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int pair_col = (lane & 3) * 2;
    const int row_sm = tid >> 3;
    const int lane8 = tid & 7;
    const float exp2_scale = scale * kLog2E;

    // Stage 16x64 Q tile (exactly 1 uint4 per thread across 128 threads).
    {
        const int q_row = tid / vectors_per_row;
        const int q_col = (tid % vectors_per_row) * elements;
        uint4 val{};
        if (q_row < q_count) {
            const T *q_ptr = q + (static_cast<size_t>(q_start + q_row) * num_heads + h) * WIDTH + q_col;
            val = *reinterpret_cast<const uint4 *>(q_ptr);
        }
        *reinterpret_cast<uint4 *>(query + q_row * stride + q_col) = val;
    }
    __syncthreads();

    float out_acc[ntiles][4] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (int32_t kv_base = seg_start; kv_base < seg_end; kv_base += BK) {
        const int count = min(BK, seg_end - kv_base);

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int vec_idx = tid + s * kThreads;
            const int kv_row = vec_idx / vectors_per_row;
            const int kv_col = (vec_idx % vectors_per_row) * elements;
            T *dst = kv + kv_row * stride + kv_col;
            if (kv_row < count) {
                wginfer::cuda::cp_async_16(
                    dst, k + (static_cast<size_t>(kv_base + kv_row) * num_heads + h) * WIDTH + kv_col);
            } else {
                *reinterpret_cast<uint4 *>(dst) = uint4{};
            }
        }
        wginfer::cuda::cp_async_commit();
        wginfer::cuda::cp_async_wait<0>();
        __syncthreads();

        float dot[ntiles][4] = {};
#pragma unroll
        for (int depth = 0; depth < WIDTH; depth += 16) {
            const uint4 a = wginfer::cuda::load_a_fragment(
                query + (lane % 16) * stride + depth + (lane / 16) * 8);
#pragma unroll
            for (int nt = 0; nt < ntiles; ++nt) {
                const uint2 b = wginfer::cuda::load_b_fragment<false>(
                    kv + (warp * 16 + nt * 8 + (lane % 8)) * stride + depth + ((lane / 8) % 2) * 8);
                wginfer::cuda::mma_tile<T>(dot[nt], a, b);
            }
        }
#pragma unroll
        for (int nt = 0; nt < ntiles; ++nt) {
            const int col = warp * 16 + nt * 8 + pair_col;
            scores_smem[r0 * BK + col] = dot[nt][0];
            scores_smem[r0 * BK + col + 1] = dot[nt][1];
            scores_smem[r1 * BK + col] = dot[nt][2];
            scores_smem[r1 * BK + col + 1] = dot[nt][3];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int vec_idx = tid + s * kThreads;
            const int kv_row = vec_idx / vectors_per_row;
            const int kv_col = (vec_idx % vectors_per_row) * elements;
            T *dst = kv + kv_row * stride + kv_col;
            if (kv_row < count) {
                wginfer::cuda::cp_async_16(
                    dst, v + (static_cast<size_t>(kv_base + kv_row) * num_heads + h) * WIDTH + kv_col);
            } else {
                *reinterpret_cast<uint4 *>(dst) = uint4{};
            }
        }
        wginfer::cuda::cp_async_commit();

        float s[8];
        float tile_max = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = i * 8 + lane8;
            s[i] = (col < count) ? (scores_smem[row_sm * BK + col] * exp2_scale) : -INFINITY;
            tile_max = fmaxf(tile_max, s[i]);
        }
        for (int delta = 4; delta > 0; delta >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, delta, 8));
        }
        const float new_max = fmaxf(running_max, tile_max);
        const float alpha = (running_sum > 0.0f && isfinite(new_max)) ? exp2f(running_max - new_max) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = i * 8 + lane8;
            const float w = (col < count && isfinite(new_max)) ? exp2f(s[i] - new_max) : 0.0f;
            weights[row_sm * BK + col] = from_float<T>(w);
            sum += w;
        }
        for (int delta = 4; delta > 0; delta >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, delta, 8);
        }
        running_max = new_max;
        running_sum = running_sum * alpha + sum;
        if (lane8 == 0) {
            tile_rescale[row_sm] = alpha;
            row_sum_smem[row_sm] = running_sum;
        }

        wginfer::cuda::cp_async_wait<0>();
        __syncthreads();

        if (kv_base > seg_start) {
            const float a0 = tile_rescale[r0];
            const float a1 = tile_rescale[r1];
#pragma unroll
            for (int t = 0; t < ntiles; ++t) {
                out_acc[t][0] *= a0;
                out_acc[t][1] *= a0;
                out_acc[t][2] *= a1;
                out_acc[t][3] *= a1;
            }
        }
#pragma unroll
        for (int key = 0; key < BK; key += 16) {
            const uint4 p = wginfer::cuda::load_a_fragment(
                weights + (lane % 16) * BK + key + (lane / 16) * 8);
#pragma unroll
            for (int t = 0; t < ntiles; ++t) {
                const uint2 b = wginfer::cuda::load_b_fragment<true>(
                    kv + (key + (lane % 16)) * stride + warp * warp_cols + t * 8);
                wginfer::cuda::mma_tile<T>(out_acc[t], p, b);
            }
        }
        if (kv_base + BK < seg_end) {
            __syncthreads();
        }
    }

    const float inv_l0 = (row_sum_smem[r0] > 0.0f) ? (1.0f / row_sum_smem[r0]) : 0.0f;
    const float inv_l1 = (row_sum_smem[r1] > 0.0f) ? (1.0f / row_sum_smem[r1]) : 0.0f;
    if (r0 < q_count) {
        T *out0 = out + (static_cast<size_t>(q_start + r0) * num_heads + h) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            out0[t * 8] = from_float<T>(out_acc[t][0] * inv_l0);
            out0[t * 8 + 1] = from_float<T>(out_acc[t][1] * inv_l0);
        }
    }
    if (r1 < q_count) {
        T *out1 = out + (static_cast<size_t>(q_start + r1) * num_heads + h) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            out1[t * 8] = from_float<T>(out_acc[t][2] * inv_l1);
            out1[t * 8 + 1] = from_float<T>(out_acc[t][3] * inv_l1);
        }
    }
#endif
}

template <typename T, bool APPROX_TANH>
__global__ void vision_gelu_kernel(T *__restrict__ data, size_t numel) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < numel;
         idx += stride) {
        const float x = to_float(data[idx]);
        float y;
        if constexpr (APPROX_TANH) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            constexpr float kCoeff = 0.044715f;
            const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
            y = 0.5f * x * (1.0f + tanhf(inner));
        } else {
            constexpr float kInvSqrt2 = 0.7071067811865475f;
            y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        }
        data[idx] = from_float<T>(y);
    }
}

__global__ void scatter_rows_u4_kernel(
    uint4 *__restrict__ dst,
    const uint4 *__restrict__ src,
    const int64_t *__restrict__ dst_rows,
    size_t num_rows,
    size_t u4_per_row) {
    const size_t total = num_rows * u4_per_row;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const size_t r = idx / u4_per_row;
        const size_t c = idx % u4_per_row;
        const int64_t dst_row = dst_rows[r];
        dst[static_cast<size_t>(dst_row) * u4_per_row + c] = src[idx];
    }
}

__global__ void scatter_rows_byte_kernel(
    std::byte *__restrict__ dst,
    const std::byte *__restrict__ src,
    const int64_t *__restrict__ dst_rows,
    size_t num_rows,
    size_t row_bytes) {
    const size_t total = num_rows * row_bytes;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const size_t r = idx / row_bytes;
        const size_t c = idx % row_bytes;
        const int64_t dst_row = dst_rows[r];
        dst[static_cast<size_t>(dst_row) * row_bytes + c] = src[idx];
    }
}

inline int capped_grid_1d(size_t items, int block_size) {
    const size_t blocks = CEIL(items, static_cast<size_t>(block_size));
    return static_cast<int>(std::min<size_t>(blocks, 65535));
}

} // namespace

namespace wginfer::models::qwen3_5::nvidia {

void vision_add_pos_embed(
    std::byte *hidden,
    const std::byte *pos_embed_w,
    const int32_t *interp_indices,
    const float *interp_weights,
    wginferDataType_t dtype,
    size_t num_patches,
    size_t hidden_size,
    wginferStream_t stream) {
    if (num_patches == 0 || hidden_size == 0) {
        return;
    }
    constexpr int kBlock = 256;
    const int grid = capped_grid_1d(num_patches * hidden_size, kBlock);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_add_pos_embed_kernel<float><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<float *>(hidden), reinterpret_cast<const float *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    case WGINFER_DTYPE_F16:
        vision_add_pos_embed_kernel<half><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<half *>(hidden), reinterpret_cast<const half *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    case WGINFER_DTYPE_BF16:
        vision_add_pos_embed_kernel<__nv_bfloat16><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(hidden), reinterpret_cast<const __nv_bfloat16 *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_layer_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    wginferDataType_t dtype,
    size_t rows,
    size_t cols,
    float eps,
    wginferStream_t stream) {
    if (rows == 0 || cols == 0) {
        return;
    }
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(rows);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_layer_norm_kernel<float><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias),
            rows, cols, eps);
        break;
    case WGINFER_DTYPE_F16:
        vision_layer_norm_kernel<half><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<half *>(out), reinterpret_cast<const half *>(in),
            reinterpret_cast<const half *>(weight), reinterpret_cast<const half *>(bias),
            rows, cols, eps);
        break;
    case WGINFER_DTYPE_BF16:
        vision_layer_norm_kernel<__nv_bfloat16><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(in),
            reinterpret_cast<const __nv_bfloat16 *>(weight), reinterpret_cast<const __nv_bfloat16 *>(bias),
            rows, cols, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_rope(
    std::byte *q_out,
    std::byte *k_out,
    std::byte *v_out,
    const std::byte *qkv_in,
    const float *cos_half,
    const float *sin_half,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t num_heads,
    size_t head_dim,
    wginferStream_t stream) {
    if (seqlen == 0 || num_heads == 0 || head_dim == 0) {
        return;
    }
    constexpr int kBlock = 256;
    const size_t total = seqlen * num_heads * (head_dim / 2);
    const int grid = capped_grid_1d(total, kBlock);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_qkv_rope_kernel<float><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<float *>(q_out), reinterpret_cast<float *>(k_out), reinterpret_cast<float *>(v_out),
            reinterpret_cast<const float *>(qkv_in), cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    case WGINFER_DTYPE_F16:
        vision_qkv_rope_kernel<half><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<half *>(q_out), reinterpret_cast<half *>(k_out), reinterpret_cast<half *>(v_out),
            reinterpret_cast<const half *>(qkv_in), cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    case WGINFER_DTYPE_BF16:
        vision_qkv_rope_kernel<__nv_bfloat16><<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(q_out), reinterpret_cast<__nv_bfloat16 *>(k_out),
            reinterpret_cast<__nv_bfloat16 *>(v_out), reinterpret_cast<const __nv_bfloat16 *>(qkv_in),
            cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_varlen_attention(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const int32_t *tile_seg_start,
    const int32_t *tile_seg_end,
    const int32_t *tile_q_start,
    size_t num_q_tiles,
    wginferDataType_t dtype,
    size_t num_heads,
    size_t head_dim,
    float scale,
    wginferStream_t stream) {
    if (num_q_tiles == 0 || num_heads == 0 || head_dim == 0) {
        return;
    }
    constexpr int kBlock = kVisionAttnBQ * 32;
    const dim3 grid(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(num_heads));
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(q)
                               | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v);
    if (head_dim == 64 && (align_mask & 0xFULL) == 0 &&
        (dtype == WGINFER_DTYPE_F16 || dtype == WGINFER_DTYPE_BF16)) {
        if (dtype == WGINFER_DTYPE_F16 &&
            wginfer::cuda::has_sm80_tensor_cores(
                reinterpret_cast<const void *>(vision_varlen_attention_tc64_kernel<half>))) {
            vision_varlen_attention_tc64_kernel<half><<<grid, 128, 0, cuda_stream>>>(
                reinterpret_cast<half *>(out), reinterpret_cast<const half *>(q),
                reinterpret_cast<const half *>(k), reinterpret_cast<const half *>(v),
                tile_seg_start, tile_seg_end, tile_q_start, num_q_tiles, num_heads, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (dtype == WGINFER_DTYPE_BF16 &&
            wginfer::cuda::has_sm80_tensor_cores(
                reinterpret_cast<const void *>(vision_varlen_attention_tc64_kernel<__nv_bfloat16>))) {
            vision_varlen_attention_tc64_kernel<__nv_bfloat16><<<grid, 128, 0, cuda_stream>>>(
                reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(q),
                reinterpret_cast<const __nv_bfloat16 *>(k), reinterpret_cast<const __nv_bfloat16 *>(v),
                tile_seg_start, tile_seg_end, tile_q_start, num_q_tiles, num_heads, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const size_t elem_size = wginfer::utils::dsize(dtype);
    const size_t smem_bytes =
        static_cast<size_t>(kVisionAttnBQ * kVisionAttnBK) * sizeof(float) +
        2 * static_cast<size_t>(kVisionAttnBK) * head_dim * elem_size;

    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_varlen_attention_kernel<float><<<grid, kBlock, smem_bytes, cuda_stream>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
            tile_seg_start, tile_seg_end, tile_q_start, num_q_tiles, num_heads, head_dim, scale);
        break;
    case WGINFER_DTYPE_F16:
        vision_varlen_attention_kernel<half><<<grid, kBlock, smem_bytes, cuda_stream>>>(
            reinterpret_cast<half *>(out), reinterpret_cast<const half *>(q),
            reinterpret_cast<const half *>(k), reinterpret_cast<const half *>(v),
            tile_seg_start, tile_seg_end, tile_q_start, num_q_tiles, num_heads, head_dim, scale);
        break;
    case WGINFER_DTYPE_BF16:
        vision_varlen_attention_kernel<__nv_bfloat16><<<grid, kBlock, smem_bytes, cuda_stream>>>(
            reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const __nv_bfloat16 *>(k), reinterpret_cast<const __nv_bfloat16 *>(v),
            tile_seg_start, tile_seg_end, tile_q_start, num_q_tiles, num_heads, head_dim, scale);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_gelu(
    std::byte *data,
    wginferDataType_t dtype,
    size_t numel,
    bool approximate_tanh,
    wginferStream_t stream) {
    if (numel == 0) {
        return;
    }
    constexpr int kBlock = 256;
    const int grid = capped_grid_1d(numel, kBlock);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *ptr) {
        using ElemT = std::remove_pointer_t<decltype(ptr)>;
        if (approximate_tanh) {
            vision_gelu_kernel<ElemT, true><<<grid, kBlock, 0, cuda_stream>>>(ptr, numel);
        } else {
            vision_gelu_kernel<ElemT, false><<<grid, kBlock, 0, cuda_stream>>>(ptr, numel);
        }
    };
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        launch(reinterpret_cast<float *>(data));
        break;
    case WGINFER_DTYPE_F16:
        launch(reinterpret_cast<half *>(data));
        break;
    case WGINFER_DTYPE_BF16:
        launch(reinterpret_cast<__nv_bfloat16 *>(data));
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void scatter_rows(
    std::byte *dst,
    const std::byte *src,
    const int64_t *dst_rows,
    size_t num_rows,
    size_t row_bytes,
    wginferStream_t stream) {
    if (num_rows == 0 || row_bytes == 0) {
        return;
    }
    constexpr int kBlock = 256;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_bits & 0xFULL) == 0 && (row_bytes % sizeof(uint4)) == 0) {
        const size_t u4_per_row = row_bytes / sizeof(uint4);
        const int grid = capped_grid_1d(num_rows * u4_per_row, kBlock);
        scatter_rows_u4_kernel<<<grid, kBlock, 0, cuda_stream>>>(
            reinterpret_cast<uint4 *>(dst), reinterpret_cast<const uint4 *>(src),
            dst_rows, num_rows, u4_per_row);
    } else {
        const int grid = capped_grid_1d(num_rows * row_bytes, kBlock);
        scatter_rows_byte_kernel<<<grid, kBlock, 0, cuda_stream>>>(
            dst, src, dst_rows, num_rows, row_bytes);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::models::qwen3_5::nvidia
