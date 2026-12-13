#include "linear_attention_nvidia.cuh"

#include "../../../core/wginfer_core.hpp"
#include "../../../tensor/tensor.hpp"
#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"
#include "../../self_attention/nvidia/tensor_attention.cuh"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

namespace attention = wginfer::ops::nvidia::attention;

__device__ __forceinline__ float read_value(const std::byte *data, wginferDataType_t dtype, size_t idx) {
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

template <typename DataT, typename StateT>
__global__ void linear_attention_warp_k128_kernel(
    DataT *__restrict__ out,
    const DataT *__restrict__ q,
    const DataT *__restrict__ k,
    const DataT *__restrict__ v,
    const std::byte *__restrict__ g,
    const std::byte *__restrict__ beta,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    const StateT *__restrict__ initial_state,
    StateT *__restrict__ final_state,
    size_t seqlen,
    size_t nhead,
    size_t vdim) {
    constexpr int kDim = 128;
    constexpr int kChunkT = 8;
    constexpr int kBlockThreads = 64;
    constexpr int kBv = 16;

    const size_t head = static_cast<size_t>(blockIdx.x);
    if (head >= nhead) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_tid = lane >> 3;
    const int v_local = lane & 7;
    const int v_in_tile = warp_id * 8 + v_local;
    const size_t v_col = static_cast<size_t>(blockIdx.y) * kBv + static_cast<size_t>(v_in_tile);
    const bool v_valid = v_col < vdim;

    float s[32];
    const size_t head_state_base = head * kDim * vdim;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        if (initial_state != nullptr && v_valid) {
            const size_t ki = static_cast<size_t>(k_tid + r * 4);
            s[r] = to_float(initial_state[head_state_base + ki * vdim + v_col]);
        } else {
            s[r] = 0.0f;
        }
    }

    __shared__ float q_smem[kChunkT][kDim];
    __shared__ float k_smem[kChunkT][kDim];
    __shared__ float v_smem[kChunkT][kBv];
    __shared__ float g_smem[kChunkT];
    __shared__ float beta_smem[kChunkT];

    for (size_t t_base = 0; t_base < seqlen; t_base += kChunkT) {
        const int chunk = static_cast<int>(min(static_cast<size_t>(kChunkT), seqlen - t_base));
        for (int idx = tid; idx < chunk * kDim; idx += kBlockThreads) {
            const int ct = idx / kDim;
            const int kd = idx % kDim;
            const size_t seq = t_base + static_cast<size_t>(ct);
            const size_t qk_off = (seq * nhead + head) * kDim + static_cast<size_t>(kd);
            q_smem[ct][kd] = to_float(q[qk_off]);
            k_smem[ct][kd] = to_float(k[qk_off]);
        }
        for (int idx = tid; idx < chunk * kBv; idx += kBlockThreads) {
            const int ct = idx / kBv;
            const int vl = idx % kBv;
            const size_t vc = static_cast<size_t>(blockIdx.y) * kBv + static_cast<size_t>(vl);
            const size_t seq = t_base + static_cast<size_t>(ct);
            v_smem[ct][vl] = (vc < vdim) ? to_float(v[(seq * nhead + head) * vdim + vc]) : 0.0f;
        }
        if (tid < chunk) {
            const size_t scalar_off = (t_base + static_cast<size_t>(tid)) * nhead + head;
            g_smem[tid] = expf(read_value(g, g_dtype, scalar_off));
            beta_smem[tid] = read_value(beta, beta_dtype, scalar_off);
        }
        __syncthreads();

        for (int ct = 0; ct < chunk; ++ct) {
            const float g_scale = g_smem[ct];
            const float beta_scale = beta_smem[ct];
            const float v_val = v_smem[ct][v_in_tile];

            float kv_mem = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float decayed = s[r] * g_scale;
                s[r] = decayed;
                kv_mem = fmaf(decayed, k_smem[ct][k_tid + r * 4], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xffffffff, kv_mem, 16);

            const float delta = (v_val - kv_mem) * beta_scale;
            float out_acc = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float updated = fmaf(k_smem[ct][k_tid + r * 4], delta, s[r]);
                s[r] = updated;
                out_acc = fmaf(updated, q_smem[ct][k_tid + r * 4], out_acc);
            }
            out_acc += __shfl_xor_sync(0xffffffff, out_acc, 8);
            out_acc += __shfl_xor_sync(0xffffffff, out_acc, 16);

            if (k_tid == 0 && v_valid) {
                const size_t seq = t_base + static_cast<size_t>(ct);
                out[(seq * nhead + head) * vdim + v_col] = from_float<DataT>(out_acc);
            }
        }
        if (t_base + kChunkT < seqlen) {
            __syncthreads();
        }
    }

    if (final_state != nullptr && v_valid) {
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const size_t ki = static_cast<size_t>(k_tid + r * 4);
            final_state[head_state_base + ki * vdim + v_col] = from_float<StateT>(s[r]);
        }
    }
}

__device__ __forceinline__ float block_reduce_sum_128(float val, float *warp_red) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) {
        warp_red[warp] = val;
    }
    __syncthreads();
    float sum = (lane < 4) ? warp_red[lane] : 0.0f;
#pragma unroll
    for (int offset = 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    __syncthreads();
    return __shfl_sync(0xffffffff, sum, 0);
}

template <typename DataT, typename StateT>
__global__ void linear_attention_general_kernel(
    DataT *__restrict__ out,
    const DataT *__restrict__ q,
    const DataT *__restrict__ k,
    const DataT *__restrict__ v,
    const std::byte *__restrict__ g,
    const std::byte *__restrict__ beta,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    const StateT *__restrict__ initial_state,
    StateT *__restrict__ final_state,
    size_t seqlen,
    size_t nhead,
    size_t kdim,
    size_t vdim) {
    const size_t head = static_cast<size_t>(blockIdx.x);
    const size_t v_col = static_cast<size_t>(blockIdx.y);
    if (head >= nhead || v_col >= vdim) {
        return;
    }

    extern __shared__ float s_col[];
    __shared__ float warp_red[4];

    const size_t head_state_base = head * kdim * vdim;
    for (size_t ki = static_cast<size_t>(threadIdx.x); ki < kdim; ki += static_cast<size_t>(blockDim.x)) {
        s_col[ki] = initial_state != nullptr
            ? to_float(initial_state[head_state_base + ki * vdim + v_col])
            : 0.0f;
    }
    __syncthreads();

    for (size_t seq = 0; seq < seqlen; ++seq) {
        const size_t scalar_offset = seq * nhead + head;
        const float g_scale = expf(read_value(g, g_dtype, scalar_offset));
        const float beta_scale = read_value(beta, beta_dtype, scalar_offset);
        const float v_val = to_float(v[(seq * nhead + head) * vdim + v_col]);
        const size_t qk_base = (seq * nhead + head) * kdim;

        float local_kv = 0.0f;
        for (size_t ki = static_cast<size_t>(threadIdx.x); ki < kdim; ki += static_cast<size_t>(blockDim.x)) {
            const float decayed = s_col[ki] * g_scale;
            s_col[ki] = decayed;
            local_kv = fmaf(decayed, to_float(k[qk_base + ki]), local_kv);
        }
        const float kv_mem = block_reduce_sum_128(local_kv, warp_red);
        const float delta = (v_val - kv_mem) * beta_scale;

        float local_out = 0.0f;
        for (size_t ki = static_cast<size_t>(threadIdx.x); ki < kdim; ki += static_cast<size_t>(blockDim.x)) {
            const float updated = fmaf(to_float(k[qk_base + ki]), delta, s_col[ki]);
            s_col[ki] = updated;
            local_out = fmaf(updated, to_float(q[qk_base + ki]), local_out);
        }
        const float out_acc = block_reduce_sum_128(local_out, warp_red);
        if (threadIdx.x == 0) {
            out[(seq * nhead + head) * vdim + v_col] = from_float<DataT>(out_acc);
        }
    }

    if (final_state != nullptr) {
        for (size_t ki = static_cast<size_t>(threadIdx.x); ki < kdim; ki += static_cast<size_t>(blockDim.x)) {
            final_state[head_state_base + ki * vdim + v_col] = from_float<StateT>(s_col[ki]);
        }
    }
}

#if __CUDA_ARCH__ >= 800
template <typename T>
__device__ __forceinline__ uint32_t pack_pair(float first, float second) {
    uint32_t result;
    if constexpr (std::is_same_v<T, half>) {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(first), "f"(second));
    } else {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(first), "f"(second));
    }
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
#endif

constexpr int kChunkBT = 64;
constexpr int kChunkKDim = 128;
constexpr int kChunkVDim = 128;

// Stage 1: per-(chunk, head) prefix sum of g, Neumann WY inversion A=(I+M)^-1, W=A*(beta*exp(g_cum)*K), U=A*(beta*V).
template <typename DataT>
__global__ void gdn_chunk_prepare_wu_kernel(
    DataT *__restrict__ w_out,
    DataT *__restrict__ u_out,
    float *__restrict__ g_cum_out,
    const DataT *__restrict__ k,
    const DataT *__restrict__ v,
    const std::byte *__restrict__ g,
    const std::byte *__restrict__ beta,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    size_t seqlen,
    size_t nhead) {
#if __CUDA_ARCH__ >= 800
    constexpr int BT = kChunkBT;
    constexpr int kDim = kChunkKDim;
    constexpr int kStrideKV = kDim + attention::row_padding; // 136
    constexpr int kStrideA = BT + attention::row_padding;    // 72
    constexpr int kPacks = kDim / (sizeof(uint4) / sizeof(DataT));

    const size_t chunk_id = static_cast<size_t>(blockIdx.x);
    const size_t head = static_cast<size_t>(blockIdx.y);
    const size_t n_chunks = static_cast<size_t>(gridDim.x);
    const size_t t_start = chunk_id * BT;
    const int count = static_cast<int>(min(static_cast<size_t>(BT), seqlen - t_start));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int pair_col = (lane & 3) * 2;
    const int m_base = warp * 16;

    __shared__ __align__(16) DataT kv_smem[BT][kStrideKV];
    __shared__ float a_f32[BT][BT + 1];
    __shared__ __align__(16) DataT a_half[BT][kStrideA];
    __shared__ float g_cum_smem[BT];
    __shared__ float beta_smem[BT];
    __shared__ float row_buf[BT];

    if (tid < BT) {
        if (tid < count) {
            const size_t scalar_off = (t_start + static_cast<size_t>(tid)) * nhead + head;
            g_cum_smem[tid] = read_value(g, g_dtype, scalar_off);
            beta_smem[tid] = read_value(beta, beta_dtype, scalar_off);
        } else {
            g_cum_smem[tid] = 0.0f;
            beta_smem[tid] = 0.0f;
        }
    }
    for (int i = tid; i < BT * kPacks; i += 128) {
        const int r = i / kPacks;
        const int c = (i % kPacks) * 8;
        uint4 pack{};
        if (r < count) {
            pack = *reinterpret_cast<const uint4 *>(k + ((t_start + r) * nhead + head) * kDim + c);
        }
        *reinterpret_cast<uint4 *>(&kv_smem[r][c]) = pack;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < count; ++i) {
            acc += g_cum_smem[i];
            g_cum_smem[i] = acc;
        }
    }
    __syncthreads();

    if (tid < BT) {
        g_cum_out[(head * n_chunks + chunk_id) * BT + tid] = g_cum_smem[tid];
    }

    float kk_acc[BT / 8][4] = {};
#pragma unroll
    for (int depth = 0; depth < kDim; depth += 16) {
        const uint4 a = attention::load_a_fragment(&kv_smem[m_base + (lane % 16)][depth + (lane / 16) * 8]);
#pragma unroll
        for (int nt = 0; nt < BT / 8; ++nt) {
            const uint2 b = attention::load_b_fragment<false>(
                &kv_smem[nt * 8 + (lane % 8)][depth + ((lane / 8) % 2) * 8]);
            attention::mma_tile<DataT>(kk_acc[nt], a, b);
        }
    }

    const int row0 = m_base + r0;
    const int row1 = m_base + r1;
    const float g_r0 = (row0 < count) ? g_cum_smem[row0] : 0.0f;
    const float b_r0 = (row0 < count) ? beta_smem[row0] : 0.0f;
    const float g_r1 = (row1 < count) ? g_cum_smem[row1] : 0.0f;
    const float b_r1 = (row1 < count) ? beta_smem[row1] : 0.0f;
#pragma unroll
    for (int nt = 0; nt < BT / 8; ++nt) {
        const int c0 = nt * 8 + pair_col;
        const int c1 = c0 + 1;
        a_f32[row0][c0] = (row0 == c0) ? 1.0f : ((row0 < count && c0 < row0) ? kk_acc[nt][0] * b_r0 * expf(g_r0 - g_cum_smem[c0]) : 0.0f);
        a_f32[row0][c1] = (row0 == c1) ? 1.0f : ((row0 < count && c1 < row0) ? kk_acc[nt][1] * b_r0 * expf(g_r0 - g_cum_smem[c1]) : 0.0f);
        a_f32[row1][c0] = (row1 == c0) ? 1.0f : ((row1 < count && c0 < row1) ? kk_acc[nt][2] * b_r1 * expf(g_r1 - g_cum_smem[c0]) : 0.0f);
        a_f32[row1][c1] = (row1 == c1) ? 1.0f : ((row1 < count && c1 < row1) ? kk_acc[nt][3] * b_r1 * expf(g_r1 - g_cum_smem[c1]) : 0.0f);
    }
    __syncthreads();

    for (int i = 1; i < count; ++i) {
        if (tid < i) {
            row_buf[tid] = a_f32[i][tid];
        }
        __syncthreads();
        if (tid < i) {
            float acc = -row_buf[tid];
            for (int m = tid + 1; m < i; ++m) {
                acc -= row_buf[m] * a_f32[m][tid];
            }
            a_f32[i][tid] = acc;
        }
        __syncthreads();
    }

    for (int i = tid; i < BT * BT; i += 128) {
        const int r = i / BT;
        const int c = i % BT;
        a_half[r][c] = (c <= r) ? from_float<DataT>(a_f32[r][c]) : from_float<DataT>(0.0f);
    }
    if (tid < BT) {
        row_buf[tid] = (tid < count) ? (beta_smem[tid] * expf(g_cum_smem[tid])) : 0.0f;
    }
    __syncthreads();

    for (int i = tid; i < BT * kPacks; i += 128) {
        const int r = i / kPacks;
        const int c = (i % kPacks) * 8;
        if (r < count) {
            const float scale = row_buf[r];
            uint4 pack = *reinterpret_cast<const uint4 *>(&kv_smem[r][c]);
            DataT *elems = reinterpret_cast<DataT *>(&pack);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                elems[j] = from_float<DataT>(to_float(elems[j]) * scale);
            }
            *reinterpret_cast<uint4 *>(&kv_smem[r][c]) = pack;
        } else {
            *reinterpret_cast<uint4 *>(&kv_smem[r][c]) = uint4{};
        }
    }
    __syncthreads();

    float w_acc[kDim / 8][4] = {};
#pragma unroll
    for (int depth = 0; depth < BT; depth += 16) {
        const uint4 a = attention::load_a_fragment(&a_half[m_base + (lane % 16)][depth + (lane / 16) * 8]);
#pragma unroll
        for (int nt = 0; nt < kDim / 8; ++nt) {
            const uint2 b = attention::load_b_fragment<true>(&kv_smem[depth + (lane % 16)][nt * 8]);
            attention::mma_tile<DataT>(w_acc[nt], a, b);
        }
    }

    const size_t chunk_mat_base = (head * n_chunks + chunk_id) * BT * kDim;
    DataT *w_dst0 = w_out + chunk_mat_base + row0 * kDim + pair_col;
    DataT *w_dst1 = w_out + chunk_mat_base + row1 * kDim + pair_col;
#pragma unroll
    for (int nt = 0; nt < kDim / 8; ++nt) {
        *reinterpret_cast<uint32_t *>(w_dst0 + nt * 8) = pack_pair<DataT>(w_acc[nt][0], w_acc[nt][1]);
        *reinterpret_cast<uint32_t *>(w_dst1 + nt * 8) = pack_pair<DataT>(w_acc[nt][2], w_acc[nt][3]);
    }
    __syncthreads();

    for (int i = tid; i < BT * kPacks; i += 128) {
        const int r = i / kPacks;
        const int c = (i % kPacks) * 8;
        uint4 pack{};
        if (r < count) {
            const float scale = beta_smem[r];
            pack = *reinterpret_cast<const uint4 *>(v + ((t_start + r) * nhead + head) * kDim + c);
            DataT *elems = reinterpret_cast<DataT *>(&pack);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                elems[j] = from_float<DataT>(to_float(elems[j]) * scale);
            }
        }
        *reinterpret_cast<uint4 *>(&kv_smem[r][c]) = pack;
    }
    __syncthreads();

    float u_acc[kDim / 8][4] = {};
#pragma unroll
    for (int depth = 0; depth < BT; depth += 16) {
        const uint4 a = attention::load_a_fragment(&a_half[m_base + (lane % 16)][depth + (lane / 16) * 8]);
#pragma unroll
        for (int nt = 0; nt < kDim / 8; ++nt) {
            const uint2 b = attention::load_b_fragment<true>(&kv_smem[depth + (lane % 16)][nt * 8]);
            attention::mma_tile<DataT>(u_acc[nt], a, b);
        }
    }

    DataT *u_dst0 = u_out + chunk_mat_base + row0 * kDim + pair_col;
    DataT *u_dst1 = u_out + chunk_mat_base + row1 * kDim + pair_col;
#pragma unroll
    for (int nt = 0; nt < kDim / 8; ++nt) {
        *reinterpret_cast<uint32_t *>(u_dst0 + nt * 8) = pack_pair<DataT>(u_acc[nt][0], u_acc[nt][1]);
        *reinterpret_cast<uint32_t *>(u_dst1 + nt * 8) = pack_pair<DataT>(u_acc[nt][2], u_acc[nt][3]);
    }
#endif
}

// Stage 2: sequential across chunks per (head, V_tile=32) keeping S[128, 32] in registers across all chunks.
template <typename DataT, typename StateT>
__global__ void gdn_chunk_recurrence_kernel(
    DataT *__restrict__ out,
    const DataT *__restrict__ q,
    const DataT *__restrict__ k,
    const DataT *__restrict__ w_in,
    const DataT *__restrict__ u_in,
    const float *__restrict__ g_cum_in,
    const StateT *__restrict__ initial_state,
    StateT *__restrict__ final_state,
    size_t seqlen,
    size_t nhead,
    size_t n_chunks) {
#if __CUDA_ARCH__ >= 800
    constexpr int BT = kChunkBT;
    constexpr int kDim = kChunkKDim;
    constexpr int kVDim = kChunkVDim;
    constexpr int kVTile = 32;
    constexpr int kStrideKV = kDim + attention::row_padding;   // 136
    constexpr int kStrideV = kVTile + attention::row_padding;  // 40
    constexpr int kPacks = kDim / (sizeof(uint4) / sizeof(DataT));

    const size_t head = static_cast<size_t>(blockIdx.x);
    const size_t v_base = static_cast<size_t>(blockIdx.y) * kVTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int pair_col = (lane & 3) * 2;
    const int m_base = warp * 16;

    __shared__ __align__(16) DataT wk_smem[BT][kStrideKV];
    __shared__ __align__(16) DataT s_smem[kDim][kStrideV];
    __shared__ __align__(16) DataT delta_smem[BT][kStrideV];
    __shared__ float g_cum_smem[BT];

    float s_acc[2][kVTile / 8][4] = {};
    const size_t head_state_base = head * kDim * kVDim;
    if (initial_state != nullptr) {
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_start = warp * 32 + kt * 16;
            const StateT *s0 = initial_state + head_state_base + (k_start + r0) * kVDim + v_base + pair_col;
            const StateT *s1 = initial_state + head_state_base + (k_start + r1) * kVDim + v_base + pair_col;
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                s_acc[kt][vt][0] = to_float(s0[vt * 8]);
                s_acc[kt][vt][1] = to_float(s0[vt * 8 + 1]);
                s_acc[kt][vt][2] = to_float(s1[vt * 8]);
                s_acc[kt][vt][3] = to_float(s1[vt * 8 + 1]);
            }
        }
    }

    for (size_t c = 0; c < n_chunks; ++c) {
        const size_t t_start = c * BT;
        const int count = static_cast<int>(min(static_cast<size_t>(BT), seqlen - t_start));
        const size_t chunk_mat_base = (head * n_chunks + c) * BT * kDim;

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_start = warp * 32 + kt * 16;
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                *reinterpret_cast<uint32_t *>(&s_smem[k_start + r0][vt * 8 + pair_col]) =
                    pack_pair<DataT>(s_acc[kt][vt][0], s_acc[kt][vt][1]);
                *reinterpret_cast<uint32_t *>(&s_smem[k_start + r1][vt * 8 + pair_col]) =
                    pack_pair<DataT>(s_acc[kt][vt][2], s_acc[kt][vt][3]);
            }
        }
        if (tid < BT) {
            g_cum_smem[tid] = g_cum_in[(head * n_chunks + c) * BT + tid];
        }
        for (int i = tid; i < BT * kPacks; i += 128) {
            const int r = i / kPacks;
            const int col = (i % kPacks) * 8;
            *reinterpret_cast<uint4 *>(&wk_smem[r][col]) =
                *reinterpret_cast<const uint4 *>(w_in + chunk_mat_base + r * kDim + col);
        }
        __syncthreads();

        float ws_acc[kVTile / 8][4] = {};
#pragma unroll
        for (int depth = 0; depth < kDim; depth += 16) {
            const uint4 a = attention::load_a_fragment(&wk_smem[m_base + (lane % 16)][depth + (lane / 16) * 8]);
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                const uint2 b = attention::load_b_fragment<true>(&s_smem[depth + (lane % 16)][vt * 8]);
                attention::mma_tile<DataT>(ws_acc[vt], a, b);
            }
        }

        const int row0 = m_base + r0;
        const int row1 = m_base + r1;
        const DataT *u_ptr0 = u_in + chunk_mat_base + row0 * kDim + v_base + pair_col;
        const DataT *u_ptr1 = u_in + chunk_mat_base + row1 * kDim + v_base + pair_col;
#pragma unroll
        for (int vt = 0; vt < kVTile / 8; ++vt) {
            uint32_t d0 = 0;
            uint32_t d1 = 0;
            if (row0 < count) {
                d0 = pack_pair<DataT>(to_float(u_ptr0[vt * 8]) - ws_acc[vt][0],
                                      to_float(u_ptr0[vt * 8 + 1]) - ws_acc[vt][1]);
            }
            if (row1 < count) {
                d1 = pack_pair<DataT>(to_float(u_ptr1[vt * 8]) - ws_acc[vt][2],
                                      to_float(u_ptr1[vt * 8 + 1]) - ws_acc[vt][3]);
            }
            *reinterpret_cast<uint32_t *>(&delta_smem[row0][vt * 8 + pair_col]) = d0;
            *reinterpret_cast<uint32_t *>(&delta_smem[row1][vt * 8 + pair_col]) = d1;
        }
        __syncthreads();

        for (int i = tid; i < BT * kPacks; i += 128) {
            const int r = i / kPacks;
            const int col = (i % kPacks) * 8;
            uint4 pack{};
            if (r < count) {
                pack = *reinterpret_cast<const uint4 *>(k + ((t_start + r) * nhead + head) * kDim + col);
            }
            *reinterpret_cast<uint4 *>(&wk_smem[r][col]) = pack;
        }
        uint4 q_frag[kDim / 16] = {};
#pragma unroll
        for (int depth = 0; depth < kDim / 16; ++depth) {
            const int col = depth * 16 + pair_col;
            if (row0 < count) {
                const DataT *src = q + ((t_start + row0) * nhead + head) * kDim + col;
                q_frag[depth].x = *reinterpret_cast<const uint32_t *>(src);
                q_frag[depth].z = *reinterpret_cast<const uint32_t *>(src + 8);
            }
            if (row1 < count) {
                const DataT *src = q + ((t_start + row1) * nhead + head) * kDim + col;
                q_frag[depth].y = *reinterpret_cast<const uint32_t *>(src);
                q_frag[depth].w = *reinterpret_cast<const uint32_t *>(src + 8);
            }
        }
        __syncthreads();

        float o_acc[kVTile / 8][4] = {};
#pragma unroll
        for (int depth = 0; depth < kDim / 16; ++depth) {
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                const uint2 b = attention::load_b_fragment<true>(&s_smem[depth * 16 + (lane % 16)][vt * 8]);
                attention::mma_tile<DataT>(o_acc[vt], q_frag[depth], b);
            }
        }
        const float g_exp0 = (row0 < count) ? expf(g_cum_smem[row0]) : 0.0f;
        const float g_exp1 = (row1 < count) ? expf(g_cum_smem[row1]) : 0.0f;
#pragma unroll
        for (int vt = 0; vt < kVTile / 8; ++vt) {
            o_acc[vt][0] *= g_exp0;
            o_acc[vt][1] *= g_exp0;
            o_acc[vt][2] *= g_exp1;
            o_acc[vt][3] *= g_exp1;
        }

        float p_scores[BT / 8][4] = {};
#pragma unroll
        for (int depth = 0; depth < kDim / 16; ++depth) {
#pragma unroll
            for (int nt = 0; nt < BT / 8; ++nt) {
                const uint2 b = attention::load_b_fragment<false>(
                    &wk_smem[nt * 8 + (lane % 8)][depth * 16 + ((lane / 8) % 2) * 8]);
                attention::mma_tile<DataT>(p_scores[nt], q_frag[depth], b);
            }
        }
        const float g_q0 = (row0 < count) ? g_cum_smem[row0] : 0.0f;
        const float g_q1 = (row1 < count) ? g_cum_smem[row1] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < BT / 8; ++nt) {
            const int c0 = nt * 8 + pair_col;
            const int c1 = c0 + 1;
            p_scores[nt][0] = (row0 < count && c0 <= row0) ? p_scores[nt][0] * expf(g_q0 - g_cum_smem[c0]) : 0.0f;
            p_scores[nt][1] = (row0 < count && c1 <= row0) ? p_scores[nt][1] * expf(g_q0 - g_cum_smem[c1]) : 0.0f;
            p_scores[nt][2] = (row1 < count && c0 <= row1) ? p_scores[nt][2] * expf(g_q1 - g_cum_smem[c0]) : 0.0f;
            p_scores[nt][3] = (row1 < count && c1 <= row1) ? p_scores[nt][3] * expf(g_q1 - g_cum_smem[c1]) : 0.0f;
        }

#pragma unroll
        for (int key = 0; key < BT; key += 16) {
            const auto &lo = p_scores[key / 8];
            const auto &hi = p_scores[key / 8 + 1];
            const uint4 p = make_uint4(pack_pair<DataT>(lo[0], lo[1]), pack_pair<DataT>(lo[2], lo[3]),
                                       pack_pair<DataT>(hi[0], hi[1]), pack_pair<DataT>(hi[2], hi[3]));
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                const uint2 b = attention::load_b_fragment<true>(&delta_smem[key + (lane % 16)][vt * 8]);
                attention::mma_tile<DataT>(o_acc[vt], p, b);
            }
        }

        if (row0 < count) {
            DataT *dst0 = out + ((t_start + row0) * nhead + head) * kVDim + v_base + pair_col;
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                *reinterpret_cast<uint32_t *>(dst0 + vt * 8) = pack_pair<DataT>(o_acc[vt][0], o_acc[vt][1]);
            }
        }
        if (row1 < count) {
            DataT *dst1 = out + ((t_start + row1) * nhead + head) * kVDim + v_base + pair_col;
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                *reinterpret_cast<uint32_t *>(dst1 + vt * 8) = pack_pair<DataT>(o_acc[vt][2], o_acc[vt][3]);
            }
        }
        const float g_last = g_cum_smem[count - 1];
        const float chunk_decay = expf(g_last);
        const float decay_val = (tid < count) ? expf(g_last - g_cum_smem[tid]) : 0.0f;
        __syncthreads();

        if (tid < BT) {
            g_cum_smem[tid] = decay_val;
        }
        __syncthreads();

        for (int i = tid; i < BT * kPacks; i += 128) {
            const int r = i / kPacks;
            const int col = (i % kPacks) * 8;
            if (r < count) {
                const float decay = g_cum_smem[r];
                uint4 pack = *reinterpret_cast<const uint4 *>(&wk_smem[r][col]);
                DataT *elems = reinterpret_cast<DataT *>(&pack);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    elems[j] = from_float<DataT>(to_float(elems[j]) * decay);
                }
                *reinterpret_cast<uint4 *>(&wk_smem[r][col]) = pack;
            } else {
                *reinterpret_cast<uint4 *>(&wk_smem[r][col]) = uint4{};
            }
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                s_acc[kt][vt][0] *= chunk_decay;
                s_acc[kt][vt][1] *= chunk_decay;
                s_acc[kt][vt][2] *= chunk_decay;
                s_acc[kt][vt][3] *= chunk_decay;
            }
        }

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_row = warp * 32 + kt * 16;
#pragma unroll
            for (int depth = 0; depth < BT; depth += 16) {
                const uint4 a = load_a_fragment_trans(
                    &wk_smem[depth + (lane / 16) * 8 + (lane % 8)][k_row + ((lane / 8) % 2) * 8]);
#pragma unroll
                for (int vt = 0; vt < kVTile / 8; ++vt) {
                    const uint2 b = attention::load_b_fragment<true>(&delta_smem[depth + (lane % 16)][vt * 8]);
                    attention::mma_tile<DataT>(s_acc[kt][vt], a, b);
                }
            }
        }
        if (c + 1 < n_chunks) {
            __syncthreads();
        }
    }

    if (final_state != nullptr) {
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_start = warp * 32 + kt * 16;
            StateT *d0 = final_state + head_state_base + (k_start + r0) * kVDim + v_base + pair_col;
            StateT *d1 = final_state + head_state_base + (k_start + r1) * kVDim + v_base + pair_col;
#pragma unroll
            for (int vt = 0; vt < kVTile / 8; ++vt) {
                d0[vt * 8] = from_float<StateT>(s_acc[kt][vt][0]);
                d0[vt * 8 + 1] = from_float<StateT>(s_acc[kt][vt][1]);
                d1[vt * 8] = from_float<StateT>(s_acc[kt][vt][2]);
                d1[vt * 8 + 1] = from_float<StateT>(s_acc[kt][vt][3]);
            }
        }
    }
#endif
}

template <typename DataT, typename StateT>
void launch_linear_attention(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const std::byte *g,
    const std::byte *beta,
    const std::byte *initial_state,
    std::byte *final_state,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    size_t seqlen,
    size_t nhead,
    size_t kdim,
    size_t vdim,
    wginferStream_t stream) {
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if constexpr (!std::is_same_v<DataT, float> && std::is_same_v<StateT, float>) {
        const auto align_qkv = reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(q) |
                               reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v);
        if (seqlen >= static_cast<size_t>(kChunkBT) && kdim == kChunkKDim && vdim == kChunkVDim &&
            attention::has_tensor_cores() && (align_qkv % alignof(uint4) == 0)) {
            const size_t n_chunks = CEIL(seqlen, static_cast<size_t>(kChunkBT));
            const size_t mat_bytes = nhead * n_chunks * kChunkBT * kChunkKDim * sizeof(DataT);
            const size_t g_bytes = nhead * n_chunks * kChunkBT * sizeof(float);
            static thread_local wginfer::TensorBuffer chunk_workspace;
            auto scratch = chunk_workspace.get(
                {2 * mat_bytes + g_bytes},
                WGINFER_DTYPE_BYTE,
                WGINFER_DEVICE_NVIDIA,
                wginfer::core::context().runtime().deviceId());
            std::byte *ws = scratch->data();
            auto *w_buf = reinterpret_cast<DataT *>(ws);
            auto *u_buf = reinterpret_cast<DataT *>(ws + mat_bytes);
            auto *g_cum_buf = reinterpret_cast<float *>(ws + 2 * mat_bytes);

            gdn_chunk_prepare_wu_kernel<DataT><<<dim3(static_cast<unsigned int>(n_chunks), static_cast<unsigned int>(nhead)), 128, 0, cuda_stream>>>(
                w_buf,
                u_buf,
                g_cum_buf,
                reinterpret_cast<const DataT *>(k),
                reinterpret_cast<const DataT *>(v),
                g,
                beta,
                g_dtype,
                beta_dtype,
                seqlen,
                nhead);
            CUDA_CHECK(cudaGetLastError());

            constexpr unsigned int kVBlocks = kChunkVDim / 32;
            gdn_chunk_recurrence_kernel<DataT, StateT><<<dim3(static_cast<unsigned int>(nhead), kVBlocks), 128, 0, cuda_stream>>>(
                reinterpret_cast<DataT *>(out),
                reinterpret_cast<const DataT *>(q),
                reinterpret_cast<const DataT *>(k),
                w_buf,
                u_buf,
                g_cum_buf,
                reinterpret_cast<const StateT *>(initial_state),
                reinterpret_cast<StateT *>(final_state),
                seqlen,
                nhead,
                n_chunks);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (kdim == 128) {
        const dim3 grid(static_cast<unsigned int>(nhead), static_cast<unsigned int>(CEIL(vdim, static_cast<size_t>(16))));
        linear_attention_warp_k128_kernel<DataT, StateT><<<grid, 64, 0, cuda_stream>>>(
            reinterpret_cast<DataT *>(out),
            reinterpret_cast<const DataT *>(q),
            reinterpret_cast<const DataT *>(k),
            reinterpret_cast<const DataT *>(v),
            g,
            beta,
            g_dtype,
            beta_dtype,
            reinterpret_cast<const StateT *>(initial_state),
            reinterpret_cast<StateT *>(final_state),
            seqlen,
            nhead,
            vdim);
    } else {
        ASSERT(kdim <= 4096, "linear_attention_nvidia: kdim exceeds shared memory capacity");
        const dim3 grid(static_cast<unsigned int>(nhead), static_cast<unsigned int>(vdim));
        const size_t smem_bytes = kdim * sizeof(float);
        linear_attention_general_kernel<DataT, StateT><<<grid, 128, smem_bytes, cuda_stream>>>(
            reinterpret_cast<DataT *>(out),
            reinterpret_cast<const DataT *>(q),
            reinterpret_cast<const DataT *>(k),
            reinterpret_cast<const DataT *>(v),
            g,
            beta,
            g_dtype,
            beta_dtype,
            reinterpret_cast<const StateT *>(initial_state),
            reinterpret_cast<StateT *>(final_state),
            seqlen,
            nhead,
            kdim,
            vdim);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename DataT>
void dispatch_state_dtype(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const std::byte *g,
    const std::byte *beta,
    const std::byte *initial_state,
    std::byte *final_state,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    wginferDataType_t state_dtype,
    size_t seqlen,
    size_t nhead,
    size_t kdim,
    size_t vdim,
    wginferStream_t stream) {
    switch (state_dtype) {
    case WGINFER_DTYPE_F32:
        return launch_linear_attention<DataT, float>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, seqlen, nhead, kdim, vdim, stream);
    case WGINFER_DTYPE_F16:
        return launch_linear_attention<DataT, half>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, seqlen, nhead, kdim, vdim, stream);
    case WGINFER_DTYPE_BF16:
        return launch_linear_attention<DataT, __nv_bfloat16>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, seqlen, nhead, kdim, vdim, stream);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(state_dtype);
    }
}

} // namespace

namespace wginfer::ops::nvidia {

void linear_attention(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const std::byte *g,
    const std::byte *beta,
    const std::byte *initial_state,
    std::byte *final_state,
    wginferDataType_t data_dtype,
    wginferDataType_t g_dtype,
    wginferDataType_t beta_dtype,
    wginferDataType_t state_dtype,
    size_t seqlen,
    size_t nhead,
    size_t kdim,
    size_t vdim,
    wginferStream_t stream) {
    if (seqlen == 0 || nhead == 0 || kdim == 0 || vdim == 0) {
        return;
    }

    switch (data_dtype) {
    case WGINFER_DTYPE_F32:
        return dispatch_state_dtype<float>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, state_dtype, seqlen, nhead, kdim, vdim, stream);
    case WGINFER_DTYPE_F16:
        return dispatch_state_dtype<half>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, state_dtype, seqlen, nhead, kdim, vdim, stream);
    case WGINFER_DTYPE_BF16:
        return dispatch_state_dtype<__nv_bfloat16>(out, q, k, v, g, beta, initial_state, final_state, g_dtype, beta_dtype, state_dtype, seqlen, nhead, kdim, vdim, stream);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(data_dtype);
    }
}

} // namespace wginfer::ops::nvidia
