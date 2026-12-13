#include "linear_attention_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cmath>

namespace {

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
