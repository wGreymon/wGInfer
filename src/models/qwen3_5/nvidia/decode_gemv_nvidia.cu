#include "qwen3_5_ops_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/cuda_reduce.cuh"
#include "../../../utils/gpu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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
                    if (wginfer::cuda::is_better(v, idx, local_best_val, local_best_idx)) {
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
                    if (wginfer::cuda::is_better(v, idx, local_best_val, local_best_idx)) {
                        local_best_val = v;
                        local_best_idx = idx;
                    }
                }
            }
        }
    }

    float block_val = -INFINITY;
    int64_t block_idx = -1;
    wginfer::cuda::block_argmax_reduce<BLOCK_THREADS>(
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
            if (wginfer::cuda::is_better(v, idx, final_best_val, final_best_idx)) {
                final_best_val = v;
                final_best_idx = idx;
            }
        }
        float out_v = -INFINITY;
        int64_t out_i = -1;
        wginfer::cuda::block_argmax_reduce<BLOCK_THREADS>(final_best_val, final_best_idx, out_v, out_i);
        if (tid == 0) {
            *max_idx_out = out_i;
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
