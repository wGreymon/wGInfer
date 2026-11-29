#include "self_attention_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cstddef>
#include <type_traits>

namespace {

constexpr int softmax_group = 8;

__device__ float update_softmax(float *scores, int count, float &row_max, float &row_sum) {
    float next_max = row_max;
    for (int i = 0; i < count; ++i) {
        next_max = fmaxf(next_max, scores[i]);
    }
    if (!isfinite(next_max)) {
        return -1.0f;
    }

    const float alpha = (row_sum == 0.0f) ? 0.0f : expf(row_max - next_max);
    float group_sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - next_max);
        group_sum += scores[i];
    }
    row_max = next_max;
    row_sum = alpha * row_sum + group_sum;
    return alpha;
}

constexpr size_t shared_bytes(int q_rows, int kv_rows, size_t d, size_t dv) {
    return sizeof(float) * ((q_rows + kv_rows) * (d + dv) + q_rows * kv_rows +
                            q_rows * (kv_rows / softmax_group + 1));
}

template <typename T, int BLOCK_Q, int BLOCK_KV, bool PAGED>
__global__ void flash_attention_kernel(T *__restrict__ out,
                                       const T *__restrict__ q,
                                       const T *__restrict__ k,
                                       const T *__restrict__ v,
                                       size_t seqlen,
                                       size_t nhead,
                                       size_t nkvhead,
                                       size_t d,
                                       size_t dv,
                                       size_t total_len,
                                       float scale, const int32_t *page_ids, size_t page_size) {
    const size_t qh = static_cast<size_t>(blockIdx.y);
    const size_t q_block_idx = static_cast<size_t>(blockIdx.x);
    if (qh >= nhead) {
        return;
    }

    const size_t q_start = q_block_idx * BLOCK_Q;
    if (q_start >= seqlen) {
        return;
    }

    const size_t q_end = min(q_start + static_cast<size_t>(BLOCK_Q), seqlen);
    const size_t q_block_len = q_end - q_start;
    const size_t kv_head = qh * nkvhead / nhead;     // GQA映射
    // The last query in this block still has seqlen - q_end positions to its right.
    const size_t kv_limit = total_len - min(total_len, seqlen - q_end);

    extern __shared__ float smem[];
    size_t offset = 0;

    // Store Q and K by feature so neighboring scores read neighboring rows at each depth.
    float *q_shared = smem + offset;
    offset += BLOCK_Q * d;

    float *k_shared = smem + offset;
    offset += BLOCK_KV * d;

    float *v_shared = smem + offset;
    offset += BLOCK_KV * dv;

    float *s_shared = smem + offset;
    offset += BLOCK_Q * BLOCK_KV;

    float *o_shared = smem + offset;
    offset += BLOCK_Q * dv;

    static_assert(BLOCK_KV % softmax_group == 0);
    float *rescale_shared = smem + offset;
    offset += BLOCK_Q * (BLOCK_KV / softmax_group);

    float *l_shared = smem + offset;

    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    // One thread owns each row's softmax across KV tiles.
    const size_t row = static_cast<size_t>(tid);
    float row_max = -INFINITY;
    if (row < q_block_len) {
        l_shared[row] = 0.0f;
    }
    for (size_t idx = static_cast<size_t>(tid); idx < q_block_len * dv; idx += static_cast<size_t>(num_threads)) {
        o_shared[idx] = 0.0f;
    }
    __syncthreads();

    for (size_t idx = static_cast<size_t>(tid); idx < q_block_len * d; idx += static_cast<size_t>(num_threads)) {
        const size_t q_idx = idx / d;
        const size_t d_idx = idx % d;
        const T *q_row = q + ((q_start + q_idx) * nhead + qh) * d;
        q_shared[d_idx * BLOCK_Q + q_idx] = to_float(q_row[d_idx]);
    }
    __syncthreads();

    auto physical_row = [&](size_t logical) -> size_t {
        if constexpr (PAGED) {
            // Power-of-two pages avoid a 64-bit division for each K/V address.
            const size_t page = (page_size & (page_size - 1)) == 0
                ? logical >> (__ffsll(page_size) - 1) : logical / page_size;
            return static_cast<size_t>(page_ids[page]) * page_size + (logical - page * page_size);
        }
        return logical;
    };

    for (size_t kv_start = 0; kv_start < kv_limit; kv_start += BLOCK_KV) {
        const size_t keys_left = kv_limit - kv_start;
        const size_t kv_block_len = min(static_cast<size_t>(BLOCK_KV), keys_left);
        // The causal boundary advances by one key for each query row.
        const ptrdiff_t first_row_keys =
            static_cast<ptrdiff_t>(keys_left) - static_cast<ptrdiff_t>(q_block_len - 1);

        for (size_t idx = static_cast<size_t>(tid); idx < kv_block_len * d; idx += static_cast<size_t>(num_threads)) {
            const size_t kv_idx = idx / d;
            const size_t d_idx = idx % d;
            const T *k_row = k + (physical_row(kv_start + kv_idx) * nkvhead + kv_head) * d;
            k_shared[d_idx * BLOCK_KV + kv_idx] = to_float(k_row[d_idx]);
        }
        for (size_t idx = static_cast<size_t>(tid); idx < kv_block_len * dv; idx += static_cast<size_t>(num_threads)) {
            const size_t kv_idx = idx / dv;
            const size_t d_idx = idx % dv;
            const T *v_row = v + (physical_row(kv_start + kv_idx) * nkvhead + kv_head) * dv;
            v_shared[kv_idx * dv + d_idx] = to_float(v_row[d_idx]);
        }
        __syncthreads();

        for (size_t score_idx = static_cast<size_t>(tid); score_idx < q_block_len * BLOCK_KV; score_idx += num_threads) {
            const size_t q_idx = score_idx / BLOCK_KV;
            const size_t kv_idx = score_idx % BLOCK_KV;
            // The right-aligned mask also excludes unused columns in a partial KV tile.
            if (static_cast<ptrdiff_t>(kv_idx) >= first_row_keys + static_cast<ptrdiff_t>(q_idx)) {
                s_shared[score_idx] = -INFINITY;
                continue;
            }

            float dot = 0.0f;
#pragma unroll 8
            for (size_t kd = 0; kd < d; ++kd) {
                dot += q_shared[kd * BLOCK_Q + q_idx] * k_shared[kd * BLOCK_KV + kv_idx];
            }
            s_shared[score_idx] = dot * scale;
        }
        __syncthreads();

        if (row < q_block_len) {
            float row_sum = l_shared[row];
            // Keep FP32 merges in groups of eight, independent of the staging tile.
            for (int first = 0; first < BLOCK_KV; first += softmax_group) {
                const int count = min(softmax_group, static_cast<int>(kv_block_len) - first);
                if (count <= 0) {
                    break;
                }
                float *scores = s_shared + row * BLOCK_KV + first;
                rescale_shared[(first / softmax_group) * BLOCK_Q + row] =
                    update_softmax(scores, count, row_max, row_sum);
            }
            l_shared[row] = row_sum;
        }
        __syncthreads();

        // Adjacent threads accumulate adjacent value columns in the same key order.
        for (size_t idx = static_cast<size_t>(tid); idx < q_block_len * dv; idx += num_threads) {
            const size_t q_idx = idx / dv;
            const size_t vd = idx % dv;
            const ptrdiff_t row_keys = min(first_row_keys + static_cast<ptrdiff_t>(q_idx),
                                           static_cast<ptrdiff_t>(kv_block_len));
            float acc = o_shared[idx];
            for (int first = 0; first < row_keys; first += softmax_group) {
                const float alpha = rescale_shared[(first / softmax_group) * BLOCK_Q + q_idx];
                if (alpha < 0.0f) {
                    continue;
                }
                acc *= alpha;
                const int end = min(first + softmax_group, static_cast<int>(row_keys));
                for (int kv_idx = first; kv_idx < end; ++kv_idx) {
                    acc += s_shared[q_idx * BLOCK_KV + kv_idx] * v_shared[kv_idx * dv + vd];
                }
            }
            o_shared[idx] = acc;
        }
        __syncthreads();
    }

    for (size_t idx = static_cast<size_t>(tid); idx < q_block_len * dv; idx += static_cast<size_t>(num_threads)) {
        const size_t q_idx = idx / dv;
        const size_t d_idx = idx % dv;
        const float l = l_shared[q_idx];
        const float out_val = (l > 0.0f) ? (o_shared[idx] / l) : 0.0f;
        T *out_row = out + ((q_start + q_idx) * nhead + qh) * dv;
        out_row[d_idx] = from_float<T>(out_val);
    }
}

} // namespace

namespace wginfer::ops::nvidia {

template <typename T, bool PAGED>
static void launch_flash_attention(std::byte *attn_val,
                                   const std::byte *q,
                                   const std::byte *k,
                                   const std::byte *v,
                                   size_t seqlen,
                                   size_t nhead,
                                   size_t nkvhead,
                                   size_t d,
                                   size_t dv,
                                   size_t total_len,
                                   float scale, const int32_t *page_ids, size_t page_size) {
    // Wide heads may only fit the smaller tile in the default dynamic shared-memory budget.
    constexpr size_t shared_limit = 48 * 1024;
    const size_t large_bytes = shared_bytes(16, 16, d, dv);
    const bool large_tile = large_bytes <= shared_limit;
    const int block_q = large_tile ? 16 : 4;
    const int block_size = (d >= 128 || dv >= 128) ? 512 : 256;
    const dim3 grid_dim(CEIL(seqlen, static_cast<size_t>(block_q)), nhead, 1);
    const size_t smem_bytes = large_tile ? large_bytes : shared_bytes(4, 8, d, dv);
    auto kernel = large_tile ? flash_attention_kernel<T, 16, 16, PAGED> : flash_attention_kernel<T, 4, 8, PAGED>;

    kernel<<<grid_dim, block_size, smem_bytes>>>(
        reinterpret_cast<T *>(attn_val),
        reinterpret_cast<const T *>(q),
        reinterpret_cast<const T *>(k),
        reinterpret_cast<const T *>(v),
        seqlen,
        nhead,
        nkvhead,
        d,
        dv,
        total_len,
        scale, page_ids, page_size);
}

void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    wginferDataType_t type,
                    size_t seqlen,
                    size_t nhead,
                    size_t nkvhead,
                    size_t d,
                    size_t dv,
                    size_t total_len,
                    float scale, const int32_t *page_ids, size_t page_size) {
    if (seqlen == 0 || nhead == 0 || nkvhead == 0 || d == 0 || dv == 0 || total_len == 0) {
        return;
    }

    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        if (page_ids) {
            launch_flash_attention<T, true>(attn_val, q, k, v, seqlen, nhead, nkvhead, d, dv, total_len,
                                            scale, page_ids, page_size);
        } else {
            launch_flash_attention<T, false>(attn_val, q, k, v, seqlen, nhead, nkvhead, d, dv, total_len,
                                             scale, nullptr, 0);
        }
    };
    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
