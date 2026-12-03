#include "self_attention_nvidia.cuh"

#include "../../../tensor/tensor.hpp"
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

template <bool PAGED>
__device__ size_t physical_row(size_t logical, const int32_t *page_ids, size_t page_size) {
    if constexpr (PAGED) {
        // Power-of-two pages avoid a 64-bit division for each K/V address.
        const size_t page = (page_size & (page_size - 1)) == 0
            ? logical >> (__ffsll(page_size) - 1) : logical / page_size;
        return static_cast<size_t>(page_ids[page]) * page_size + (logical - page * page_size);
    }
    return logical;
}

constexpr int decode_keys_per_tile = 64;
constexpr int decode_threads = 128;

__device__ float warp_sum(float value) {
    for (int delta = 16; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffff, value, delta);
    }
    return value;
}

// One block computes the softmax statistics and weighted V for one head and KV tile.
template <typename T, bool PAGED>
__global__ void decode_attention_tiles(float *partials, const T *q, const T *k, const T *v,
                                       size_t kv_heads, size_t d, size_t dv, size_t total_len,
                                       float scale, const int32_t *page_ids, size_t page_size) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const size_t head = blockIdx.y;
    const size_t kv_head = head * kv_heads / gridDim.y;
    const size_t first = static_cast<size_t>(blockIdx.x) * decode_keys_per_tile;
    const int count = static_cast<int>(min(total_len - first, static_cast<size_t>(decode_keys_per_tile)));
    __shared__ size_t rows[decode_keys_per_tile];
    __shared__ float scores[decode_keys_per_tile];
    __shared__ float tile_max, tile_sum;

    if (tid < count) {
        rows[tid] = physical_row<PAGED>(first + tid, page_ids, page_size) * kv_heads + kv_head;
    }
    __syncthreads();
    for (int key = warp; key < count; key += decode_threads / 32) {
        float dot = 0.0f;
        for (size_t col = lane; col < d; col += 32) {
            dot += to_float(q[head * d + col]) * to_float(k[rows[key] * d + col]);
        }
        dot = warp_sum(dot);
        if (lane == 0) scores[key] = dot * scale;
    }
    __syncthreads();

    if (warp == 0) {
        float maximum = -INFINITY;
        for (int key = lane; key < count; key += 32) maximum = fmaxf(maximum, scores[key]);
        for (int delta = 16; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
        }
        float sum = 0.0f;
        for (int key = lane; key < count; key += 32) {
            scores[key] = isfinite(maximum) ? expf(scores[key] - maximum) : 0.0f;
            sum += scores[key];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            tile_max = maximum;
            tile_sum = sum;
        }
    }
    __syncthreads();
    float *partial = partials + (head * gridDim.x + blockIdx.x) * (dv + 2);
    for (size_t col = tid; col < dv; col += decode_threads) {
        float value = 0.0f;
        for (int key = 0; key < count; ++key) {
            value += scores[key] * to_float(v[rows[key] * dv + col]);
        }
        partial[col] = value;
    }
    if (tid == 0) {
        partial[dv] = tile_max;
        partial[dv + 1] = tile_sum;
    }
}

constexpr int decode_heads_per_block = 2;

template <typename T>
struct alignas(16) DecodePack {
    T values[16 / sizeof(T)];
};

// A block scores one KV tile for two query heads sharing a KV head.
template <typename T, int WIDTH, bool PAGED>
__global__ void grouped_decode_attention_tiles(float *partials, const T *q, const T *k, const T *v,
                                               size_t kv_heads, size_t heads_per_kv, size_t total_len,
                                               float scale, const int32_t *page_ids, size_t page_size) {
    constexpr int heads_per_block = decode_heads_per_block;
    constexpr int columns = WIDTH / 32;
    constexpr int warps = decode_threads / 32;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const size_t kv_head = blockIdx.y % kv_heads;
    const size_t group_offset = (blockIdx.y / kv_heads) * heads_per_block;
    const int heads = static_cast<int>(min(static_cast<size_t>(heads_per_block), heads_per_kv - group_offset));
    const size_t first_head = kv_head * heads_per_kv + group_offset;
    const size_t first_key = static_cast<size_t>(blockIdx.x) * decode_keys_per_tile;
    const int count = static_cast<int>(min(total_len - first_key, static_cast<size_t>(decode_keys_per_tile)));
    __shared__ size_t rows[decode_keys_per_tile];
    __shared__ float scores[heads_per_block][decode_keys_per_tile];
    __shared__ float sums[heads_per_block];
    __shared__ float maxima[heads_per_block];
    __shared__ float numerators[warps][heads_per_block][WIDTH];

    if (threadIdx.x < count) {
        rows[threadIdx.x] = physical_row<PAGED>(first_key + threadIdx.x, page_ids, page_size) * kv_heads + kv_head;
    }
    __syncthreads();
    // A lane loads a contiguous 16-byte piece of a key. A subgroup computes one QK score.
    using Pack = DecodePack<T>;
    constexpr int elements = sizeof(Pack) / sizeof(T);
    constexpr int lanes_per_key = WIDTH / elements;
    constexpr int keys_per_round = decode_threads / lanes_per_key;
    const int pack_col = lane % lanes_per_key;
    // A partial tile can leave neighboring subgroups idle during the shuffle.
    const unsigned subgroup_mask = (0xffffffffu >> (32 - lanes_per_key)) << (lane - pack_col);
    const auto *query_packs = reinterpret_cast<const Pack *>(q);
    const auto *key_packs = reinterpret_cast<const Pack *>(k);
    float query[heads_per_block][elements] = {};
#pragma unroll
    for (int h = 0; h < heads_per_block; ++h) {
        if (h < heads) {
            const Pack pack = query_packs[(first_head + h) * lanes_per_key + pack_col];
#pragma unroll
            for (int c = 0; c < elements; ++c) query[h][c] = to_float(pack.values[c]);
        }
    }
    for (int key = threadIdx.x / lanes_per_key; key < count; key += keys_per_round) {
        const Pack pack = key_packs[rows[key] * lanes_per_key + pack_col];
        float dots[heads_per_block] = {};
#pragma unroll
        for (int c = 0; c < elements; ++c) {
            const float kval = to_float(pack.values[c]);
#pragma unroll
            for (int h = 0; h < heads_per_block; ++h) dots[h] += query[h][c] * kval;
        }
#pragma unroll
        for (int h = 0; h < heads_per_block; ++h) {
            if (h < heads) {
                float dot = dots[h];
                for (int delta = lanes_per_key / 2; delta > 0; delta /= 2) {
                    dot += __shfl_down_sync(subgroup_mask, dot, delta, lanes_per_key);
                }
                if (pack_col == 0) scores[h][key] = dot * scale;
            }
        }
    }
    __syncthreads();
    // One warp normalizes all 64 scores for one head.
    if (warp < heads) {
        const int h = warp;
        const float a = lane < count ? scores[h][lane] : -INFINITY;
        const float b = lane + 32 < count ? scores[h][lane + 32] : -INFINITY;
        float maximum = fmaxf(a, b);
        for (int delta = 16; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
        }
        const float wa = isfinite(maximum) ? expf(a - maximum) : 0.0f;
        const float wb = isfinite(maximum) ? expf(b - maximum) : 0.0f;
        scores[h][lane] = wa;
        scores[h][lane + 32] = wb;
        const float sum = warp_sum(wa + wb);
        if (lane == 0) {
            sums[h] = sum;
            maxima[h] = maximum;
        }
    }
    __syncthreads();
    // Warps accumulate disjoint keys, reusing each V element across both heads.
    float accum[heads_per_block][columns] = {};
    for (int key = warp; key < count; key += warps) {
#pragma unroll
        for (int c = 0; c < columns; ++c) {
            const float value = to_float(v[rows[key] * WIDTH + c * 32 + lane]);
#pragma unroll
            for (int h = 0; h < heads_per_block; ++h) {
                if (h < heads) accum[h][c] += scores[h][key] * value;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < heads_per_block; ++h) {
        if (h < heads) {
#pragma unroll
            for (int c = 0; c < columns; ++c) numerators[warp][h][c * 32 + lane] = accum[h][c];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < heads * WIDTH; i += decode_threads) {
        const int h = i / WIDTH;
        const int col = i % WIDTH;
        float *partial = partials + ((first_head + h) * gridDim.x + blockIdx.x) * (WIDTH + 2);
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) value += numerators[w][h][col];
        partial[col] = value;
        if (col == 0) {
            partial[WIDTH] = maxima[h];
            partial[WIDTH + 1] = sums[h];
        }
    }
}

template <typename T>
__global__ void merge_decode_attention(T *out, const float *partials, size_t tiles, size_t dv) {
    const size_t head = blockIdx.x;
    const float *first = partials + head * tiles * (dv + 2);
    __shared__ float factors[decode_threads];
    __shared__ float maximum, sum;
    // Rescale each tile's numerator and denominator to the same softmax maximum.
    if (threadIdx.x == 0) {
        maximum = -INFINITY;
        sum = 0.0f;
        for (size_t tile = 0; tile < tiles; ++tile) {
            const float *partial = first + tile * (dv + 2);
            if (partial[dv + 1] > 0.0f) maximum = fmaxf(maximum, partial[dv]);
        }
    }
    __syncthreads();
    const size_t col = blockIdx.y * blockDim.x + threadIdx.x;
    float value = 0.0f;
    for (size_t start = 0; start < tiles; start += decode_threads) {
        const size_t count = min(tiles - start, static_cast<size_t>(decode_threads));
        if (threadIdx.x < count) {
            const float *partial = first + (start + threadIdx.x) * (dv + 2);
            factors[threadIdx.x] = partial[dv + 1] > 0.0f ? expf(partial[dv] - maximum) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (size_t i = 0; i < count; ++i) sum += factors[i] * first[(start + i) * (dv + 2) + dv + 1];
        }
        if (col < dv) {
            for (size_t i = 0; i < count; ++i) value += factors[i] * first[(start + i) * (dv + 2) + col];
        }
        __syncthreads();
    }
    if (col < dv) out[head * dv + col] = from_float<T>(sum > 0.0f ? value / sum : 0.0f);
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

    for (size_t kv_start = 0; kv_start < kv_limit; kv_start += BLOCK_KV) {
        const size_t keys_left = kv_limit - kv_start;
        const size_t kv_block_len = min(static_cast<size_t>(BLOCK_KV), keys_left);
        // The causal boundary advances by one key for each query row.
        const ptrdiff_t first_row_keys =
            static_cast<ptrdiff_t>(keys_left) - static_cast<ptrdiff_t>(q_block_len - 1);

        for (size_t idx = static_cast<size_t>(tid); idx < kv_block_len * d; idx += static_cast<size_t>(num_threads)) {
            const size_t kv_idx = idx / d;
            const size_t d_idx = idx % d;
            const T *k_row = k + (physical_row<PAGED>(kv_start + kv_idx, page_ids, page_size) * nkvhead + kv_head) * d;
            k_shared[d_idx * BLOCK_KV + kv_idx] = to_float(k_row[d_idx]);
        }
        for (size_t idx = static_cast<size_t>(tid); idx < kv_block_len * dv; idx += static_cast<size_t>(num_threads)) {
            const size_t kv_idx = idx / dv;
            const size_t d_idx = idx % dv;
            const T *v_row = v + (physical_row<PAGED>(kv_start + kv_idx, page_ids, page_size) * nkvhead + kv_head) * dv;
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

static float *decode_partials(size_t heads, size_t tiles, size_t dv) {
    // Both stages run on the default stream. Each host thread owns its scratch.
    static thread_local TensorBuffer workspace;
    auto scratch = workspace.get({heads, tiles, dv + 2}, WGINFER_DTYPE_F32,
                                 WGINFER_DEVICE_NVIDIA, core::context().runtime().deviceId());
    return reinterpret_cast<float *>(scratch->data());
}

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
    if (seqlen == 1 && total_len >= 256) {
        const size_t tiles = CEIL(total_len, static_cast<size_t>(decode_keys_per_tile));
        auto *partials = decode_partials(nhead, tiles, dv);
        const T *query = reinterpret_cast<const T *>(q);
        const T *keys = reinterpret_cast<const T *>(k);
        const T *values = reinterpret_cast<const T *>(v);
        const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k);
        if (nhead > nkvhead && d == dv && (d == 64 || d == 128) && addresses % alignof(DecodePack<T>) == 0) {
            const size_t heads_per_kv = nhead / nkvhead;
            const dim3 grid(tiles, nkvhead * CEIL(heads_per_kv, decode_heads_per_block));
            auto kernel = d == 64 ? grouped_decode_attention_tiles<T, 64, PAGED> : grouped_decode_attention_tiles<T, 128, PAGED>;
            kernel<<<grid, decode_threads>>>(partials, query, keys, values, nkvhead, heads_per_kv,
                                             total_len, scale, page_ids, page_size);
        } else {
            decode_attention_tiles<T, PAGED><<<dim3(tiles, nhead), decode_threads>>>(
                partials, query, keys, values, nkvhead, d, dv, total_len, scale, page_ids, page_size);
        }
        CUDA_CHECK(cudaGetLastError());
        merge_decode_attention<<<dim3(nhead, CEIL(dv, static_cast<size_t>(decode_threads))), decode_threads>>>(
            reinterpret_cast<T *>(attn_val), partials, tiles, dv);
        return;
    }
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
    if (seqlen >= 256 && try_prefill_attention(attn_val, q, k, v, type, seqlen, nhead, nkvhead,
                                              d, dv, total_len, scale, page_ids, page_size)) {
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
