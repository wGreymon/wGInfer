#include "self_attention_nvidia.cuh"
#include "tensor_attention.cuh"

#include "../../../tensor/tensor.hpp"
#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cstddef>
#include <mma.h>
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
    float *partial = partials + (head * gridDim.x + blockIdx.x) * dv;
    float *stats = partials + gridDim.y * gridDim.x * dv + (head * gridDim.x + blockIdx.x) * 2;
    for (size_t col = tid; col < dv; col += decode_threads) {
        float value = 0.0f;
        for (int key = 0; key < count; ++key) {
            value += scores[key] * to_float(v[rows[key] * dv + col]);
        }
        partial[col] = value;
    }
    if (tid == 0) {
        stats[0] = tile_max;
        stats[1] = tile_sum;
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
    const size_t total_heads = kv_heads * heads_per_kv;
    for (int i = threadIdx.x; i < heads * WIDTH; i += decode_threads) {
        const int h = i / WIDTH;
        const int col = i % WIDTH;
        float *partial = partials + ((first_head + h) * gridDim.x + blockIdx.x) * WIDTH;
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) value += numerators[w][h][col];
        partial[col] = value;
        if (col == 0) {
            float *stats = partials + total_heads * gridDim.x * WIDTH + ((first_head + h) * gridDim.x + blockIdx.x) * 2;
            stats[0] = maxima[h];
            stats[1] = sums[h];
        }
    }
}

template <typename T>
__global__ void merge_decode_attention(T *out, const float *partials, size_t tiles, size_t dv) {
    const size_t head = blockIdx.x;
    const size_t total_heads = gridDim.x;
    const float *first_v = partials + head * tiles * dv;
    const float *stats_head = partials + total_heads * tiles * dv + head * tiles * 2;
    __shared__ float factors[decode_threads];
    __shared__ float maximum, sum;
    // Rescale each tile's numerator and denominator to the same softmax maximum.
    if (threadIdx.x == 0) {
        maximum = -INFINITY;
        sum = 0.0f;
        for (size_t tile = 0; tile < tiles; ++tile) {
            const float m = stats_head[tile * 2];
            const float s = stats_head[tile * 2 + 1];
            if (s > 0.0f) maximum = fmaxf(maximum, m);
        }
    }
    __syncthreads();
    const size_t col = blockIdx.y * blockDim.x + threadIdx.x;
    float value = 0.0f;
    for (size_t start = 0; start < tiles; start += decode_threads) {
        const size_t count = min(tiles - start, static_cast<size_t>(decode_threads));
        if (threadIdx.x < count) {
            const size_t tile = start + threadIdx.x;
            const float m = stats_head[tile * 2];
            const float s = stats_head[tile * 2 + 1];
            factors[threadIdx.x] = s > 0.0f ? expf(m - maximum) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (size_t i = 0; i < count; ++i) sum += factors[i] * stats_head[(start + i) * 2 + 1];
        }
        if (col < dv) {
            for (size_t i = 0; i < count; ++i) value += factors[i] * first_v[(start + i) * dv + col];
        }
        __syncthreads();
    }
    if (col < dv) out[head * dv + col] = from_float<T>(sum > 0.0f ? value / sum : 0.0f);
}

constexpr int mma_heads = 16;

// Single-tile Tensor Core decode attention for eager mode (one block per head-group x KV tile).
template <typename T, int WIDTH, bool PAGED>
__global__ void tensor_decode_attention_tiles(float *partials, const T *q, const T *k, const T *v,
                                              size_t kv_heads, size_t heads_per_kv, size_t total_len,
                                              float scale, const int32_t *page_ids, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    namespace mma = nvcuda::wmma;
    namespace tile_ops = wginfer::ops::nvidia::attention;
    constexpr int keys = decode_keys_per_tile;
    constexpr int stride = WIDTH + tile_ops::row_padding;
    constexpr int lanes = decode_threads / mma_heads;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float exp2_scale = scale * kLog2E;

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const size_t kv_head = blockIdx.y;
    const size_t head_offset = blockIdx.z * mma_heads;
    const size_t first_head = kv_head * heads_per_kv + head_offset;
    const int heads = static_cast<int>(min(heads_per_kv - head_offset, static_cast<size_t>(mma_heads)));
    const size_t first_key = static_cast<size_t>(blockIdx.x) * keys;
    const int count = static_cast<int>(min(total_len - first_key, static_cast<size_t>(keys)));

    __shared__ __align__(32) T query[mma_heads * stride];
    __shared__ __align__(32) T kv[keys * stride];
    __shared__ __align__(32) T weights[mma_heads * keys];
    // QK and PV occupy this buffer in successive phases.
    __shared__ __align__(32) float product[mma_heads * WIDTH];
    __shared__ size_t rows[keys];

    tile_ops::stage_rows<decode_threads>(query, q, WIDTH, heads, mma_heads, nullptr, first_head);
    if constexpr (PAGED) {
        if (tid < count) rows[tid] = physical_row<true>(first_key + tid, page_ids, page_size) * kv_heads + kv_head;
        __syncthreads();
    }
    tile_ops::stage_rows<decode_threads>(kv, k, WIDTH, count, keys, PAGED ? rows : nullptr,
                                         first_key * kv_heads + kv_head, kv_heads);
    __syncthreads();

    mma::fragment<mma::accumulator, 16, 16, 16, float> dot;
    mma::fill_fragment(dot, 0.0f);
#pragma unroll
    for (int depth = 0; depth < WIDTH; depth += 16) {
        mma::fragment<mma::matrix_a, 16, 16, 16, T, mma::row_major> a;
        mma::fragment<mma::matrix_b, 16, 16, 16, T, mma::col_major> b;
        mma::load_matrix_sync(a, query + depth, stride);
        mma::load_matrix_sync(b, kv + warp * 16 * stride + depth, stride);
        mma::mma_sync(dot, a, b, dot);
    }
    mma::store_matrix_sync(product + warp * 16, dot, keys, mma::mem_row_major);
    __syncthreads();

    const int head = tid / lanes;
    const int lane = tid % lanes;
    float scores[keys / lanes];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < keys / lanes; ++i) {
        const int col = i * lanes + lane;
        scores[i] = col < count ? product[head * keys + col] * exp2_scale : -INFINITY;
        maximum = fmaxf(maximum, scores[i]);
    }
    for (int delta = lanes / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, lanes));
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < keys / lanes; ++i) {
        const float weight = isfinite(maximum) ? exp2f(scores[i] - maximum) : 0.0f;
        weights[head * keys + i * lanes + lane] = from_float<T>(weight);
        sum += weight;
    }
    for (int delta = lanes / 2; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, delta, lanes);
    }
    tile_ops::stage_rows<decode_threads>(kv, v, WIDTH, count, keys, PAGED ? rows : nullptr,
                                         first_key * kv_heads + kv_head, kv_heads);
    __syncthreads();

    for (int col = warp * 16; col < WIDTH; col += (decode_threads / 32) * 16) {
        mma::fragment<mma::accumulator, 16, 16, 16, float> value;
        mma::fill_fragment(value, 0.0f);
#pragma unroll
        for (int key = 0; key < keys; key += 16) {
            mma::fragment<mma::matrix_a, 16, 16, 16, T, mma::row_major> a;
            mma::fragment<mma::matrix_b, 16, 16, 16, T, mma::row_major> b;
            mma::load_matrix_sync(a, weights + key, keys);
            mma::load_matrix_sync(b, kv + col + key * stride, stride);
            mma::mma_sync(value, a, b, value);
        }
        mma::store_matrix_sync(product + col, value, WIDTH, mma::mem_row_major);
    }
    __syncthreads();
    if (head < heads) {
        const size_t total_heads = kv_heads * heads_per_kv;
        float *partial = partials + ((first_head + head) * gridDim.x + blockIdx.x) * WIDTH;
        for (int col = lane; col < WIDTH; col += lanes) partial[col] = product[head * WIDTH + col];
        if (lane == 0) {
            float *stats = partials + total_heads * gridDim.x * WIDTH + ((first_head + head) * gridDim.x + blockIdx.x) * 2;
            stats[0] = isfinite(maximum) ? maximum * kLn2 : -INFINITY;
            stats[1] = sum;
        }
    }
#endif
}

template <int Threads, typename T>
__device__ __forceinline__ void stage_paged16_async(
    T *tile, const T *src, int width, int count, int capacity,
    size_t kv_heads, size_t kv_head, int32_t p0, int32_t p1, int32_t p2, int32_t p3) {
#if __CUDA_ARCH__ >= 800
    constexpr int elements = sizeof(uint4) / sizeof(T);
    const int vectors = width / elements;
    const int stride = width + wginfer::ops::nvidia::attention::row_padding;
    for (int i = threadIdx.x; i < capacity * vectors; i += Threads) {
        const int row = i / vectors;
        const int col = (i % vectors) * elements;
        T *dst = tile + row * stride + col;
        if (row < count) {
            const int32_t page_id = (row < 32) ? (row < 16 ? p0 : p1) : (row < 48 ? p2 : p3);
            const size_t phys = static_cast<size_t>(page_id) * 16 + (row & 15);
            const size_t index = phys * kv_heads + kv_head;
            wginfer::ops::nvidia::attention::cp_async_16(dst, src + index * width + col);
        } else {
            *reinterpret_cast<uint4 *>(dst) = uint4{};
        }
    }
#endif
}

template <int Threads, typename T>
__device__ __forceinline__ void stage_paged_rows_async(
    T *tile, const T *src, int width, int count, int capacity,
    size_t first_key, size_t kv_heads, size_t kv_head,
    const int32_t *page_ids, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    constexpr int elements = sizeof(uint4) / sizeof(T);
    const int vectors = width / elements;
    const int stride = width + wginfer::ops::nvidia::attention::row_padding;
    const bool pow2 = (page_size & (page_size - 1)) == 0;
    const int shift = pow2 ? (__ffsll(static_cast<long long>(page_size)) - 1) : 0;
    const size_t mask = page_size - 1;
    for (int i = threadIdx.x; i < capacity * vectors; i += Threads) {
        const int row = i / vectors;
        const int col = (i % vectors) * elements;
        T *dst = tile + row * stride + col;
        if (row < count) {
            const size_t logical = first_key + row;
            const size_t page = pow2 ? (logical >> shift) : (logical / page_size);
            const size_t offset = pow2 ? (logical & mask) : (logical - page * page_size);
            const size_t phys = static_cast<size_t>(page_ids[page]) * page_size + offset;
            const size_t index = phys * kv_heads + kv_head;
            wginfer::ops::nvidia::attention::cp_async_16(dst, src + index * width + col);
        } else {
            *reinterpret_cast<uint4 *>(dst) = uint4{};
        }
    }
#endif
}

template <int Threads, typename T>
__device__ __forceinline__ void stage_contiguous_rows_async(T *tile, const T *src, int width, int count,
                                                            int capacity, size_t first_key, size_t kv_heads,
                                                            size_t kv_head) {
#if __CUDA_ARCH__ >= 800
    constexpr int elements = sizeof(uint4) / sizeof(T);
    const int vectors = width / elements;
    const int stride = width + wginfer::ops::nvidia::attention::row_padding;
    for (int i = threadIdx.x; i < capacity * vectors; i += Threads) {
        const int row = i / vectors;
        const int col = (i % vectors) * elements;
        T *dst = tile + row * stride + col;
        if (row < count) {
            const size_t index = (first_key + row) * kv_heads + kv_head;
            wginfer::ops::nvidia::attention::cp_async_16(dst, src + index * width + col);
        } else {
            *reinterpret_cast<uint4 *>(dst) = uint4{};
        }
    }
#endif
}

// Single-tile Tensor Core decode attention for eager mode at head_dim=256 (register output accumulation).
template <typename T, bool PAGED>
__global__ void tensor_decode_attention_256_eager(float *partials, const T *q, const T *k, const T *v,
                                                  size_t kv_heads, size_t heads_per_kv, size_t total_len,
                                                  float scale, const int32_t *page_ids, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    namespace tile_ops = wginfer::ops::nvidia::attention;
    constexpr int WIDTH = 256;
    constexpr int keys = decode_keys_per_tile;
    constexpr int stride = WIDTH + tile_ops::row_padding;
    constexpr int lanes = decode_threads / mma_heads;
    constexpr int warp_cols = WIDTH / 4;
    constexpr int ntiles = warp_cols / 8;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float exp2_scale = scale * kLog2E;

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int r0 = lane / 4;
    const int r1 = r0 + 8;
    const int pair_col = (lane % 4) * 2;
    const int head = tid / lanes;
    const int lane8 = tid % lanes;
    const size_t tile = blockIdx.x;
    const size_t kv_head = blockIdx.y;
    const size_t head_offset = blockIdx.z * mma_heads;
    const size_t first_head = kv_head * heads_per_kv + head_offset;
    const int heads = static_cast<int>(min(heads_per_kv - head_offset, static_cast<size_t>(mma_heads)));
    const size_t first_key = tile * keys;
    const int count = static_cast<int>(min(total_len - first_key, static_cast<size_t>(keys)));

    __shared__ __align__(16) T query[mma_heads * stride];
    __shared__ __align__(16) T kv[keys * stride];
    __shared__ __align__(16) T weights[mma_heads * keys];
    __shared__ __align__(16) float scores_smem[mma_heads * keys];

    tile_ops::stage_rows<decode_threads>(query, q, WIDTH, heads, mma_heads, nullptr, first_head);
    int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    const bool fast_page16 = PAGED && (page_size == 16);
    if constexpr (PAGED) {
        if (fast_page16) {
            const size_t base_page = tile * 4;
            p0 = page_ids[base_page];
            p1 = count > 16 ? page_ids[base_page + 1] : 0;
            p2 = count > 32 ? page_ids[base_page + 2] : 0;
            p3 = count > 48 ? page_ids[base_page + 3] : 0;
            stage_paged16_async<decode_threads>(kv, k, WIDTH, count, keys, kv_heads, kv_head, p0, p1, p2, p3);
        } else {
            stage_paged_rows_async<decode_threads>(kv, k, WIDTH, count, keys, first_key, kv_heads, kv_head,
                                                   page_ids, page_size);
        }
    } else {
        stage_contiguous_rows_async<decode_threads>(kv, k, WIDTH, count, keys, first_key, kv_heads, kv_head);
    }
    tile_ops::cp_async_commit();
    tile_ops::cp_async_wait<0>();
    __syncthreads();

    float dot[2][4] = {};
#pragma unroll
    for (int depth = 0; depth < WIDTH; depth += 16) {
        const uint4 a = tile_ops::load_a_fragment(query + (lane % 16) * stride + depth + (lane / 16) * 8);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint2 b = tile_ops::load_b_fragment<false>(
                kv + (warp * 16 + nt * 8 + (lane % 8)) * stride + depth + ((lane / 8) % 2) * 8);
            tile_ops::mma_tile<T>(dot[nt], a, b);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = warp * 16 + nt * 8 + pair_col;
        scores_smem[r0 * keys + col] = dot[nt][0];
        scores_smem[r0 * keys + col + 1] = dot[nt][1];
        scores_smem[r1 * keys + col] = dot[nt][2];
        scores_smem[r1 * keys + col + 1] = dot[nt][3];
    }
    __syncthreads();

    if constexpr (PAGED) {
        if (fast_page16) {
            stage_paged16_async<decode_threads>(kv, v, WIDTH, count, keys, kv_heads, kv_head, p0, p1, p2, p3);
        } else {
            stage_paged_rows_async<decode_threads>(kv, v, WIDTH, count, keys, first_key, kv_heads, kv_head,
                                                   page_ids, page_size);
        }
    } else {
        stage_contiguous_rows_async<decode_threads>(kv, v, WIDTH, count, keys, first_key, kv_heads, kv_head);
    }
    tile_ops::cp_async_commit();

    float s[keys / lanes];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < keys / lanes; ++i) {
        const int col = i * lanes + lane8;
        s[i] = col < count ? scores_smem[head * keys + col] * exp2_scale : -INFINITY;
        maximum = fmaxf(maximum, s[i]);
    }
    for (int delta = lanes / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, lanes));
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < keys / lanes; ++i) {
        const float w = isfinite(maximum) ? exp2f(s[i] - maximum) : 0.0f;
        weights[head * keys + i * lanes + lane8] = from_float<T>(w);
        sum += w;
    }
    for (int delta = lanes / 2; delta > 0; delta /= 2) {
        sum += __shfl_xor_sync(0xffffffff, sum, delta, lanes);
    }

    tile_ops::cp_async_wait<0>();
    __syncthreads();

    float out_acc[ntiles][4] = {};
#pragma unroll
    for (int key = 0; key < keys; key += 16) {
        const uint4 p = tile_ops::load_a_fragment(weights + (lane % 16) * keys + key + (lane / 16) * 8);
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            const uint2 b = tile_ops::load_b_fragment<true>(
                kv + (key + (lane % 16)) * stride + warp * warp_cols + t * 8);
            tile_ops::mma_tile<T>(out_acc[t], p, b);
        }
    }

    const size_t total_heads = kv_heads * heads_per_kv;
    if (r0 < heads) {
        float *p0_dst = partials + ((first_head + r0) * gridDim.x + tile) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            *reinterpret_cast<float2 *>(p0_dst + t * 8) = make_float2(out_acc[t][0], out_acc[t][1]);
        }
    }
    if (r1 < heads) {
        float *p1_dst = partials + ((first_head + r1) * gridDim.x + tile) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            *reinterpret_cast<float2 *>(p1_dst + t * 8) = make_float2(out_acc[t][2], out_acc[t][3]);
        }
    }
    if (head < heads && lane8 == 0) {
        float *stats = partials + total_heads * gridDim.x * WIDTH + ((first_head + head) * gridDim.x + tile) * 2;
        stats[0] = isfinite(maximum) ? maximum * kLn2 : -INFINITY;
        stats[1] = sum;
    }
#endif
}

// Multi-tile Tensor Core decode attention for CUDA Graph (device-side total_len).
template <typename T, int WIDTH, bool PAGED = true>
__global__ void tensor_decode_attention_splits(float *partials, const T *q, const T *k, const T *v,
                                               size_t kv_heads, size_t heads_per_kv, const size_t *total_len_ptr,
                                               float scale, const int32_t *page_ids, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    const size_t total_len = *total_len_ptr;
    if (total_len == 0) return;
    const size_t total_tiles = CEIL(total_len, static_cast<size_t>(decode_keys_per_tile));
    const size_t max_splits = gridDim.y;
    const size_t active_splits = min(max_splits, total_tiles);
    const size_t split = blockIdx.y;
    if (split >= active_splits) return;

    const size_t base = total_tiles / active_splits;
    const size_t rem = total_tiles % active_splits;
    const size_t tile_begin = split * base + min(split, rem);
    const size_t tile_end = tile_begin + base + (split < rem ? 1 : 0);

    namespace tile_ops = wginfer::ops::nvidia::attention;
    constexpr int keys = decode_keys_per_tile;
    constexpr int stride = WIDTH + tile_ops::row_padding;
    constexpr int lanes = decode_threads / mma_heads;
    constexpr int warp_cols = WIDTH / 4;
    constexpr int ntiles = warp_cols / 8;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float exp2_scale = scale * kLog2E;

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int r0 = lane / 4;
    const int r1 = r0 + 8;
    const int pair_col = (lane % 4) * 2;
    const int head = tid / lanes;
    const int lane8 = tid % lanes;
    const size_t kv_head = blockIdx.x;
    const size_t head_offset = blockIdx.z * mma_heads;
    const size_t first_head = kv_head * heads_per_kv + head_offset;
    const int heads = static_cast<int>(min(heads_per_kv - head_offset, static_cast<size_t>(mma_heads)));

    __shared__ __align__(16) T query[mma_heads * stride];
    __shared__ __align__(16) T kv[keys * stride];
    __shared__ __align__(16) T weights[mma_heads * keys];
    __shared__ __align__(16) float scores_smem[mma_heads * keys];
    __shared__ float tile_rescale[mma_heads];

    tile_ops::stage_rows<decode_threads>(query, q, WIDTH, heads, mma_heads, nullptr, first_head);
    float out_acc[ntiles][4] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const bool fast_page16 = PAGED && (page_size == 16);
    for (size_t tile = tile_begin; tile < tile_end; ++tile) {
        const size_t first_key = tile * keys;
        const int count = static_cast<int>(min(total_len - first_key, static_cast<size_t>(keys)));
        int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if constexpr (PAGED) {
            if (fast_page16) {
                const size_t base_page = tile * 4;
                p0 = page_ids[base_page];
                p1 = count > 16 ? page_ids[base_page + 1] : 0;
                p2 = count > 32 ? page_ids[base_page + 2] : 0;
                p3 = count > 48 ? page_ids[base_page + 3] : 0;
                stage_paged16_async<decode_threads>(kv, k, WIDTH, count, keys, kv_heads, kv_head, p0, p1, p2, p3);
            } else {
                stage_paged_rows_async<decode_threads>(kv, k, WIDTH, count, keys, first_key, kv_heads, kv_head,
                                                       page_ids, page_size);
            }
        } else {
            stage_contiguous_rows_async<decode_threads>(kv, k, WIDTH, count, keys, first_key, kv_heads, kv_head);
        }
        tile_ops::cp_async_commit();
        tile_ops::cp_async_wait<0>();
        __syncthreads();

        float dot[2][4] = {};
#pragma unroll
        for (int depth = 0; depth < WIDTH; depth += 16) {
            const uint4 a = tile_ops::load_a_fragment(query + (lane % 16) * stride + depth + (lane / 16) * 8);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint2 b = tile_ops::load_b_fragment<false>(
                    kv + (warp * 16 + nt * 8 + (lane % 8)) * stride + depth + ((lane / 8) % 2) * 8);
                tile_ops::mma_tile<T>(dot[nt], a, b);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = warp * 16 + nt * 8 + pair_col;
            scores_smem[r0 * keys + col] = dot[nt][0];
            scores_smem[r0 * keys + col + 1] = dot[nt][1];
            scores_smem[r1 * keys + col] = dot[nt][2];
            scores_smem[r1 * keys + col + 1] = dot[nt][3];
        }
        __syncthreads();

        if constexpr (PAGED) {
            if (fast_page16) {
                stage_paged16_async<decode_threads>(kv, v, WIDTH, count, keys, kv_heads, kv_head, p0, p1, p2, p3);
            } else {
                stage_paged_rows_async<decode_threads>(kv, v, WIDTH, count, keys, first_key, kv_heads, kv_head,
                                                       page_ids, page_size);
            }
        } else {
            stage_contiguous_rows_async<decode_threads>(kv, v, WIDTH, count, keys, first_key, kv_heads, kv_head);
        }
        tile_ops::cp_async_commit();

        float s[keys / lanes];
        float tile_max = -INFINITY;
#pragma unroll
        for (int i = 0; i < keys / lanes; ++i) {
            const int col = i * lanes + lane8;
            s[i] = col < count ? scores_smem[head * keys + col] * exp2_scale : -INFINITY;
            tile_max = fmaxf(tile_max, s[i]);
        }
        for (int delta = lanes / 2; delta > 0; delta /= 2) {
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, delta, lanes));
        }
        const float new_max = fmaxf(running_max, tile_max);
        const float alpha = (running_sum > 0.0f && isfinite(new_max)) ? exp2f(running_max - new_max) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < keys / lanes; ++i) {
            const float w = isfinite(new_max) ? exp2f(s[i] - new_max) : 0.0f;
            weights[head * keys + i * lanes + lane8] = from_float<T>(w);
            sum += w;
        }
        for (int delta = lanes / 2; delta > 0; delta /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, delta, lanes);
        }
        running_max = new_max;
        running_sum = running_sum * alpha + sum;
        if (lane8 == 0) tile_rescale[head] = alpha;

        tile_ops::cp_async_wait<0>();
        __syncthreads();

        if (tile > tile_begin) {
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
        for (int key = 0; key < keys; key += 16) {
            const uint4 p = tile_ops::load_a_fragment(weights + (lane % 16) * keys + key + (lane / 16) * 8);
#pragma unroll
            for (int t = 0; t < ntiles; ++t) {
                const uint2 b = tile_ops::load_b_fragment<true>(
                    kv + (key + (lane % 16)) * stride + warp * warp_cols + t * 8);
                tile_ops::mma_tile<T>(out_acc[t], p, b);
            }
        }
        if (tile + 1 < tile_end) {
            __syncthreads();
        }
    }

    const size_t total_heads = kv_heads * heads_per_kv;
    if (r0 < heads) {
        float *p0 = partials + ((first_head + r0) * max_splits + split) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            *reinterpret_cast<float2 *>(p0 + t * 8) = make_float2(out_acc[t][0], out_acc[t][1]);
        }
    }
    if (r1 < heads) {
        float *p1 = partials + ((first_head + r1) * max_splits + split) * WIDTH + warp * warp_cols + pair_col;
#pragma unroll
        for (int t = 0; t < ntiles; ++t) {
            *reinterpret_cast<float2 *>(p1 + t * 8) = make_float2(out_acc[t][2], out_acc[t][3]);
        }
    }
    if (head < heads && lane8 == 0) {
        float *stats = partials + total_heads * max_splits * WIDTH + ((first_head + head) * max_splits + split) * 2;
        stats[0] = isfinite(running_max) ? running_max * kLn2 : -INFINITY;
        stats[1] = running_sum;
    }
#endif
}

template <typename T, bool PAGED = true>
__global__ void decode_attention_splits(float *partials, const T *q, const T *k, const T *v,
                                        size_t kv_heads, size_t d, size_t dv, const size_t *total_len_ptr,
                                        float scale, const int32_t *page_ids, size_t page_size) {
    const size_t total_len = *total_len_ptr;
    if (total_len == 0) return;
    const size_t total_tiles = CEIL(total_len, static_cast<size_t>(decode_keys_per_tile));
    const size_t active_splits = min(static_cast<size_t>(gridDim.x), total_tiles);
    const size_t split = blockIdx.x;
    if (split >= active_splits) return;

    const size_t base = total_tiles / active_splits;
    const size_t rem = total_tiles % active_splits;
    const size_t tile_begin = split * base + min(split, rem);
    const size_t tile_end = tile_begin + base + (split < rem ? 1 : 0);

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const size_t head = blockIdx.y;
    const size_t kv_head = head * kv_heads / gridDim.y;

    extern __shared__ float out_accum[];
    for (size_t col = tid; col < dv; col += decode_threads) out_accum[col] = 0.0f;

    __shared__ size_t rows[decode_keys_per_tile];
    __shared__ float scores[decode_keys_per_tile];
    __shared__ float tile_rescale, final_max, final_sum;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (size_t tile = tile_begin; tile < tile_end; ++tile) {
        const size_t first = tile * decode_keys_per_tile;
        const int count = static_cast<int>(min(total_len - first, static_cast<size_t>(decode_keys_per_tile)));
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
            float tile_max = -INFINITY;
            for (int key = lane; key < count; key += 32) tile_max = fmaxf(tile_max, scores[key]);
            for (int delta = 16; delta > 0; delta /= 2) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, delta));
            }
            const float new_max = fmaxf(running_max, tile_max);
            const float alpha = (running_sum > 0.0f && isfinite(new_max)) ? expf(running_max - new_max) : 0.0f;
            float sum = 0.0f;
            for (int key = lane; key < count; key += 32) {
                scores[key] = isfinite(new_max) ? expf(scores[key] - new_max) : 0.0f;
                sum += scores[key];
            }
            sum = warp_sum(sum);
            running_max = new_max;
            running_sum = running_sum * alpha + sum;
            if (lane == 0) {
                tile_rescale = alpha;
            }
        }
        __syncthreads();

        const float alpha = tile_rescale;
        for (size_t col = tid; col < dv; col += decode_threads) {
            float value = out_accum[col] * alpha;
            for (int key = 0; key < count; ++key) {
                value += scores[key] * to_float(v[rows[key] * dv + col]);
            }
            out_accum[col] = value;
        }
        __syncthreads();
    }

    if (tid == 0) {
        final_max = running_max;
        final_sum = running_sum;
    }
    __syncthreads();

    float *partial = partials + (head * gridDim.x + split) * dv;
    float *stats = partials + gridDim.y * gridDim.x * dv + (head * gridDim.x + split) * 2;
    for (size_t col = tid; col < dv; col += decode_threads) {
        partial[col] = out_accum[col];
    }
    if (tid == 0) {
        stats[0] = final_max;
        stats[1] = final_sum;
    }
}

template <typename T, int WIDTH>
__global__ void grouped_decode_attention_splits(float *partials, const T *q, const T *k, const T *v,
                                                size_t kv_heads, size_t heads_per_kv, const size_t *total_len_ptr,
                                                float scale, const int32_t *page_ids, size_t page_size) {
    const size_t total_len = *total_len_ptr;
    if (total_len == 0) return;
    const size_t total_tiles = CEIL(total_len, static_cast<size_t>(decode_keys_per_tile));
    const size_t active_splits = min(static_cast<size_t>(gridDim.x), total_tiles);
    const size_t split = blockIdx.x;
    if (split >= active_splits) return;

    const size_t base = total_tiles / active_splits;
    const size_t rem = total_tiles % active_splits;
    const size_t tile_begin = split * base + min(split, rem);
    const size_t tile_end = tile_begin + base + (split < rem ? 1 : 0);

    constexpr int heads_per_block = decode_heads_per_block;
    constexpr int columns = WIDTH / 32;
    constexpr int warps = decode_threads / 32;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const size_t kv_head = blockIdx.y % kv_heads;
    const size_t group_offset = (blockIdx.y / kv_heads) * heads_per_block;
    const int heads = static_cast<int>(min(static_cast<size_t>(heads_per_block), heads_per_kv - group_offset));
    const size_t first_head = kv_head * heads_per_kv + group_offset;

    __shared__ size_t rows[decode_keys_per_tile];
    __shared__ float scores[heads_per_block][decode_keys_per_tile];
    __shared__ float final_max[heads_per_block];
    __shared__ float final_sum[heads_per_block];
    __shared__ float tile_rescale[heads_per_block];
    __shared__ float numerators[warps][heads_per_block][WIDTH];

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    using Pack = DecodePack<T>;
    constexpr int elements = sizeof(Pack) / sizeof(T);
    constexpr int lanes_per_key = WIDTH / elements;
    constexpr int keys_per_round = decode_threads / lanes_per_key;
    const int pack_col = lane % lanes_per_key;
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

    float accum[heads_per_block][columns] = {};
    for (size_t tile = tile_begin; tile < tile_end; ++tile) {
        const size_t first_key = tile * decode_keys_per_tile;
        const int count = static_cast<int>(min(total_len - first_key, static_cast<size_t>(decode_keys_per_tile)));

        if (threadIdx.x < count) {
            rows[threadIdx.x] = physical_row<true>(first_key + threadIdx.x, page_ids, page_size) * kv_heads + kv_head;
        }
        __syncthreads();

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

        if (warp < heads) {
            const int h = warp;
            const float a = lane < count ? scores[h][lane] : -INFINITY;
            const float b = lane + 32 < count ? scores[h][lane + 32] : -INFINITY;
            float tile_max = fmaxf(a, b);
            for (int delta = 16; delta > 0; delta /= 2) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, delta));
            }
            const float new_max = fmaxf(running_max, tile_max);
            const float alpha = (running_sum > 0.0f && isfinite(new_max)) ? expf(running_max - new_max) : 0.0f;
            const float wa = isfinite(new_max) ? expf(a - new_max) : 0.0f;
            const float wb = isfinite(new_max) ? expf(b - new_max) : 0.0f;
            scores[h][lane] = wa;
            scores[h][lane + 32] = wb;
            const float sum = warp_sum(wa + wb);
            running_max = new_max;
            running_sum = running_sum * alpha + sum;
            if (lane == 0) {
                tile_rescale[h] = alpha;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < heads_per_block; ++h) {
            if (h < heads) {
                const float alpha = tile_rescale[h];
#pragma unroll
                for (int c = 0; c < columns; ++c) accum[h][c] *= alpha;
            }
        }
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
        __syncthreads();
    }

    if (warp < heads && lane == 0) {
        final_max[warp] = running_max;
        final_sum[warp] = running_sum;
    }
#pragma unroll
    for (int h = 0; h < heads_per_block; ++h) {
        if (h < heads) {
#pragma unroll
            for (int c = 0; c < columns; ++c) numerators[warp][h][c * 32 + lane] = accum[h][c];
        }
    }
    __syncthreads();

    const size_t total_heads = kv_heads * heads_per_kv;
    for (int i = threadIdx.x; i < heads * WIDTH; i += decode_threads) {
        const int h = i / WIDTH;
        const int col = i % WIDTH;
        float *partial = partials + ((first_head + h) * gridDim.x + split) * WIDTH;
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) value += numerators[w][h][col];
        partial[col] = value;
        if (col == 0) {
            float *stats = partials + total_heads * gridDim.x * WIDTH + ((first_head + h) * gridDim.x + split) * 2;
            stats[0] = final_max[h];
            stats[1] = final_sum[h];
        }
    }
}

constexpr int merge_threads = 256;

template <typename T>
__global__ void merge_decode_attention_device(T *out, const float *partials, const size_t *total_len_ptr,
                                              size_t max_splits, size_t dv, const T *gate = nullptr) {
    const size_t total_len = *total_len_ptr;
    if (total_len == 0) return;
    const size_t total_tiles = CEIL(total_len, static_cast<size_t>(decode_keys_per_tile));
    const size_t active_splits = min(max_splits, total_tiles);
    const size_t head = blockIdx.x;
    const size_t total_heads = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const size_t col = static_cast<size_t>(blockIdx.y) * 32 + lane;
    const float *first_v = partials + head * max_splits * dv;
    const float *stats_head = partials + total_heads * max_splits * dv + head * max_splits * 2;

    if (active_splits == 1) {
        if (warp == 0 && col < dv) {
            const float sum = stats_head[1];
            float out_val = sum > 0.0f ? first_v[col] / sum : 0.0f;
            if (gate != nullptr) {
                out_val = to_float(from_float<T>(out_val));
                const float g = to_float(gate[head * dv + col]);
                out_val = out_val / (1.0f + expf(-g));
            }
            out[head * dv + col] = from_float<T>(out_val);
        }
        return;
    }

    constexpr int warps = merge_threads / 32;
    __shared__ float warp_buf[warps];
    __shared__ float factors[128];
    __shared__ float shared_max, shared_sum;
    __shared__ float col_acc[warps][32];

    float local_max = -INFINITY;
    float m = -INFINITY;
    float s = 0.0f;
    if (static_cast<size_t>(tid) < active_splits) {
        m = stats_head[tid * 2];
        s = stats_head[tid * 2 + 1];
        if (s > 0.0f) {
            local_max = m;
        }
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, delta));
    }
    if (lane == 0) warp_buf[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float gmax = lane < warps ? warp_buf[lane] : -INFINITY;
        for (int delta = warps / 2; delta > 0; delta /= 2) {
            gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, delta));
        }
        if (lane == 0) shared_max = gmax;
    }
    __syncthreads();

    const float gmax = shared_max;
    float factor = 0.0f;
    float weighted_sum = 0.0f;
    if (static_cast<size_t>(tid) < active_splits) {
        factor = (s > 0.0f && isfinite(gmax)) ? expf(m - gmax) : 0.0f;
        factors[tid] = factor;
        weighted_sum = factor * s;
    }
    weighted_sum = warp_sum(weighted_sum);
    if (lane == 0) warp_buf[warp] = weighted_sum;
    __syncthreads();
    if (warp == 0) {
        float lane_val = lane < warps ? warp_buf[lane] : 0.0f;
        for (int delta = warps / 2; delta > 0; delta /= 2) {
            lane_val += __shfl_down_sync(0xffffffff, lane_val, delta);
        }
        if (lane == 0) shared_sum = lane_val;
    }
    __syncthreads();

    float acc = 0.0f;
    if (col < dv) {
        for (size_t i = warp; i < active_splits; i += warps) {
            acc += factors[i] * first_v[i * dv + col];
        }
    }
    col_acc[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && col < dv) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            total += col_acc[w][lane];
        }
        const float gsum = shared_sum;
        float out_val = gsum > 0.0f ? total / gsum : 0.0f;
        if (gate != nullptr) {
            out_val = to_float(from_float<T>(out_val));
            const float g = to_float(gate[head * dv + col]);
            out_val = out_val / (1.0f + expf(-g));
        }
        out[head * dv + col] = from_float<T>(out_val);
    }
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

template <typename T>
__global__ void batched_paged_decode_splits_kernel(
    T *out,
    float *partials_v,
    float *partials_stats,
    const T *q,
    const T *k_cache,
    const T *v_cache,
    const int32_t *page_tables,
    const int32_t *total_lens,
    size_t nhead,
    size_t nkvhead,
    size_t d,
    size_t dv,
    size_t max_pages,
    size_t page_size,
    float scale) {
    const size_t split = static_cast<size_t>(blockIdx.x);
    const size_t num_splits = static_cast<size_t>(gridDim.x);
    const size_t head = static_cast<size_t>(blockIdx.y);
    const size_t b = static_cast<size_t>(blockIdx.z);
    const size_t row = b * nhead + head;
    const size_t kv_head = head * nkvhead / nhead;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t total_len = static_cast<size_t>(total_lens[b]);
    const size_t chunk = (total_len + num_splits - 1) / num_splits;
    const size_t start_k = split * chunk;
    const size_t end_k = min(total_len, start_k + chunk);

    if (start_k >= end_k) {
        if (num_splits > 1 && tid == 0) {
            float *stats = partials_stats + (row * num_splits + split) * 2;
            stats[0] = -INFINITY;
            stats[1] = 0.0f;
        }
        return;
    }

    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_acc = smem + d;
    __shared__ size_t s_rows[decode_keys_per_tile];
    __shared__ float s_scores[decode_keys_per_tile];
    __shared__ float s_alpha;
    __shared__ float s_m_prev;
    __shared__ float s_l_prev;

    const T *q_row = q + row * d;
    for (size_t col = tid; col < d; col += decode_threads) {
        s_q[col] = to_float(q_row[col]);
    }
    for (size_t col = tid; col < dv; col += decode_threads) {
        s_acc[col] = 0.0f;
    }
    if (tid == 0) {
        s_m_prev = -INFINITY;
        s_l_prev = 0.0f;
    }
    __syncthreads();

    const int32_t *page_ids = page_tables + b * max_pages;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (size_t tile_start = start_k; tile_start < end_k; tile_start += decode_keys_per_tile) {
        const int count = static_cast<int>(min(end_k - tile_start, static_cast<size_t>(decode_keys_per_tile)));
        if (tid < count) {
            s_rows[tid] = physical_row<true>(tile_start + tid, page_ids, page_size) * nkvhead + kv_head;
        }
        __syncthreads();

        for (int key = warp; key < count; key += decode_threads / 32) {
            float dot = 0.0f;
            const T *k_row = k_cache + s_rows[key] * d;
            for (size_t col = lane; col < d; col += 32) {
                dot += s_q[col] * to_float(k_row[col]);
            }
            dot = warp_sum(dot);
            if (lane == 0) s_scores[key] = dot * scale;
        }
        __syncthreads();

        if (warp == 0) {
            float maximum = -INFINITY;
            for (int key = lane; key < count; key += 32) {
                maximum = fmaxf(maximum, s_scores[key]);
            }
            for (int delta = 16; delta > 0; delta /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
            }
            const float m_new = fmaxf(m_prev, maximum);
            const float alpha = (l_prev > 0.0f && isfinite(m_new)) ? expf(m_prev - m_new) : 0.0f;
            float tile_sum = 0.0f;
            for (int key = lane; key < count; key += 32) {
                const float w = isfinite(m_new) ? expf(s_scores[key] - m_new) : 0.0f;
                s_scores[key] = w;
                tile_sum += w;
            }
            tile_sum = warp_sum(tile_sum);
            m_prev = m_new;
            l_prev = l_prev * alpha + tile_sum;
            if (lane == 0) {
                s_alpha = alpha;
                s_m_prev = m_prev;
                s_l_prev = l_prev;
            }
        }
        __syncthreads();

        const float alpha = s_alpha;
        for (size_t col = tid; col < dv; col += decode_threads) {
            float acc = s_acc[col] * alpha;
            for (int key = 0; key < count; ++key) {
                acc += s_scores[key] * to_float(v_cache[s_rows[key] * dv + col]);
            }
            s_acc[col] = acc;
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        const float inv_l = (s_l_prev > 0.0f) ? (1.0f / s_l_prev) : 0.0f;
        T *out_row = out + row * dv;
        for (size_t col = tid; col < dv; col += decode_threads) {
            out_row[col] = from_float<T>(s_acc[col] * inv_l);
        }
    } else {
        float *partial = partials_v + (row * num_splits + split) * dv;
        for (size_t col = tid; col < dv; col += decode_threads) {
            partial[col] = s_acc[col];
        }
        if (tid == 0) {
            float *stats = partials_stats + (row * num_splits + split) * 2;
            stats[0] = s_m_prev;
            stats[1] = s_l_prev;
        }
    }
}

template <typename T, int WIDTH>
__global__ void batched_grouped_paged_decode_splits_kernel(
    T *out,
    float *partials_v,
    float *partials_stats,
    const T *q,
    const T *k_cache,
    const T *v_cache,
    const int32_t *page_tables,
    const int32_t *total_lens,
    size_t kv_heads,
    size_t heads_per_kv,
    size_t max_pages,
    size_t page_size,
    float scale) {
    constexpr int heads_per_block = decode_heads_per_block;
    constexpr int columns = WIDTH / 32;
    constexpr int warps = decode_threads / 32;
    const size_t split = static_cast<size_t>(blockIdx.x);
    const size_t num_splits = static_cast<size_t>(gridDim.x);
    const size_t kv_head = static_cast<size_t>(blockIdx.y) % kv_heads;
    const size_t group_offset = (static_cast<size_t>(blockIdx.y) / kv_heads) * heads_per_block;
    const size_t b = static_cast<size_t>(blockIdx.z);
    const int heads = static_cast<int>(min(static_cast<size_t>(heads_per_block), heads_per_kv - group_offset));
    const size_t nhead = kv_heads * heads_per_kv;
    const size_t first_head = kv_head * heads_per_kv + group_offset;
    const size_t row_base = b * nhead + first_head;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t total_len = static_cast<size_t>(total_lens[b]);
    const size_t chunk = (total_len + num_splits - 1) / num_splits;
    const size_t start_k = split * chunk;
    const size_t end_k = min(total_len, start_k + chunk);

    if (start_k >= end_k) {
        if (num_splits > 1 && tid < heads) {
            float *stats = partials_stats + ((row_base + tid) * num_splits + split) * 2;
            stats[0] = -INFINITY;
            stats[1] = 0.0f;
        }
        return;
    }

    __shared__ size_t s_rows[decode_keys_per_tile];
    __shared__ float s_scores[heads_per_block][decode_keys_per_tile];
    __shared__ float s_alpha[heads_per_block];
    __shared__ float s_m[heads_per_block];
    __shared__ float s_l[heads_per_block];
    __shared__ float numerators[warps][heads_per_block][WIDTH];

    using Pack = DecodePack<T>;
    constexpr int elements = sizeof(Pack) / sizeof(T);
    constexpr int lanes_per_key = WIDTH / elements;
    constexpr int keys_per_round = decode_threads / lanes_per_key;
    const int pack_col = lane % lanes_per_key;
    const unsigned subgroup_mask = (0xffffffffu >> (32 - lanes_per_key)) << (lane - pack_col);
    const auto *query_packs = reinterpret_cast<const Pack *>(q);
    const auto *key_packs = reinterpret_cast<const Pack *>(k_cache);

    float query[heads_per_block][elements] = {};
#pragma unroll
    for (int h = 0; h < heads_per_block; ++h) {
        if (h < heads) {
            const Pack pack = query_packs[(row_base + h) * lanes_per_key + pack_col];
#pragma unroll
            for (int c = 0; c < elements; ++c) query[h][c] = to_float(pack.values[c]);
        }
    }

    float accum[heads_per_block][columns] = {};
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    const int32_t *page_ids = page_tables + b * max_pages;

    for (size_t tile_start = start_k; tile_start < end_k; tile_start += decode_keys_per_tile) {
        const int count = static_cast<int>(min(end_k - tile_start, static_cast<size_t>(decode_keys_per_tile)));
        if (tid < count) {
            s_rows[tid] = physical_row<true>(tile_start + tid, page_ids, page_size) * kv_heads + kv_head;
        }
        __syncthreads();

        for (int key = tid / lanes_per_key; key < count; key += keys_per_round) {
            const Pack pack = key_packs[s_rows[key] * lanes_per_key + pack_col];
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
                    if (pack_col == 0) s_scores[h][key] = dot * scale;
                }
            }
        }
        __syncthreads();

        if (warp < heads) {
            const int h = warp;
            const float a = lane < count ? s_scores[h][lane] : -INFINITY;
            const float bval = (lane + 32 < count) ? s_scores[h][lane + 32] : -INFINITY;
            float maximum = fmaxf(a, bval);
            for (int delta = 16; delta > 0; delta /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
            }
            const float m_new = fmaxf(m_prev, maximum);
            const float alpha = (l_prev > 0.0f && isfinite(m_new)) ? expf(m_prev - m_new) : 0.0f;
            const float wa = (lane < count && isfinite(m_new)) ? expf(a - m_new) : 0.0f;
            const float wb = (lane + 32 < count && isfinite(m_new)) ? expf(bval - m_new) : 0.0f;
            s_scores[h][lane] = wa;
            s_scores[h][lane + 32] = wb;
            const float tile_sum = warp_sum(wa + wb);
            m_prev = m_new;
            l_prev = l_prev * alpha + tile_sum;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_prev;
                s_l[h] = l_prev;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < heads_per_block; ++h) {
            if (h < heads) {
                const float alpha = s_alpha[h];
#pragma unroll
                for (int c = 0; c < columns; ++c) accum[h][c] *= alpha;
            }
        }
        for (int key = warp; key < count; key += warps) {
#pragma unroll
            for (int c = 0; c < columns; ++c) {
                const float value = to_float(v_cache[s_rows[key] * WIDTH + c * 32 + lane]);
#pragma unroll
                for (int h = 0; h < heads_per_block; ++h) {
                    if (h < heads) accum[h][c] += s_scores[h][key] * value;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < heads_per_block; ++h) {
        if (h < heads) {
#pragma unroll
            for (int c = 0; c < columns; ++c) numerators[warp][h][c * 32 + lane] = accum[h][c];
        }
    }
    __syncthreads();

    for (int i = tid; i < heads * WIDTH; i += decode_threads) {
        const int h = i / WIDTH;
        const int col = i % WIDTH;
        float val = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) val += numerators[w][h][col];
        if (num_splits == 1) {
            const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
            out[(row_base + h) * WIDTH + col] = from_float<T>(val * inv_l);
        } else {
            partials_v[((row_base + h) * num_splits + split) * WIDTH + col] = val;
        }
    }
    if (num_splits > 1 && tid < heads) {
        float *stats = partials_stats + ((row_base + tid) * num_splits + split) * 2;
        stats[0] = s_m[tid];
        stats[1] = s_l[tid];
    }
}

template <typename T>
__global__ void batched_merge_decode_kernel(
    T *out,
    const float *partials_v,
    const float *partials_stats,
    size_t num_splits,
    size_t dv) {
    const size_t nhead = static_cast<size_t>(gridDim.x);
    const size_t batch = static_cast<size_t>(gridDim.y);
    const size_t row = static_cast<size_t>(blockIdx.y) * nhead + static_cast<size_t>(blockIdx.x);
    const int tid = threadIdx.x;
    __shared__ float s_scales[32];
    __shared__ float s_inv_denom;

    if (tid < 32) {
        const float m = (static_cast<size_t>(tid) < num_splits) ? partials_stats[(row * num_splits + tid) * 2] : -INFINITY;
        const float l = (static_cast<size_t>(tid) < num_splits) ? partials_stats[(row * num_splits + tid) * 2 + 1] : 0.0f;
        float row_max = (l > 0.0f) ? m : -INFINITY;
        for (int delta = 16; delta > 0; delta /= 2) {
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, delta));
        }
        const float scale = (l > 0.0f && isfinite(row_max)) ? expf(m - row_max) : 0.0f;
        s_scales[tid] = scale;
        const float denom = warp_sum(l * scale);
        if (tid == 0) s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    (void)batch;
    const float *pv = partials_v + row * num_splits * dv;
    T *out_row = out + row * dv;
    const float inv_denom = s_inv_denom;
    for (size_t col = tid; col < dv; col += decode_threads) {
        float acc = 0.0f;
        for (size_t s = 0; s < num_splits; ++s) {
            const float sc = s_scales[s];
            if (sc > 0.0f) acc += pv[s * dv + col] * sc;
        }
        out_row[col] = from_float<T>(acc * inv_denom);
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
            bool use_mma = false;
            if constexpr (!std::is_same_v<T, float>) {
                use_mma = heads_per_kv >= 4 && reinterpret_cast<uintptr_t>(v) % alignof(uint4) == 0 &&
                          attention::has_tensor_cores();
                if (use_mma) {
                    const dim3 grid(tiles, nkvhead, CEIL(heads_per_kv, mma_heads));
                    auto kernel = d == 64 ? tensor_decode_attention_tiles<T, 64, PAGED>
                                          : tensor_decode_attention_tiles<T, 128, PAGED>;
                    kernel<<<grid, decode_threads>>>(partials, query, keys, values, nkvhead, heads_per_kv,
                                                     total_len, scale, page_ids, page_size);
                }
            }
            if (!use_mma) {
                const dim3 grid(tiles, nkvhead * CEIL(heads_per_kv, decode_heads_per_block));
                auto kernel = d == 64 ? grouped_decode_attention_tiles<T, 64, PAGED>
                                      : grouped_decode_attention_tiles<T, 128, PAGED>;
                kernel<<<grid, decode_threads>>>(partials, query, keys, values, nkvhead, heads_per_kv,
                                                 total_len, scale, page_ids, page_size);
            }
        } else if (nhead > nkvhead && d == 256 && dv == 256 &&
                   (addresses | reinterpret_cast<uintptr_t>(v)) % alignof(uint4) == 0) {
            const size_t heads_per_kv = nhead / nkvhead;
            bool use_mma = false;
            if constexpr (!std::is_same_v<T, float>) {
                use_mma = heads_per_kv >= 4 && attention::has_tensor_cores();
                if (use_mma) {
                    const dim3 grid(tiles, nkvhead, CEIL(heads_per_kv, mma_heads));
                    tensor_decode_attention_256_eager<T, PAGED><<<grid, decode_threads>>>(
                        partials, query, keys, values, nkvhead, heads_per_kv, total_len, scale, page_ids, page_size);
                }
            }
            if (!use_mma) {
                decode_attention_tiles<T, PAGED><<<dim3(tiles, nhead), decode_threads>>>(
                    partials, query, keys, values, nkvhead, d, dv, total_len, scale, page_ids, page_size);
            }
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

void paged_decode_attention_device(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    float *partials, wginferDataType_t type, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    const size_t *total_len_ptr, float scale, const int32_t *page_ids, size_t page_size,
    size_t max_splits, wginferStream_t stream) {
    CHECK_ARGUMENT(max_splits > 0 && max_splits <= 128,
                   "paged_decode_attention_device: max_splits must be in [1, 128]");
    CHECK_ARGUMENT(page_ids != nullptr && page_size > 0,
                   "paged_decode_attention_device: requires valid page_ids and positive page_size");
    if (nhead == 0 || nkvhead == 0 || d == 0 || dv == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        const T *query = reinterpret_cast<const T *>(q);
        const T *keys = reinterpret_cast<const T *>(k_cache);
        const T *values = reinterpret_cast<const T *>(v_cache);
        const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache);
        if (nhead > nkvhead && d == dv && (d == 64 || d == 128) && addresses % alignof(DecodePack<T>) == 0) {
            const size_t heads_per_kv = nhead / nkvhead;
            bool use_mma = false;
            if constexpr (!std::is_same_v<T, float>) {
                use_mma = heads_per_kv >= 4 && reinterpret_cast<uintptr_t>(v_cache) % alignof(uint4) == 0 &&
                          attention::has_tensor_cores();
                if (use_mma) {
                    const dim3 grid(nkvhead, max_splits, CEIL(heads_per_kv, mma_heads));
                    auto kernel = d == 64 ? tensor_decode_attention_splits<T, 64>
                                          : tensor_decode_attention_splits<T, 128>;
                    kernel<<<grid, decode_threads, 0, cuda_stream>>>(
                        partials, query, keys, values, nkvhead, heads_per_kv, total_len_ptr, scale, page_ids,
                        page_size);
                }
            }
            if (!use_mma) {
                const dim3 grid(max_splits, nkvhead * CEIL(heads_per_kv, decode_heads_per_block));
                auto kernel = d == 64 ? grouped_decode_attention_splits<T, 64>
                                      : grouped_decode_attention_splits<T, 128>;
                kernel<<<grid, decode_threads, 0, cuda_stream>>>(
                    partials, query, keys, values, nkvhead, heads_per_kv, total_len_ptr, scale, page_ids, page_size);
            }
        } else {
            const size_t smem_bytes = dv * sizeof(float);
            decode_attention_splits<T><<<dim3(max_splits, nhead), decode_threads, smem_bytes, cuda_stream>>>(
                partials, query, keys, values, nkvhead, d, dv, total_len_ptr, scale, page_ids, page_size);
        }
        CUDA_CHECK(cudaGetLastError());
        merge_decode_attention_device<T><<<dim3(nhead, CEIL(dv, static_cast<size_t>(32))),
                                           merge_threads, 0, cuda_stream>>>(
            reinterpret_cast<T *>(attn_val), partials, total_len_ptr, max_splits, dv);
    };
    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

void contiguous_decode_attention_device(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    float *partials, wginferDataType_t type, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    const size_t *total_len_ptr, float scale, size_t max_splits, wginferStream_t stream,
    const std::byte *gate) {
    CHECK_ARGUMENT(max_splits > 0 && max_splits <= 128,
                   "contiguous_decode_attention_device: max_splits must be in [1, 128]");
    if (nhead == 0 || nkvhead == 0 || d == 0 || dv == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        const T *query = reinterpret_cast<const T *>(q);
        const T *keys = reinterpret_cast<const T *>(k_cache);
        const T *values = reinterpret_cast<const T *>(v_cache);
        const auto addresses =
            reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache) |
            reinterpret_cast<uintptr_t>(v_cache);
        bool launched_mma = false;
        if constexpr (!std::is_same_v<T, float>) {
            const size_t heads_per_kv = nhead / nkvhead;
            if (nhead > nkvhead && heads_per_kv >= 4 && d == dv && (d == 64 || d == 128 || d == 256) &&
                addresses % alignof(uint4) == 0 && attention::has_tensor_cores()) {
                const dim3 grid(nkvhead, max_splits, CEIL(heads_per_kv, mma_heads));
                auto kernel = d == 64 ? tensor_decode_attention_splits<T, 64, false>
                            : (d == 128 ? tensor_decode_attention_splits<T, 128, false>
                                        : tensor_decode_attention_splits<T, 256, false>);
                kernel<<<grid, decode_threads, 0, cuda_stream>>>(
                    partials, query, keys, values, nkvhead, heads_per_kv, total_len_ptr, scale, nullptr, 0);
                launched_mma = true;
            }
        }
        if (!launched_mma) {
            const size_t smem_bytes = dv * sizeof(float);
            decode_attention_splits<T, false><<<dim3(max_splits, nhead), decode_threads, smem_bytes, cuda_stream>>>(
                partials, query, keys, values, nkvhead, d, dv, total_len_ptr, scale, nullptr, 0);
        }
        CUDA_CHECK(cudaGetLastError());
        merge_decode_attention_device<T><<<dim3(nhead, CEIL(dv, static_cast<size_t>(32))),
                                           merge_threads, 0, cuda_stream>>>(
            reinterpret_cast<T *>(attn_val), partials, total_len_ptr, max_splits, dv,
            reinterpret_cast<const T *>(gate));
    };
    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CUDA_CHECK(cudaGetLastError());
}

void batched_paged_decode_attention(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    const int32_t *page_tables, const int32_t *total_lens, wginferDataType_t type,
    size_t batch, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    size_t max_pages, size_t page_size, size_t max_total_len, float scale,
    wginferStream_t stream) {
    if (batch == 0 || nhead == 0 || nkvhead == 0 || d == 0 || dv == 0 || max_total_len == 0) {
        return;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    size_t num_splits = 1;
    if (max_total_len > 128 && batch * nhead < 64) {
        const size_t desired = CEIL(max_total_len, static_cast<size_t>(128));
        const size_t cap = std::max<size_t>(1, static_cast<size_t>(1024) / (batch * nhead));
        num_splits = std::min<size_t>(32, std::min(desired, cap));
    }

    float *partials_v = nullptr;
    float *partials_stats = nullptr;
    if (num_splits > 1) {
        partials_v = decode_partials(batch * nhead, num_splits, dv);
        partials_stats = partials_v + batch * nhead * num_splits * dv;
    }

    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        T *out = reinterpret_cast<T *>(attn_val);
        const T *query = reinterpret_cast<const T *>(q);
        const T *keys = reinterpret_cast<const T *>(k_cache);
        const T *values = reinterpret_cast<const T *>(v_cache);
        const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache);
        if (nhead > nkvhead && d == dv && (d == 64 || d == 128) && (addresses % alignof(DecodePack<T>) == 0)) {
            const size_t heads_per_kv = nhead / nkvhead;
            const dim3 grid(
                static_cast<unsigned>(num_splits),
                static_cast<unsigned>(nkvhead * CEIL(heads_per_kv, static_cast<size_t>(decode_heads_per_block))),
                static_cast<unsigned>(batch));
            auto kernel = d == 64 ? batched_grouped_paged_decode_splits_kernel<T, 64>
                                  : batched_grouped_paged_decode_splits_kernel<T, 128>;
            kernel<<<grid, decode_threads, 0, cuda_stream>>>(
                out, partials_v, partials_stats, query, keys, values, page_tables, total_lens,
                nkvhead, heads_per_kv, max_pages, page_size, scale);
        } else {
            const size_t smem_bytes = (d + dv) * sizeof(float);
            CHECK_ARGUMENT(smem_bytes <= 48 * 1024,
                           "batched_paged_decode_attention: head dimensions exceed shared memory budget");
            const dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(nhead),
                            static_cast<unsigned>(batch));
            batched_paged_decode_splits_kernel<T><<<grid, decode_threads, smem_bytes, cuda_stream>>>(
                out, partials_v, partials_stats, query, keys, values, page_tables, total_lens,
                nhead, nkvhead, d, dv, max_pages, page_size, scale);
        }
        CUDA_CHECK(cudaGetLastError());
        if (num_splits > 1) {
            const dim3 merge_grid(static_cast<unsigned>(nhead), static_cast<unsigned>(batch));
            batched_merge_decode_kernel<T><<<merge_grid, decode_threads, 0, cuda_stream>>>(
                out, partials_v, partials_stats, num_splits, dv);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    switch (type) {
    case WGINFER_DTYPE_F32: launch(static_cast<float *>(nullptr)); break;
    case WGINFER_DTYPE_F16: launch(static_cast<half *>(nullptr)); break;
    case WGINFER_DTYPE_BF16: launch(static_cast<__nv_bfloat16 *>(nullptr)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace wginfer::ops::nvidia
