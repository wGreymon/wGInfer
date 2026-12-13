#include "self_attention_nvidia.cuh"
#include "tensor_attention.cuh"

#include "../../../core/context/context.hpp"
#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <algorithm>
#include <mma.h>
#include <type_traits>

namespace wginfer::ops::nvidia {
namespace {

constexpr int query_rows = 16;
constexpr int key_rows = 64;
constexpr int block_threads = 128;
constexpr int lanes_per_query = block_threads / query_rows;
constexpr int skew = attention::row_padding;

// Each group of eight lanes owns one query's running maximum and denominator.
template <typename T>
__device__ void update_weights(float *scores, T *weights, float &maximum, float &denominator, float *row_factor,
                               int visible, float scale) {
    constexpr int lanes = lanes_per_query;
    const int lane = threadIdx.x % lanes;
    const int row = threadIdx.x / lanes;
    scores += row * key_rows;
    weights += row * key_rows;
    const float before = maximum;
    for (int col = lane; col < visible; col += lanes) maximum = fmaxf(maximum, scores[col] * scale);
    for (int delta = lanes / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, lanes));
    }
    const float rescale = isfinite(before) && isfinite(maximum) ? expf(before - maximum) : 0.0f;
    float sum = 0.0f;
    for (int col = lane; col < key_rows; col += lanes) {
        const float weight = col < visible && isfinite(maximum) ? expf(scores[col] * scale - maximum) : 0.0f;
        scores[col] = weight;
        weights[col] = from_float<T>(weight);
        sum += weight;
    }
    for (int delta = lanes / 2; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta, lanes);
    if (lane == 0) {
        denominator = denominator * rescale + sum;
        row_factor[row] = rescale;
    }
}

template <typename T>
__global__ void prefill_attention_kernel(T *out, const T *q, const T *k, const T *v,
                                         size_t queries, size_t heads, size_t kv_heads, int d, int dv,
                                         size_t keys, float scale, const int32_t *pages, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    namespace mma = nvcuda::wmma;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const size_t head = blockIdx.y;
    const size_t kv_head = head / (heads / kv_heads);
    const size_t query_start = static_cast<size_t>(blockIdx.x) * query_rows;
    const int query_count = static_cast<int>(min(queries - query_start, static_cast<size_t>(query_rows)));
    const size_t history = keys - queries + query_start;
    const size_t limit = history + query_count;

    extern __shared__ __align__(32) unsigned char storage[];
    T *query_tile = reinterpret_cast<T *>(storage);
    T *kv_tile = query_tile + query_rows * (d + skew);  // K and V use this space in successive phases.
    T *weights = kv_tile + key_rows * (max(d, dv) + skew);
    float *scores = reinterpret_cast<float *>(weights + query_rows * key_rows);
    float *numerators = scores + query_rows * key_rows;
    __shared__ size_t rows[key_rows];
    __shared__ float row_factor[query_rows];

    attention::stage_rows<block_threads>(query_tile, q, d, query_count, query_rows, nullptr, query_start * heads + head, heads);
    for (int i = tid; i < query_rows * dv; i += block_threads) numerators[i] = 0.0f;
    float maximum = -INFINITY;
    float denominator = 0.0f;

    for (size_t start = 0; start < limit; start += key_rows) {
        const int count = static_cast<int>(min(limit - start, static_cast<size_t>(key_rows)));
        if (tid < count) {
            const size_t logical = start + tid;
            const size_t physical = pages ? static_cast<size_t>(pages[logical / page_size]) * page_size
                                            + logical % page_size : logical;
            rows[tid] = physical * kv_heads + kv_head;
        }
        __syncthreads();
        attention::stage_rows<block_threads>(kv_tile, k, d, count, key_rows, rows);
        __syncthreads();

        mma::fragment<mma::accumulator, 16, 16, 16, float> dot;
        mma::fill_fragment(dot, 0.0f);
        for (int depth = 0; depth < d; depth += 16) {
            mma::fragment<mma::matrix_a, 16, 16, 16, T, mma::row_major> a;
            mma::fragment<mma::matrix_b, 16, 16, 16, T, mma::col_major> b;
            mma::load_matrix_sync(a, query_tile + depth, d + skew);
            mma::load_matrix_sync(b, kv_tile + warp * 16 * (d + skew) + depth, d + skew);
            mma::mma_sync(dot, a, b, dot);
        }
        mma::store_matrix_sync(scores + warp * 16, dot, key_rows, mma::mem_row_major);
        __syncthreads();

        // The last query sees up to limit. Earlier queries see one fewer key per row.
        const auto first_row_keys = static_cast<ptrdiff_t>(limit - start) - (query_count - 1);
        const int first_visible = static_cast<int>(min(first_row_keys, static_cast<ptrdiff_t>(key_rows)));
        const int row = tid / lanes_per_query;
        update_weights(scores, weights, maximum, denominator, row_factor, min(count, first_visible + row), scale);
        attention::stage_rows<block_threads>(kv_tile, v, dv, count, key_rows, rows);
        __syncthreads();
        for (int i = tid; i < query_rows * dv; i += block_threads) numerators[i] *= row_factor[i / dv];
        __syncthreads();

        if (first_visible >= key_rows) {
            for (int col = warp * 16; col < dv; col += (block_threads / 32) * 16) {
                mma::fragment<mma::accumulator, 16, 16, 16, float> sum;
                mma::load_matrix_sync(sum, numerators + col, dv, mma::mem_row_major);
                for (int key = 0; key < key_rows; key += 16) {
                    mma::fragment<mma::matrix_a, 16, 16, 16, T, mma::row_major> p;
                    mma::fragment<mma::matrix_b, 16, 16, 16, T, mma::row_major> value;
                    mma::load_matrix_sync(p, weights + key, key_rows);
                    mma::load_matrix_sync(value, kv_tile + key * (dv + skew) + col, dv + skew);
                    mma::mma_sync(sum, p, value, sum);
                }
                mma::store_matrix_sync(numerators + col, sum, dv, mma::mem_row_major);
            }
        } else {
            // Masked V may contain NaN or infinity. Visit only the visible values on the diagonal.
            for (int i = tid; i < query_count * dv; i += block_threads) {
                const int r = i / dv;
                float sum = numerators[i];
                for (int key = 0; key < min(count, first_visible + r); ++key) {
                    sum += scores[r * key_rows + key] * to_float(kv_tile[key * (dv + skew) + i % dv]);
                }
                numerators[i] = sum;
            }
        }
        __syncthreads();
    }
    if (tid % lanes_per_query == 0) row_factor[tid / lanes_per_query] = denominator;
    __syncthreads();
    for (int i = tid; i < query_count * dv; i += block_threads) {
        const int row = i / dv;
        out[((query_start + row) * heads + head) * dv + i % dv] =
            from_float<T>(row_factor[row] > 0.0f ? numerators[i] / row_factor[row] : 0.0f);
    }
#endif
}

constexpr int warp_query_rows = 16;
constexpr int block_query_rows = (block_threads / 32) * warp_query_rows;

#if __CUDA_ARCH__ >= 800
constexpr int warp_tile_keys = 32;

// A lane owns two adjacent columns in each of two rows of an m16n8 accumulator.
// The corresponding m16k16 A fragment packs those pairs from two adjacent n8 tiles.
template <typename T>
__device__ __forceinline__ uint32_t pack_weights(float first, float second) {
    uint32_t result;
    if constexpr (std::is_same_v<T, half>) {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(first), "f"(second));
    } else {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(first), "f"(second));
    }
    return result;
}

// Each four-lane subgroup reduces one query row and rescales its preceding KV tiles.
__device__ __forceinline__ float warp_row_weights(float scores[][4], int element, int pair_col, int visible,
                                                  float exp2_scale, float &maximum, float &denominator) {
    float next = maximum;
#pragma unroll
    for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float &score = scores[tile][element + c];
            score = tile * 8 + pair_col + c < visible ? score * exp2_scale : -INFINITY;
            next = fmaxf(next, score);
        }
    }
    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1, 4));
    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2, 4));
    const float factor = isfinite(next) ? exp2f(maximum - next) : 0.0f;
    maximum = next;
    float sum = 0.0f;
#pragma unroll
    for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float &weight = scores[tile][element + c];
            weight = isfinite(next) ? exp2f(weight - next) : 0.0f;
            sum += weight;
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
    sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
    denominator = denominator * factor + sum;
    return factor;
}
#endif

// Four warps share staged K/V rows. Each warp owns its queries, softmax and output
// fragments for the entire KV traversal, with no cross-warp reduction.
template <typename T, int WIDTH>
__global__ void prefill_query_tiles(T *out, const T *q, const T *k, const T *v,
                                    size_t queries, size_t heads, size_t kv_heads, size_t keys,
                                    float scale, const int32_t *pages, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    constexpr int stride = WIDTH + skew;
    constexpr int packs = WIDTH / (sizeof(uint4) / sizeof(T));
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = lane / 4;
    const int pair_col = (lane % 4) * 2;
    const size_t block_start = static_cast<size_t>(blockIdx.x) * block_query_rows;
    const size_t warp_start = block_start + warp * warp_query_rows;
    const size_t head = blockIdx.y;
    const size_t kv_head = head / (heads / kv_heads);
    const size_t history = keys - queries;
    const size_t limit = history + min(queries, block_start + block_query_rows);
    const float exp2_scale = scale * 1.4426950408889634f;
    __shared__ __align__(16) T key_tile[warp_tile_keys][stride];
    __shared__ __align__(16) T value_tile[warp_tile_keys][stride];
    __shared__ size_t physical_rows[warp_tile_keys];
    __shared__ float diagonal_weights[block_query_rows][warp_tile_keys];

    uint4 query[WIDTH / 16] = {};
#pragma unroll
    for (int depth = 0; depth < WIDTH / 16; ++depth) {
        const size_t first = warp_start + row;
        const int col = depth * 16 + pair_col;
        if (first < queries) {
            const T *src = q + (first * heads + head) * WIDTH + col;
            query[depth].x = *reinterpret_cast<const uint32_t *>(src);
            query[depth].z = *reinterpret_cast<const uint32_t *>(src + 8);
        }
        if (first + 8 < queries) {
            const T *src = q + ((first + 8) * heads + head) * WIDTH + col;
            query[depth].y = *reinterpret_cast<const uint32_t *>(src);
            query[depth].w = *reinterpret_cast<const uint32_t *>(src + 8);
        }
    }
    float numerator[WIDTH / 8][4] = {};
    float maximum[2] = {-INFINITY, -INFINITY};
    float denominator[2] = {};
    for (size_t start = 0; start < limit; start += warp_tile_keys) {
        const int count = static_cast<int>(min(limit - start, static_cast<size_t>(warp_tile_keys)));
        if (pages) {
            if (threadIdx.x < count) {
                const size_t logical = start + threadIdx.x;
                physical_rows[threadIdx.x] = static_cast<size_t>(pages[logical / page_size]) * page_size
                                           + logical % page_size;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < warp_tile_keys * packs; i += block_threads) {
            const int key = i / packs;
            const int col = (i % packs) * (WIDTH / packs);
            uint4 k_pack{}, v_pack{};
            if (key < count) {
                const size_t physical = pages ? physical_rows[key] : start + key;
                const size_t offset = (physical * kv_heads + kv_head) * WIDTH + col;
                k_pack = *reinterpret_cast<const uint4 *>(k + offset);
                v_pack = *reinterpret_cast<const uint4 *>(v + offset);
            }
            *reinterpret_cast<uint4 *>(&key_tile[key][col]) = k_pack;
            *reinterpret_cast<uint4 *>(&value_tile[key][col]) = v_pack;
        }
        __syncthreads();
        if (warp_start < queries && start < history + warp_start + warp_query_rows) {
            float scores[warp_tile_keys / 8][4] = {};
#pragma unroll
            for (int depth = 0; depth < WIDTH / 16; ++depth) {
#pragma unroll
                for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                    const auto b = attention::load_b_fragment<false>(&key_tile[tile * 8 + lane % 8][depth * 16 + (lane / 8 % 2) * 8]);
                    attention::mma_tile<T>(scores[tile], query[depth], b);
                }
            }
            int visible[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const size_t end = history + warp_start + row + r * 8 + 1;
                visible[r] = end > start ? static_cast<int>(min(end - start, static_cast<size_t>(count))) : 0;
                const float factor = warp_row_weights(scores, r * 2, pair_col, visible[r], exp2_scale,
                                                      maximum[r], denominator[r]);
#pragma unroll
                for (int tile = 0; tile < WIDTH / 8; ++tile) {
                    numerator[tile][r * 2] *= factor;
                    numerator[tile][r * 2 + 1] *= factor;
                }
            }
            if (start + count <= history + warp_start + 1) {
#pragma unroll
                for (int key = 0; key < warp_tile_keys; key += 16) {
                    const auto &lo = scores[key / 8];
                    const auto &hi = scores[key / 8 + 1];
                    const uint4 p = make_uint4(pack_weights<T>(lo[0], lo[1]), pack_weights<T>(lo[2], lo[3]),
                                               pack_weights<T>(hi[0], hi[1]), pack_weights<T>(hi[2], hi[3]));
#pragma unroll
                    for (int tile = 0; tile < WIDTH / 8; ++tile) {
                        const auto b = attention::load_b_fragment<true>(&value_tile[key + lane % 16][tile * 8]);
                        attention::mma_tile<T>(numerator[tile], p, b);
                    }
                }
            } else {
                // A zero weight times a masked NaN or infinity would poison earlier queries.
                // This warp's diagonal tile visits only the visible prefix of each row.
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    auto *weights = diagonal_weights[warp * warp_query_rows + row + r * 8];
#pragma unroll
                    for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                        weights[tile * 8 + pair_col] = scores[tile][r * 2];
                        weights[tile * 8 + pair_col + 1] = scores[tile][r * 2 + 1];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const auto *weights = diagonal_weights[warp * warp_query_rows + row + r * 8];
                    for (int key = 0; key < visible[r]; ++key) {
                        const float weight = weights[key];
#pragma unroll
                        for (int tile = 0; tile < WIDTH / 8; ++tile) {
                            const int col = tile * 8 + pair_col;
                            numerator[tile][r * 2] += weight * to_float(value_tile[key][col]);
                            numerator[tile][r * 2 + 1] += weight * to_float(value_tile[key][col + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t logical = warp_start + row + r * 8;
        if (logical < queries) {
            T *dst = out + (logical * heads + head) * WIDTH + pair_col;
            const bool valid = denominator[r] > 0.0f;
            const float inverse = valid ? 1.0f / denominator[r] : 0.0f;
#pragma unroll
            for (int tile = 0; tile < WIDTH / 8; ++tile) {
                dst[tile * 8] = from_float<T>(valid ? numerator[tile][r * 2] * inverse : 0.0f);
                dst[tile * 8 + 1] = from_float<T>(valid ? numerator[tile][r * 2 + 1] * inverse : 0.0f);
            }
        }
    }
#endif
}

template <typename T>
__global__ void prefill_query_tiles_256(T *out, const T *q, const T *k, const T *v,
                                        size_t queries, size_t heads, size_t kv_heads, size_t keys,
                                        float scale, const int32_t *pages, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    constexpr int kHeadDim = 256;
    constexpr int kHalfDim = 128;
    constexpr int kBlockQueryRows = 2 * warp_query_rows;
    constexpr int kStride = kHeadDim + skew;
    constexpr int kPacks = kHeadDim / (sizeof(uint4) / sizeof(T));
    const int warp = threadIdx.x / 32;
    const int qg = warp / 2;
    const int d_half = warp % 2;
    const int d_offset = d_half * kHalfDim;
    const int lane = threadIdx.x % 32;
    const int row = lane / 4;
    const int pair_col = (lane % 4) * 2;
    const size_t block_start = static_cast<size_t>(blockIdx.x) * kBlockQueryRows;
    const size_t warp_start = block_start + qg * warp_query_rows;
    const size_t head = blockIdx.y;
    const size_t kv_head = head / (heads / kv_heads);
    const size_t history = keys - queries;
    const size_t limit = history + min(queries, block_start + kBlockQueryRows);
    const float exp2_scale = scale * 1.4426950408889634f;
    __shared__ __align__(16) T key_tile[warp_tile_keys][kStride];
    __shared__ __align__(16) T value_tile[warp_tile_keys][kStride];
    __shared__ size_t physical_rows[warp_tile_keys];
    // Reused per tile: first exchanges QK^T partial dot products between d_half=0 and d_half=1,
    // then stores each warp's softmax weights for diagonal-tile scalar PV accumulation.
    __shared__ float half_scores[2][2][warp_query_rows][warp_tile_keys];

    uint4 query[kHalfDim / 16] = {};
#pragma unroll
    for (int depth = 0; depth < kHalfDim / 16; ++depth) {
        const size_t first = warp_start + row;
        const int col = d_offset + depth * 16 + pair_col;
        if (first < queries) {
            const T *src = q + (first * heads + head) * kHeadDim + col;
            query[depth].x = *reinterpret_cast<const uint32_t *>(src);
            query[depth].z = *reinterpret_cast<const uint32_t *>(src + 8);
        }
        if (first + 8 < queries) {
            const T *src = q + ((first + 8) * heads + head) * kHeadDim + col;
            query[depth].y = *reinterpret_cast<const uint32_t *>(src);
            query[depth].w = *reinterpret_cast<const uint32_t *>(src + 8);
        }
    }
    float numerator[kHalfDim / 8][4] = {};
    float maximum[2] = {-INFINITY, -INFINITY};
    float denominator[2] = {};
    for (size_t start = 0; start < limit; start += warp_tile_keys) {
        const int count = static_cast<int>(min(limit - start, static_cast<size_t>(warp_tile_keys)));
        if (pages) {
            if (threadIdx.x < count) {
                const size_t logical = start + threadIdx.x;
                physical_rows[threadIdx.x] = static_cast<size_t>(pages[logical / page_size]) * page_size
                                           + logical % page_size;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < warp_tile_keys * kPacks; i += block_threads) {
            const int key = i / kPacks;
            const int col = (i % kPacks) * (kHeadDim / kPacks);
            uint4 k_pack{}, v_pack{};
            if (key < count) {
                const size_t physical = pages ? physical_rows[key] : start + key;
                const size_t offset = (physical * kv_heads + kv_head) * kHeadDim + col;
                k_pack = *reinterpret_cast<const uint4 *>(k + offset);
                v_pack = *reinterpret_cast<const uint4 *>(v + offset);
            }
            *reinterpret_cast<uint4 *>(&key_tile[key][col]) = k_pack;
            *reinterpret_cast<uint4 *>(&value_tile[key][col]) = v_pack;
        }
        __syncthreads();
        const bool active = warp_start < queries && start < history + warp_start + warp_query_rows;
        float scores[warp_tile_keys / 8][4] = {};
        if (active) {
#pragma unroll
            for (int depth = 0; depth < kHalfDim / 16; ++depth) {
#pragma unroll
                for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                    const auto b = attention::load_b_fragment<false>(
                        &key_tile[tile * 8 + lane % 8][d_offset + depth * 16 + (lane / 8 % 2) * 8]);
                    attention::mma_tile<T>(scores[tile], query[depth], b);
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                    half_scores[qg][d_half][row + r * 8][tile * 8 + pair_col] = scores[tile][r * 2];
                    half_scores[qg][d_half][row + r * 8][tile * 8 + pair_col + 1] = scores[tile][r * 2 + 1];
                }
            }
        }
        __syncthreads();
        if (active) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                    scores[tile][r * 2] += half_scores[qg][d_half ^ 1][row + r * 8][tile * 8 + pair_col];
                    scores[tile][r * 2 + 1] += half_scores[qg][d_half ^ 1][row + r * 8][tile * 8 + pair_col + 1];
                }
            }
        }
        __syncthreads();
        if (active) {
            int visible[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const size_t end = history + warp_start + row + r * 8 + 1;
                visible[r] = end > start ? static_cast<int>(min(end - start, static_cast<size_t>(count))) : 0;
                const float factor = warp_row_weights(scores, r * 2, pair_col, visible[r], exp2_scale,
                                                      maximum[r], denominator[r]);
#pragma unroll
                for (int tile = 0; tile < kHalfDim / 8; ++tile) {
                    numerator[tile][r * 2] *= factor;
                    numerator[tile][r * 2 + 1] *= factor;
                }
            }
            if (start + count <= history + warp_start + 1) {
#pragma unroll
                for (int key = 0; key < warp_tile_keys; key += 16) {
                    const auto &lo = scores[key / 8];
                    const auto &hi = scores[key / 8 + 1];
                    const uint4 p = make_uint4(pack_weights<T>(lo[0], lo[1]), pack_weights<T>(lo[2], lo[3]),
                                               pack_weights<T>(hi[0], hi[1]), pack_weights<T>(hi[2], hi[3]));
#pragma unroll
                    for (int tile = 0; tile < kHalfDim / 8; ++tile) {
                        const auto b = attention::load_b_fragment<true>(
                            &value_tile[key + lane % 16][d_offset + tile * 8]);
                        attention::mma_tile<T>(numerator[tile], p, b);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    auto *weights = half_scores[qg][d_half][row + r * 8];
#pragma unroll
                    for (int tile = 0; tile < warp_tile_keys / 8; ++tile) {
                        weights[tile * 8 + pair_col] = scores[tile][r * 2];
                        weights[tile * 8 + pair_col + 1] = scores[tile][r * 2 + 1];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const auto *weights = half_scores[qg][d_half][row + r * 8];
                    for (int key = 0; key < visible[r]; ++key) {
                        const float weight = weights[key];
#pragma unroll
                        for (int tile = 0; tile < kHalfDim / 8; ++tile) {
                            const int col = d_offset + tile * 8 + pair_col;
                            numerator[tile][r * 2] += weight * to_float(value_tile[key][col]);
                            numerator[tile][r * 2 + 1] += weight * to_float(value_tile[key][col + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t logical = warp_start + row + r * 8;
        if (logical < queries) {
            T *dst = out + (logical * heads + head) * kHeadDim + d_offset + pair_col;
            const bool valid = denominator[r] > 0.0f;
            const float inverse = valid ? 1.0f / denominator[r] : 0.0f;
#pragma unroll
            for (int tile = 0; tile < kHalfDim / 8; ++tile) {
                dst[tile * 8] = from_float<T>(valid ? numerator[tile][r * 2] * inverse : 0.0f);
                dst[tile * 8 + 1] = from_float<T>(valid ? numerator[tile][r * 2 + 1] * inverse : 0.0f);
            }
        }
    }
#endif
}

} // namespace

namespace attention {

bool has_tensor_cores() {
    const int device = core::context().runtime().deviceId();
    static thread_local int last_device = -1;
    static thread_local bool available = false;
    if (last_device != device) {
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, prefill_attention_kernel<half>));
        // PTX built for an older target can also be JIT-compiled on a newer GPU.
        available = attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
        last_device = device;
    }
    return available;
}

} // namespace attention

bool try_prefill_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
                           wginferDataType_t dtype, size_t queries, size_t heads, size_t kv_heads,
                           size_t d, size_t dv, size_t keys, float scale, const int32_t *pages, size_t page_size) {
    const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                         | reinterpret_cast<uintptr_t>(v);
    if ((dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) || queries > keys ||
        d % 16 || dv % 16 || addresses % alignof(uint4)) {
        return false;
    }
    if (!attention::has_tensor_cores()) return false;
    if (d == 256 && dv == 256) {
        constexpr size_t block_query_rows_256 = 2 * warp_query_rows;
        const dim3 blocks(CEIL(queries, block_query_rows_256), heads);
        auto launch_256 = [&](auto *typed) {
            using T = std::remove_pointer_t<decltype(typed)>;
            prefill_query_tiles_256<T><<<blocks, block_threads>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(q),
                reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v),
                queries, heads, kv_heads, keys, scale, pages, page_size);
        };
        if (dtype == WGINFER_DTYPE_BF16) launch_256(static_cast<__nv_bfloat16 *>(nullptr));
        else launch_256(static_cast<half *>(nullptr));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const size_t shared = sizeof(half) * (query_rows * (d + skew) + key_rows * (std::max(d, dv) + skew) + query_rows * key_rows)
                          + sizeof(float) * query_rows * (key_rows + dv);
    constexpr size_t static_bytes = key_rows * sizeof(size_t) + query_rows * sizeof(float);
    if (shared + static_bytes > 48 * 1024) return false;

    const dim3 grid(CEIL(queries, static_cast<size_t>(query_rows)), heads);
    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
        if (d == dv && (d == 64 || d == 128)) {
            const dim3 blocks(CEIL(queries, static_cast<size_t>(block_query_rows)), heads);
            auto kernel = d == 64 ? prefill_query_tiles<T, 64> : prefill_query_tiles<T, 128>;
            kernel<<<blocks, block_threads>>>(reinterpret_cast<T *>(out), reinterpret_cast<const T *>(q),
                reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v), queries, heads, kv_heads,
                keys, scale, pages, page_size);
            return;
        }
        prefill_attention_kernel<<<grid, block_threads, shared>>>(reinterpret_cast<T *>(out), reinterpret_cast<const T *>(q),
            reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v), queries, heads, kv_heads,
            static_cast<int>(d), static_cast<int>(dv), keys, scale, pages, page_size);
    };
    if (dtype == WGINFER_DTYPE_BF16) launch(static_cast<__nv_bfloat16 *>(nullptr));
    else launch(static_cast<half *>(nullptr));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace wginfer::ops::nvidia
