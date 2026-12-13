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
constexpr int warp_tile_keys = 32;

#if __CUDA_ARCH__ >= 800

__device__ __forceinline__ int swizzle_col_256(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint4 ldmatrix_x4_smem(uint32_t addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint4 ldmatrix_x4_trans_smem(uint32_t addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr)
                 : "memory");
    return r;
}

__device__ __forceinline__ void cp_async_16_smem(uint32_t smem_addr, const void *gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_src)
                 : "memory");
}

template <typename T, bool PAGED>
__device__ __forceinline__ void stage_kv_256_full_async(
    uint32_t tile_smem_base, const T *src_base, size_t tile_start,
    size_t kv_heads, size_t kv_head, const int32_t *pages, size_t page_size,
    size_t *physical_rows) {
    if constexpr (PAGED) {
        if (threadIdx.x < 64) {
            const size_t logical = tile_start + threadIdx.x;
            physical_rows[threadIdx.x] = static_cast<size_t>(pages[logical / page_size]) * page_size
                                       + logical % page_size;
        }
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane * 8;
    const T *ptr = src_base + ((tile_start + static_cast<size_t>(warp)) * kv_heads + kv_head) * 256 + col;
    const size_t step = 4 * kv_heads * 256;
#pragma unroll 2
    for (int r = 0; r < 16; ++r) {
        const int key_row = r * 4 + warp;
        const uint32_t dst_addr = tile_smem_base
                                + static_cast<uint32_t>(key_row * 512 + (swizzle_col_256(key_row, col) * 2));
        if constexpr (PAGED) {
            const size_t physical = physical_rows[key_row];
            cp_async_16_smem(dst_addr, src_base + (physical * kv_heads + kv_head) * 256 + col);
        } else {
            cp_async_16_smem(dst_addr, ptr);
            ptr += step;
        }
    }
}

template <typename T, bool PAGED>
__device__ __forceinline__ void stage_kv_256_tail_async(
    uint32_t tile_smem_base, T *tile_ptr, const T *src_base, size_t tile_start, int count,
    size_t kv_heads, size_t kv_head, const size_t *physical_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane * 8;
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        const int key_row = r * 4 + warp;
        const int swz_col = swizzle_col_256(key_row, col);
        if (key_row < count) {
            const size_t physical = PAGED ? physical_rows[key_row] : (tile_start + static_cast<size_t>(key_row));
            const uint32_t dst_addr = tile_smem_base + static_cast<uint32_t>(key_row * 512 + swz_col * 2);
            cp_async_16_smem(dst_addr, src_base + (physical * kv_heads + kv_head) * 256 + col);
        } else {
            *reinterpret_cast<uint4 *>(tile_ptr + key_row * 256 + swz_col) = make_uint4(0, 0, 0, 0);
        }
    }
}

template <typename T>
__device__ __forceinline__ bool tile_v_has_nonfinite(const T *v_tile) {
    constexpr uint32_t kExpMask = std::is_same_v<T, half> ? 0x7C00u : 0x7F80u;
    const uint4 *v_vec = reinterpret_cast<const uint4 *>(v_tile);
    int bad = 0;
#pragma unroll 4
    for (int i = threadIdx.x; i < (64 * 256) / 8; i += block_threads) {
        const uint4 u = v_vec[i];
        bad |= (((u.x & kExpMask) == kExpMask) | (((u.x >> 16) & kExpMask) == kExpMask));
        bad |= (((u.y & kExpMask) == kExpMask) | (((u.y >> 16) & kExpMask) == kExpMask));
        bad |= (((u.z & kExpMask) == kExpMask) | (((u.z >> 16) & kExpMask) == kExpMask));
        bad |= (((u.w & kExpMask) == kExpMask) | (((u.w >> 16) & kExpMask) == kExpMask));
    }
    return __syncthreads_or(bad) != 0;
}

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

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Each four-lane subgroup reduces one query row and rescales its preceding KV tiles.
template <int TILE_KEYS = warp_tile_keys, bool FAST_EXP2 = false>
__device__ __forceinline__ float warp_row_weights(float scores[][4], int element, int pair_col, int visible,
                                                  float exp2_scale, float &maximum, float &denominator) {
    float next = maximum;
#pragma unroll
    for (int tile = 0; tile < TILE_KEYS / 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float &score = scores[tile][element + c];
            score = tile * 8 + pair_col + c < visible ? score * exp2_scale : -INFINITY;
            next = fmaxf(next, score);
        }
    }
    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1, 4));
    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2, 4));
    float factor = 0.0f;
    if (isfinite(next)) {
        if constexpr (FAST_EXP2) {
            factor = fast_exp2f(maximum - next);
        } else {
            factor = exp2f(maximum - next);
        }
    }
    maximum = next;
    float sum = 0.0f;
#pragma unroll
    for (int tile = 0; tile < TILE_KEYS / 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float &weight = scores[tile][element + c];
            if (isfinite(next)) {
                if constexpr (FAST_EXP2) {
                    weight = fast_exp2f(weight - next);
                } else {
                    weight = exp2f(weight - next);
                }
            } else {
                weight = 0.0f;
            }
            sum += weight;
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
    sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
    denominator = denominator * factor + sum;
    return factor;
}

template <int TILE_KEYS = 64>
__device__ __forceinline__ float warp_row_weights_full(
    float scores[][4], int element, float exp2_scale, float &maximum, float &denominator) {
    float row_max = -INFINITY;
#pragma unroll
    for (int tile = 0; tile < TILE_KEYS / 8; ++tile) {
        row_max = fmaxf(row_max, scores[tile][element]);
        row_max = fmaxf(row_max, scores[tile][element + 1]);
    }
    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1, 4));
    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2, 4));
    const float next = fmaxf(maximum, row_max * exp2_scale);
    const bool valid = isfinite(next);
    const float factor = valid ? fast_exp2f(maximum - next) : 0.0f;
    maximum = next;
    float sum = 0.0f;
#pragma unroll
    for (int tile = 0; tile < TILE_KEYS / 8; ++tile) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float &w = scores[tile][element + c];
            w = valid ? fast_exp2f(fmaf(w, exp2_scale, -next)) : 0.0f;
            sum += w;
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

constexpr int block_threads_256 = 128;
constexpr int block_query_rows_256 = (block_threads_256 / 32) * warp_query_rows;
constexpr int tile_keys_256 = 64;
constexpr size_t smem_bytes_256 =
    sizeof(half) * (block_query_rows_256 * 256 + tile_keys_256 * 256 + tile_keys_256 * 256)
    + tile_keys_256 * sizeof(size_t);

template <typename T, bool PAGED>
__global__ __launch_bounds__(128, 1) void prefill_query_tiles_256(
    T *out, const T *q, const T *k, const T *v,
    size_t queries, size_t heads, size_t kv_heads, size_t keys,
    float scale, const int32_t *pages, size_t page_size) {
#if __CUDA_ARCH__ >= 800
    constexpr int kHeadDim = 256;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = lane / 4;
    const int pair_col = (lane % 4) * 2;
    const uint32_t queries_u = static_cast<uint32_t>(queries);
    const uint32_t heads_u = static_cast<uint32_t>(heads);
    const uint32_t kv_heads_u = static_cast<uint32_t>(kv_heads);
    const uint32_t keys_u = static_cast<uint32_t>(keys);
    const uint32_t head = blockIdx.x;
    const uint32_t q_block = gridDim.y - 1u - blockIdx.y;
    const uint32_t block_start = q_block * static_cast<uint32_t>(block_query_rows_256);
    const uint32_t warp_start = block_start + static_cast<uint32_t>(warp) * static_cast<uint32_t>(warp_query_rows);
    const uint32_t kv_head = head / (heads_u / kv_heads_u);
    const uint32_t history = keys_u - queries_u;
    const uint32_t limit = history + min(queries_u, block_start + static_cast<uint32_t>(block_query_rows_256));
    const uint32_t full_limit =
        (block_start + static_cast<uint32_t>(block_query_rows_256) <= queries_u)
            ? (((history + block_start + 1u) / static_cast<uint32_t>(tile_keys_256))
               * static_cast<uint32_t>(tile_keys_256))
            : 0u;
    const float exp2_scale = scale * 1.4426950408889634f;

    extern __shared__ __align__(16) unsigned char smem[];
    T *q_tile = reinterpret_cast<T *>(smem);
    T *k_tile = q_tile + block_query_rows_256 * kHeadDim;
    T *v_tile = k_tile + tile_keys_256 * kHeadDim;
    size_t *physical_rows = reinterpret_cast<size_t *>(v_tile + tile_keys_256 * kHeadDim);

    const uint32_t q_smem = static_cast<uint32_t>(__cvta_generic_to_shared(q_tile));

    // Prologue: stage 64 query rows via cp.async while prefetching the first K tile if full_limit > 0.
    {
        const int col = lane * 8;
#pragma unroll 2
        for (int r = 0; r < 16; ++r) {
            const int q_row = r * 4 + warp;
            const int swz_col = swizzle_col_256(q_row, col);
            const uint32_t logical_q = block_start + static_cast<uint32_t>(q_row);
            if (logical_q < queries_u) {
                const uint32_t dst_addr = q_smem + static_cast<uint32_t>(q_row * 512 + swz_col * 2);
                cp_async_16_smem(
                    dst_addr,
                    q + (static_cast<size_t>(logical_q) * heads_u + head) * kHeadDim + col);
            } else {
                *reinterpret_cast<uint4 *>(q_tile + q_row * kHeadDim + swz_col) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    if (full_limit > 0u) {
        const uint32_t k_smem = q_smem + static_cast<uint32_t>(block_query_rows_256 * kHeadDim * sizeof(T));
        stage_kv_256_full_async<T, PAGED>(k_smem, k, 0, kv_heads_u, kv_head, pages, page_size, physical_rows);
    }
    attention::cp_async_commit();
    attention::cp_async_wait<0>();
    __syncthreads();

    float numerator[kHeadDim / 8][4] = {};
    float maximum[2] = {-INFINITY, -INFINITY};
    float denominator[2] = {};

    // Loop 1: unmasked full 64-key tiles with FlashAttention-2 zero-spill 2-stage cp.async pipeline.
    for (uint32_t start = 0u; start < full_limit; start += static_cast<uint32_t>(tile_keys_256)) {
        const uint32_t k_smem = q_smem + static_cast<uint32_t>(block_query_rows_256 * kHeadDim * sizeof(T));
        const uint32_t v_smem = k_smem + static_cast<uint32_t>(tile_keys_256 * kHeadDim * sizeof(T));

        stage_kv_256_full_async<T, PAGED>(v_smem, v, start, kv_heads_u, kv_head, pages, page_size, physical_rows);
        attention::cp_async_commit();

        float scores[tile_keys_256 / 8][4] = {};
        {
            const uint32_t q_row_addr =
                q_smem + static_cast<uint32_t>((warp * warp_query_rows + (lane & 15)) * 512);
            const uint32_t lane_swz_mask = static_cast<uint32_t>((lane & 7) << 4);
            const uint32_t q_half_bytes = static_cast<uint32_t>((lane >> 4) * 16);
            const uint32_t k_base_addr =
                k_smem + static_cast<uint32_t>((((lane >> 4) * 8) + (lane & 7)) * 512);
            const uint32_t k_half_bytes = static_cast<uint32_t>(((lane >> 3) & 1) * 16);
#pragma unroll 1
            for (int depth = 0; depth < kHeadDim / 16; ++depth) {
                const uint32_t q_addr =
                    q_row_addr + ((static_cast<uint32_t>(depth * 32) + q_half_bytes) ^ lane_swz_mask);
                const uint4 a = ldmatrix_x4_smem(q_addr);
                const uint32_t k_col = (static_cast<uint32_t>(depth * 32) + k_half_bytes) ^ lane_swz_mask;
#pragma unroll
                for (int t2 = 0; t2 < tile_keys_256 / 16; ++t2) {
                    const uint4 b = ldmatrix_x4_smem(k_base_addr + static_cast<uint32_t>(t2 * 16 * 512) + k_col);
                    attention::mma_tile<T>(scores[2 * t2], a, make_uint2(b.x, b.y));
                    attention::mma_tile<T>(scores[2 * t2 + 1], a, make_uint2(b.z, b.w));
                }
            }
        }

        attention::cp_async_wait<0>();
        __syncthreads();

        const uint32_t next_start = start + static_cast<uint32_t>(tile_keys_256);
        if (next_start < full_limit) {
            stage_kv_256_full_async<T, PAGED>(k_smem, k, next_start, kv_heads_u, kv_head, pages, page_size, physical_rows);
            attention::cp_async_commit();
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float factor = warp_row_weights_full<tile_keys_256>(
                scores, r * 2, exp2_scale, maximum[r], denominator[r]);
#pragma unroll
            for (int d_tile = 0; d_tile < kHeadDim / 8; ++d_tile) {
                numerator[d_tile][r * 2] *= factor;
                numerator[d_tile][r * 2 + 1] *= factor;
            }
        }

        {
            const uint32_t v_base_addr = v_smem + static_cast<uint32_t>((lane & 15) * 512);
            const uint32_t v_half_bytes = static_cast<uint32_t>((lane >> 4) * 16);
            const uint32_t lane_swz_mask = static_cast<uint32_t>((lane & 7) << 4);
#pragma unroll
            for (int k16 = 0; k16 < tile_keys_256 / 16; ++k16) {
                const auto &lo = scores[2 * k16];
                const auto &hi = scores[2 * k16 + 1];
                const uint4 p = make_uint4(
                    pack_weights<T>(lo[0], lo[1]), pack_weights<T>(lo[2], lo[3]),
                    pack_weights<T>(hi[0], hi[1]), pack_weights<T>(hi[2], hi[3]));
                const uint32_t v_key_base = v_base_addr + static_cast<uint32_t>(k16 * 16 * 512);
#pragma unroll
                for (int d16 = 0; d16 < kHeadDim / 16; ++d16) {
                    const uint32_t v_col = (static_cast<uint32_t>(d16 * 32) + v_half_bytes) ^ lane_swz_mask;
                    const uint4 b = ldmatrix_x4_trans_smem(v_key_base + v_col);
                    attention::mma_tile<T>(numerator[2 * d16], p, make_uint2(b.x, b.y));
                    attention::mma_tile<T>(numerator[2 * d16 + 1], p, make_uint2(b.z, b.w));
                }
            }
        }

        if (next_start < full_limit) {
            attention::cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Loop 2: tail and causal diagonal tiles (non-pipelined to keep Loop 1 register footprint minimal).
    for (uint32_t start = full_limit; start < limit; start += static_cast<uint32_t>(tile_keys_256)) {
        const uint32_t k_smem = q_smem + static_cast<uint32_t>(block_query_rows_256 * kHeadDim * sizeof(T));
        const uint32_t v_smem = k_smem + static_cast<uint32_t>(tile_keys_256 * kHeadDim * sizeof(T));
        const int count = static_cast<int>(min(limit - start, static_cast<uint32_t>(tile_keys_256)));
        if constexpr (PAGED) {
            if (threadIdx.x < count) {
                const size_t logical = static_cast<size_t>(start) + threadIdx.x;
                physical_rows[threadIdx.x] = static_cast<size_t>(pages[logical / page_size]) * page_size
                                           + logical % page_size;
            }
            __syncthreads();
        }
        stage_kv_256_tail_async<T, PAGED>(k_smem, k_tile, k, start, count, kv_heads_u, kv_head, physical_rows);
        stage_kv_256_tail_async<T, PAGED>(v_smem, v_tile, v, start, count, kv_heads_u, kv_head, physical_rows);
        attention::cp_async_commit();
        attention::cp_async_wait<0>();
        __syncthreads();
        const bool v_has_nonfinite = tile_v_has_nonfinite(v_tile);

        const bool active = warp_start < queries_u && start < history + warp_start + static_cast<uint32_t>(warp_query_rows);
        float scores[tile_keys_256 / 8][4] = {};
        int visible[2] = {0, 0};
        if (active) {
            const uint32_t q_row_addr =
                q_smem + static_cast<uint32_t>((warp * warp_query_rows + (lane & 15)) * 512);
            const uint32_t lane_swz_mask = static_cast<uint32_t>((lane & 7) << 4);
            const uint32_t q_half_bytes = static_cast<uint32_t>((lane >> 4) * 16);
            const uint32_t k_base_addr =
                k_smem + static_cast<uint32_t>((((lane >> 4) * 8) + (lane & 7)) * 512);
            const uint32_t k_half_bytes = static_cast<uint32_t>(((lane >> 3) & 1) * 16);
#pragma unroll 1
            for (int depth = 0; depth < kHeadDim / 16; ++depth) {
                const uint32_t q_addr =
                    q_row_addr + ((static_cast<uint32_t>(depth * 32) + q_half_bytes) ^ lane_swz_mask);
                const uint4 a = ldmatrix_x4_smem(q_addr);
                const uint32_t k_col = (static_cast<uint32_t>(depth * 32) + k_half_bytes) ^ lane_swz_mask;
#pragma unroll
                for (int t2 = 0; t2 < tile_keys_256 / 16; ++t2) {
                    const uint4 b = ldmatrix_x4_smem(k_base_addr + static_cast<uint32_t>(t2 * 16 * 512) + k_col);
                    attention::mma_tile<T>(scores[2 * t2], a, make_uint2(b.x, b.y));
                    attention::mma_tile<T>(scores[2 * t2 + 1], a, make_uint2(b.z, b.w));
                }
            }

#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t end = history + warp_start + static_cast<uint32_t>(row + r * 8 + 1);
                visible[r] = end > start ? static_cast<int>(min(end - start, static_cast<uint32_t>(count))) : 0;
                const float factor = warp_row_weights<tile_keys_256, true>(
                    scores, r * 2, pair_col, visible[r], exp2_scale, maximum[r], denominator[r]);
#pragma unroll
                for (int d_tile = 0; d_tile < kHeadDim / 8; ++d_tile) {
                    numerator[d_tile][r * 2] *= factor;
                    numerator[d_tile][r * 2 + 1] *= factor;
                }
            }
        }
        if (v_has_nonfinite) {
            __syncthreads();
        }
        if (active) {
            if (!v_has_nonfinite || start + static_cast<uint32_t>(count) <= history + warp_start + 1u) {
                const uint32_t v_base_addr = v_smem + static_cast<uint32_t>((lane & 15) * 512);
                const uint32_t v_half_bytes = static_cast<uint32_t>((lane >> 4) * 16);
                const uint32_t lane_swz_mask = static_cast<uint32_t>((lane & 7) << 4);
#pragma unroll
                for (int k16 = 0; k16 < tile_keys_256 / 16; ++k16) {
                    const auto &lo = scores[2 * k16];
                    const auto &hi = scores[2 * k16 + 1];
                    const uint4 p = make_uint4(
                        pack_weights<T>(lo[0], lo[1]), pack_weights<T>(lo[2], lo[3]),
                        pack_weights<T>(hi[0], hi[1]), pack_weights<T>(hi[2], hi[3]));
                    const uint32_t v_key_base = v_base_addr + static_cast<uint32_t>(k16 * 16 * 512);
#pragma unroll
                    for (int d16 = 0; d16 < kHeadDim / 16; ++d16) {
                        const uint32_t v_col = (static_cast<uint32_t>(d16 * 32) + v_half_bytes) ^ lane_swz_mask;
                        const uint4 b = ldmatrix_x4_trans_smem(v_key_base + v_col);
                        attention::mma_tile<T>(numerator[2 * d16], p, make_uint2(b.x, b.y));
                        attention::mma_tile<T>(numerator[2 * d16 + 1], p, make_uint2(b.z, b.w));
                    }
                }
            } else {
                float *diag_scores = reinterpret_cast<float *>(k_tile);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float *dst_scores = diag_scores + (warp * warp_query_rows + row + r * 8) * tile_keys_256;
#pragma unroll
                    for (int tile = 0; tile < tile_keys_256 / 8; ++tile) {
                        dst_scores[tile * 8 + pair_col] = scores[tile][r * 2];
                        dst_scores[tile * 8 + pair_col + 1] = scores[tile][r * 2 + 1];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float *src_scores = diag_scores + (warp * warp_query_rows + row + r * 8) * tile_keys_256;
                    for (int key = 0; key < visible[r]; ++key) {
                        const float weight = src_scores[key];
#pragma unroll
                        for (int d_tile = 0; d_tile < kHeadDim / 8; ++d_tile) {
                            const int col = d_tile * 8 + pair_col;
                            const int swz = swizzle_col_256(key, col);
                            numerator[d_tile][r * 2] += weight * to_float(v_tile[key * kHeadDim + swz]);
                            numerator[d_tile][r * 2 + 1] += weight * to_float(v_tile[key * kHeadDim + swz + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint32_t logical = warp_start + static_cast<uint32_t>(row + r * 8);
        if (logical < queries_u) {
            T *dst = out + (static_cast<size_t>(logical) * heads_u + head) * kHeadDim + pair_col;
            const bool valid = denominator[r] > 0.0f;
            const float inverse = valid ? 1.0f / denominator[r] : 0.0f;
#pragma unroll
            for (int d_tile = 0; d_tile < kHeadDim / 8; ++d_tile) {
                dst[d_tile * 8] = from_float<T>(valid ? numerator[d_tile][r * 2] * inverse : 0.0f);
                dst[d_tile * 8 + 1] = from_float<T>(valid ? numerator[d_tile][r * 2 + 1] * inverse : 0.0f);
            }
        }
    }
#endif
}

template <typename T, bool PAGED>
bool configure_prefill_256_smem(int device) {
    static thread_local int configured_device = -1;
    static thread_local bool available = false;
    if (configured_device != device) {
        int max_optin = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        if (max_optin < static_cast<int>(smem_bytes_256)) {
            available = false;
        } else {
            CUDA_CHECK(cudaFuncSetAttribute(
                prefill_query_tiles_256<T, PAGED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes_256)));
            if (cudaFuncSetAttribute(
                    prefill_query_tiles_256<T, PAGED>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                cudaGetLastError();
            }
            available = true;
        }
        configured_device = device;
    }
    return available;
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
        const int device = core::context().runtime().deviceId();
        const dim3 blocks(heads, CEIL(queries, static_cast<size_t>(block_query_rows_256)));
        bool launched = false;
        auto launch_256_mode = [&](auto *typed, auto paged_tag) {
            using T = std::remove_pointer_t<decltype(typed)>;
            constexpr bool PAGED = decltype(paged_tag)::value;
            if (!configure_prefill_256_smem<T, PAGED>(device)) {
                return;
            }
            prefill_query_tiles_256<T, PAGED><<<blocks, block_threads_256, smem_bytes_256>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(q),
                reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v),
                queries, heads, kv_heads, keys, scale, pages, page_size);
            launched = true;
        };
        auto launch_256 = [&](auto *typed) {
            if (pages != nullptr) launch_256_mode(typed, std::true_type{});
            else launch_256_mode(typed, std::false_type{});
        };
        if (dtype == WGINFER_DTYPE_BF16) launch_256(static_cast<__nv_bfloat16 *>(nullptr));
        else launch_256(static_cast<half *>(nullptr));
        if (!launched) return false;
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
