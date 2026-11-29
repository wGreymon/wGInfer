#include "self_attention_nvidia.cuh"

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
constexpr int skew = 8;  // Pad shared rows to reduce bank conflicts during WMMA loads.

// All rows start on a 16-byte boundary. Pad the last tile with zeros.
template <typename T>
__device__ void stage_rows(T *tile, const T *src, int width, int count, int capacity,
                           const size_t *rows, size_t first_row = 0, size_t stride = 1) {
    constexpr int elements = sizeof(uint4) / sizeof(T);
    const int vectors = width / elements;
    for (int i = threadIdx.x; i < capacity * vectors; i += block_threads) {
        const int row = i / vectors;
        const int col = (i % vectors) * elements;
        uint4 value{};
        if (row < count) {
            const size_t index = rows ? rows[row] : first_row + row * stride;
            value = *reinterpret_cast<const uint4 *>(src + index * width + col);
        }
        *reinterpret_cast<uint4 *>(tile + row * (width + skew) + col) = value;
    }
}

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

    stage_rows(query_tile, q, d, query_count, query_rows, nullptr, query_start * heads + head, heads);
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
        stage_rows(kv_tile, k, d, count, key_rows, rows);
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
        stage_rows(kv_tile, v, dv, count, key_rows, rows);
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

bool has_tensor_prefill() {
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

} // namespace

bool try_prefill_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
                           wginferDataType_t dtype, size_t queries, size_t heads, size_t kv_heads,
                           size_t d, size_t dv, size_t keys, float scale, const int32_t *pages, size_t page_size) {
    const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                         | reinterpret_cast<uintptr_t>(v);
    if ((dtype != WGINFER_DTYPE_BF16 && dtype != WGINFER_DTYPE_F16) || queries > keys ||
        d % 16 || dv % 16 || addresses % alignof(uint4)) {
        return false;
    }
    const size_t shared = sizeof(half) * (query_rows * (d + skew) + key_rows * (std::max(d, dv) + skew) + query_rows * key_rows)
                          + sizeof(float) * query_rows * (key_rows + dv);
    constexpr size_t static_bytes = key_rows * sizeof(size_t) + query_rows * sizeof(float);
    if (shared + static_bytes > 48 * 1024 || !has_tensor_prefill()) return false;

    const dim3 grid(CEIL(queries, static_cast<size_t>(query_rows)), heads);
    auto launch = [&](auto *typed) {
        using T = std::remove_pointer_t<decltype(typed)>;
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
